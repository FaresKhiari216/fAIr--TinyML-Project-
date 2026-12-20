/*
  fAIr - gesture classifier on Arduino Uno R3

  The laptop camera + MediaPipe turn the hand into 40 int8 numbers (see
  training/features.py). This sketch runs the TinyML model on them, decides the
  robot command with safety rules, and drives the LEDs (and later the motors).

  Laptop -> Arduino (binary, 115200 baud), 43 bytes per frame:
      0xA5 | seq | 40 x int8 features | checksum = (seq + sum of features) & 0xFF
  Arduino -> laptop (text, one line per valid frame):
      P,<seq>,<class>,<confidence %>,<inference us>,<applied command>
  Class / command numbers: 0 AVANCER 1 RECULER 2 GAUCHE 3 DROITE 4 STOP 5 AUTRE
  Other lines: BOOT,<model id>   W,LINK_LOST   T,... (self-test, send the letter T)

  Safety (decided HERE, on the robot side, not on the laptop):
   - no valid frame for LINK_TIMEOUT_MS  -> STOP
   - confidence < CONF_MIN, class AUTRE or STOP -> STOP immediately
   - a move command is applied only after HOLD_FRAMES identical frames in a row
*/
#include "tinyml_mlp.h"

#define BAUD 115200
#define USE_MOTORS 0              // set to 1 once the L298N driver and motors are wired

enum Cmd : uint8_t { AVANCER, RECULER, GAUCHE, DROITE, STOP, AUTRE };

static const uint8_t HEADER = 0xA5;
static const float CONF_MIN = 0.65f;
static const uint8_t HOLD_FRAMES = 3;
static const unsigned long LINK_TIMEOUT_MS = 350;
static const unsigned long BYTE_TIMEOUT_MS = 30;

// Pins. D13 (built-in LED) = robot is moving. D8 = "reverse" LED. D9 = front LED, reserved
// for the obstacle sensor that will be added later.
static const uint8_t PIN_LED_REVERSE = 8;
static const uint8_t PIN_LED_FRONT = 9;
#if USE_MOTORS
static const uint8_t PIN_IN1 = 4, PIN_IN2 = 5, PIN_IN3 = 6, PIN_IN4 = 7;   // L298N: left = IN1/IN2, right = IN3/IN4
#endif

static uint8_t rx[N_IN + 1];            // seq + features
static uint8_t rx_pos = 0, rx_sum = 0, rx_state = 0;   // 0 header, 1 body, 2 checksum
static unsigned long last_byte_ms = 0, last_frame_ms = 0;
static bool link_ok = false;
static uint8_t cand = STOP, cand_n = 0, applied = STOP;

static void apply_command(uint8_t cmd) {
  applied = cmd;
  digitalWrite(PIN_LED_REVERSE, cmd == RECULER);
  digitalWrite(LED_BUILTIN, cmd == AVANCER || cmd == RECULER || cmd == GAUCHE || cmd == DROITE);
#if USE_MOTORS
  // Polarity depends on your wiring: swap IN1/IN2 (or IN3/IN4) if a wheel turns the wrong way.
  bool l1 = false, l2 = false, r1 = false, r2 = false;
  if (cmd == AVANCER) { l1 = true; r1 = true; }
  if (cmd == RECULER) { l2 = true; r2 = true; }
  if (cmd == GAUCHE)  { l2 = true; r1 = true; }   // pivot left: left wheel back, right wheel forward
  if (cmd == DROITE)  { l1 = true; r2 = true; }
  digitalWrite(PIN_IN1, l1); digitalWrite(PIN_IN2, l2);
  digitalWrite(PIN_IN3, r1); digitalWrite(PIN_IN4, r2);
#endif
}

static uint8_t decide(const Prediction &p) {
  if (p.cls == AUTRE || p.cls == STOP || p.conf < CONF_MIN) { cand = STOP; cand_n = 0; return STOP; }
  if (p.cls == cand) { if (cand_n < 255) cand_n++; } else { cand = p.cls; cand_n = 1; }
  return cand_n >= HOLD_FRAMES ? cand : STOP;
}

static void handle_frame() {
  unsigned long t0 = micros();
  Prediction p = mlp_predict((const int8_t *)(rx + 1));
  unsigned long dt = micros() - t0;
  apply_command(decide(p));
  last_frame_ms = millis();
  link_ok = true;
  Serial.print(F("P,")); Serial.print(rx[0]);
  Serial.print(',');     Serial.print(p.cls);
  Serial.print(',');     Serial.print((int)(p.conf * 100.0f + 0.5f));
  Serial.print(',');     Serial.print(dt);
  Serial.print(',');     Serial.println(applied);
}

// Type T in the Serial Monitor: runs 6 stored test vectors, compares with the Python result and
// prints the inference time measured ON THE BOARD (a number for the cahier des charges).
static void self_test() {
  int8_t x[N_IN];
  bool ok = true;
  for (uint8_t c = 0; c < N_OUT; c++) {
    for (uint8_t i = 0; i < N_IN; i++) x[i] = (int8_t)pgm_read_byte(&TEST_X[c][i]);
    unsigned long t0 = micros();
    Prediction p = mlp_predict(x);
    unsigned long dt = micros() - t0;
    uint8_t expected = pgm_read_byte(&TEST_PRED[c]);
    if (p.cls != expected) ok = false;
    Serial.print(F("T,")); Serial.print(c);
    Serial.print(',');     Serial.print(p.cls);
    Serial.print(',');     Serial.print(expected);
    Serial.print(',');     Serial.println(dt);
  }
  Serial.println(ok ? F("T,OK") : F("T,FAIL"));
}

static void read_serial() {
  while (Serial.available() > 0) {
    uint8_t b = (uint8_t)Serial.read();
    unsigned long now = millis();
    // A frame arrives in ~4 ms. A long gap inside a frame means it was cut: start again.
    if (rx_state != 0 && now - last_byte_ms > BYTE_TIMEOUT_MS) rx_state = 0;
    last_byte_ms = now;
    if (rx_state == 0) {
      if (b == HEADER) { rx_state = 1; rx_pos = 0; rx_sum = 0; }
      else if (b == 'T') self_test();
    } else if (rx_state == 1) {
      rx[rx_pos++] = b;
      rx_sum += b;
      if (rx_pos == N_IN + 1) rx_state = 2;
    } else {
      rx_state = 0;
      if (b == rx_sum) handle_frame();      // a bad checksum is silently dropped
    }
  }
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(PIN_LED_REVERSE, OUTPUT);
  pinMode(PIN_LED_FRONT, OUTPUT);
#if USE_MOTORS
  pinMode(PIN_IN1, OUTPUT); pinMode(PIN_IN2, OUTPUT); pinMode(PIN_IN3, OUTPUT); pinMode(PIN_IN4, OUTPUT);
#endif
  apply_command(STOP);
  Serial.begin(BAUD);
  Serial.print(F("BOOT,")); Serial.println(F(MODEL_ID));
}

void loop() {
  read_serial();
  if (link_ok && millis() - last_frame_ms > LINK_TIMEOUT_MS) {   // watchdog: laptop silent -> STOP
    link_ok = false;
    cand = STOP; cand_n = 0;
    apply_command(STOP);
    Serial.println(F("W,LINK_LOST"));
  }
}
