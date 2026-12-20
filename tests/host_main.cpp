// Drives the real sketch (setup/loop) from a text script on stdin:
//   PKT <hex>   push bytes, advance 33 ms, run loop()      RAW <hex>  same, for arbitrary bytes
//   TICK <ms>   advance time, run loop()                   T          send the self-test letter
// After every line it prints  S,<D8 reverse LED>,<D13 moving LED>.
#include <iostream>
#include <sstream>
#include "arduino_mock.h"

void setup();
void loop();

static void push_hex(const std::string &hex) {
  for (size_t i = 0; i + 1 < hex.size(); i += 2)
    Serial.rx.push_back((char)std::stoi(hex.substr(i, 2), nullptr, 16));
}

int main() {
  setup();
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream is(line);
    std::string cmd;
    is >> cmd;
    if (cmd == "PKT" || cmd == "RAW") { std::string hex; is >> hex; push_hex(hex); g_millis += 33; loop(); }
    else if (cmd == "TICK") { unsigned long ms; is >> ms; g_millis += ms; loop(); }
    else if (cmd == "T") { Serial.rx.push_back('T'); loop(); }
    printf("S,%d,%d\n", g_pin[8], g_pin[13]);
  }
  return 0;
}
