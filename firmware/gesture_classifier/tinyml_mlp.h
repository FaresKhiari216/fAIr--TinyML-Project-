// Tiny int8 MLP inference: 40 inputs -> N_HID ReLU -> 6 outputs.
// Weights live in flash (PROGMEM); RAM use is only the hidden vector (N_HID bytes).
// Bit-exact twin of training/int8_mlp_ref.py (same integer maths, same rounding).
#pragma once
#include <math.h>
#include <stdint.h>
#include "pgm_compat.h"
#include "model.h"

struct Prediction {
  uint8_t cls;   // index in CLASSES: AVANCER, RECULER, GAUCHE, DROITE, STOP, AUTRE
  float conf;    // softmax probability of that class, 0..1
};

// Fills logit[N_OUT] and returns the index of the largest one.
static uint8_t mlp_logits(const int8_t *x, float *logit) {
  int8_t h[N_HID];

  // Layer 1: int8 x int8 -> int32 accumulator, then one float multiply per neuron.
  for (uint8_t j = 0; j < N_HID; j++) {
    int32_t acc = 0;
    const int8_t *row = W1 + (uint16_t)j * N_IN;
    for (uint8_t i = 0; i < N_IN; i++) {
      acc += (int16_t)(int8_t)pgm_read_byte(row + i) * (int16_t)x[i];
    }
    float v = (float)acc * SCALE1 + pgm_read_float(&BIAS1[j]);
    if (v < 0.0f) v = 0.0f;                                   // ReLU
    int32_t q = (int32_t)floorf(v * H_INV_SCALE + 0.5f);      // requantise to int8
    h[j] = (int8_t)(q > 127 ? 127 : q);
  }

  // Layer 2 -> logits
  uint8_t best = 0;
  for (uint8_t k = 0; k < N_OUT; k++) {
    int32_t acc = 0;
    const int8_t *row = W2 + (uint16_t)k * N_HID;
    for (uint8_t j = 0; j < N_HID; j++) {
      acc += (int16_t)(int8_t)pgm_read_byte(row + j) * (int16_t)h[j];
    }
    logit[k] = (float)acc * SCALE2 + pgm_read_float(&BIAS2[k]);
    if (logit[k] > logit[best]) best = k;
  }

  return best;
}

static Prediction mlp_predict(const int8_t *x) {
  float logit[N_OUT];
  uint8_t best = mlp_logits(x, logit);
  // Softmax confidence of the winning class = 1 / sum(exp(l_k - l_best))
  float sum = 0.0f;
  for (uint8_t k = 0; k < N_OUT; k++) sum += expf(logit[k] - logit[best]);
  Prediction p = { best, 1.0f / sum };
  return p;
}
