// Reads lines of 40 ints (int8 features), prints the 6 logits computed by the Arduino header.
#include <iostream>
#include <sstream>
#include "tinyml_mlp.h"

int main() {
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream is(line);
    int8_t x[N_IN];
    for (int i = 0; i < N_IN; i++) { int v; is >> v; x[i] = (int8_t)v; }
    float logit[N_OUT];
    mlp_logits(x, logit);
    for (int k = 0; k < N_OUT; k++) printf("%.9g%c", logit[k], k + 1 < N_OUT ? ' ' : '\n');
  }
  return 0;
}
