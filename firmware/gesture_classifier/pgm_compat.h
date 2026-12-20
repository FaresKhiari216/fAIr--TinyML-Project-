// Lets the same code compile on the Arduino (weights stay in flash) and on a PC (tests).
#pragma once
#include <stdint.h>
#ifdef ARDUINO
  #include <avr/pgmspace.h>
#else
  #include <string.h>
  #ifndef PROGMEM
    #define PROGMEM
  #endif
  #define pgm_read_byte(addr) (*(const uint8_t *)(addr))
  static inline float pgm_read_float_host(const void *p) { float f; memcpy(&f, p, sizeof f); return f; }
  #define pgm_read_float(addr) pgm_read_float_host(addr)
#endif
