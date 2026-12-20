// Minimal stand-in for the Arduino core so the REAL sketch can be compiled and run on a PC.
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <string>
#include <type_traits>

#define LED_BUILTIN 13
// Arduino defines binary constants B0..B11111111 as macros: a variable called B1 or B2 breaks the build.
#define B0 0
#define B1 1
#define B10 2
#define B11 3
#define OUTPUT 1
#define F(s) (s)

inline unsigned long g_millis = 0;
inline unsigned long g_micros = 0;
inline int g_pin[32] = {0};

inline void pinMode(int, int) {}
inline void digitalWrite(int pin, int value) { g_pin[pin] = value ? 1 : 0; }
inline unsigned long millis() { return g_millis; }
inline unsigned long micros() { g_micros += 7; return g_micros; }

struct MockSerial {
  std::string rx;
  size_t pos = 0;
  void begin(long) {}
  int available() { return (int)(rx.size() - pos); }
  int read() { return pos < rx.size() ? (uint8_t)rx[pos++] : -1; }
  template <class T> void print(T v) {
    if constexpr (std::is_same_v<T, char>) putchar(v);
    else if constexpr (std::is_same_v<T, const char *>) fputs(v, stdout);
    else if constexpr (std::is_floating_point_v<T>) printf("%f", (double)v);
    else printf("%lld", (long long)v);
  }
  template <class T> void println(T v) { print(v); putchar('\n'); }
};
inline MockSerial Serial;
