// Minimal Arduino/ESP32 stand-ins so the real .ino compiles and runs on a PC.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstdio>
extern uint64_t sim_us;
inline uint32_t micros() { return (uint32_t)sim_us; }
inline uint32_t millis() { return (uint32_t)(sim_us / 1000); }
inline void delay(uint32_t ms) { sim_us += (uint64_t)ms * 1000; }
inline void delayMicroseconds(uint32_t us) { sim_us += us; }
struct SerialStub {
  FILE *out = nullptr;                       // nullptr = discard telemetry
  void begin(long) {}
  explicit operator bool() { return true; }
  int available() { return 0; }
  int read() { return -1; }
  void print(const char *s) { if (out) fputs(s, out); }
  void print(unsigned long v) { if (out) fprintf(out, "%lu", v); }
  void print(double v, int d) { if (out) fprintf(out, "%.*f", d, v); }
  void println(double v, int d) { if (out) fprintf(out, "%.*f\n", d, v); }
  void println(const char *s) { if (out) fprintf(out, "%s\n", s); }
};
extern SerialStub Serial;
struct TwoWire {
  void begin(int, int) {} void begin() {} void setClock(long) {}
  void beginTransmission(int) {} void write(uint8_t) {} int endTransmission() { return 0; }
};
extern TwoWire Wire;
