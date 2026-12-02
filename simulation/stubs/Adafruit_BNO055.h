// Fake BNO055: replays a raw-sensor CSV made by tools/imu_sim.py (sensor frame, library units)
#pragma once
#include "Arduino_stub.h"
#include "utility/imumaths.h"
#define OPERATION_MODE_AMG 0x07
imu::Vector<3> replay_sample(int which);   // 0 accel, 1 mag, 2 gyro
class Adafruit_BNO055 {
 public:
  enum vector_type_t { VECTOR_ACCELEROMETER, VECTOR_MAGNETOMETER, VECTOR_GYROSCOPE };
  Adafruit_BNO055(int, int, TwoWire *) {}
  bool begin(int) { return true; }
  imu::Vector<3> getVector(vector_type_t t) { return replay_sample((int)t); }
};
