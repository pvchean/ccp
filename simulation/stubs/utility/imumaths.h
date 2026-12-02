#pragma once
namespace imu { template <int N> struct Vector {
  double v[N];
  double x() const { return v[0]; } double y() const { return v[1]; } double z() const { return v[2]; } }; }
