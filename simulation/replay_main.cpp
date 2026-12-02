// Runs the real firmware against simulated BNO055 data and scores it against truth.
// usage: replay <raw.csv> <truth.csv> <t_motion_start_s> [estimates_out.csv]
#include "Arduino_stub.h"
#include "utility/imumaths.h"
#include <vector>
#include <string>
#include <cstdlib>
uint64_t sim_us = 0; SerialStub Serial; TwoWire Wire;
void setup(); void loop();
extern float q_hat[4];
void quaternionToEuler(const float q[4], float &, float &, float &);

static std::vector<std::vector<double>> load(const char *path) {
  std::vector<std::vector<double>> rows; FILE *f = fopen(path, "r");
  if (!f) { perror(path); exit(1); }
  char line[512]; fgets(line, sizeof line, f);              // header
  while (fgets(line, sizeof line, f)) {
    std::vector<double> r; char *p = line;
    while (*p) { r.push_back(strtod(p, &p)); if (*p == ',') p++; else break; }
    rows.push_back(r);
  }
  fclose(f); return rows;
}
static std::vector<std::vector<double>> RAW, TRUTH;
static double fs = 1000.0;
static size_t idx_now() { size_t i = (size_t)(sim_us * 1e-6 * fs); return i < RAW.size() ? i : RAW.size() - 1; }
imu::Vector<3> replay_sample(int which) {
  const auto &r = RAW[idx_now()]; int o = which == 0 ? 1 : which == 2 ? 4 : 7;
  imu::Vector<3> v; v.v[0] = r[o]; v.v[1] = r[o + 1]; v.v[2] = r[o + 2]; return v;
}
int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: replay raw.csv truth.csv t_start [est.csv]\n"); return 1; }
  RAW = load(argv[1]); TRUTH = load(argv[2]); double t_start = atof(argv[3]);
  fs = 1.0 / (RAW[1][0] - RAW[0][0]);
  FILE *est = argc > 4 ? fopen(argv[4], "w") : nullptr;
  if (est) fprintf(est, "t_s,roll_true,pitch_true,roll_ekf,pitch_ekf,yaw_ekf\n");
  setup();
  double se_r = 0, se_p = 0, mx_r = 0, mx_p = 0; long n = 0;
  double t_end = RAW.back()[0];
  while (sim_us * 1e-6 < t_end) {
    sim_us += 250; loop();                                   // ESP32 loop spins much faster than 250 Hz
    static uint64_t last = 0; if (sim_us - last < 4000) continue; last = sim_us;
    const auto &tr = TRUTH[idx_now()];
    float r, p, y; quaternionToEuler(q_hat, r, p, y);
    double er = remainder(r - tr[1], 2 * M_PI) * 180 / M_PI, ep = remainder(p - tr[2], 2 * M_PI) * 180 / M_PI;
    if (est && ((sim_us / 4000) % 5 == 0))
      fprintf(est, "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", sim_us * 1e-6, tr[1] * 180 / M_PI, tr[2] * 180 / M_PI,
              r * 180 / M_PI, p * 180 / M_PI, y * 180 / M_PI);
    if (sim_us * 1e-6 < t_start) continue;
    se_r += er * er; se_p += ep * ep; mx_r = fmax(mx_r, fabs(er)); mx_p = fmax(mx_p, fabs(ep)); n++;
  }
  printf("roll rms %6.2f max %6.2f | pitch rms %6.2f max %6.2f  [deg]\n",
         sqrt(se_r / n), mx_r, sqrt(se_p / n), mx_p);
  if (est) fclose(est);
}
