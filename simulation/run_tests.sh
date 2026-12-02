#!/bin/bash
# Full simulation check of the firmware with datasheet-based sensor errors.
#   ./run_tests.sh            (uses sensor seed 7)
#   SEED=3 ./run_tests.sh
# Runs the six project-sheet gimbal tests three ways:
#   ideal        : perfect sensor (checks the EKF math only)
#   uncalibrated : realistic BNO055 errors, firmware with identity calibration
#   calibrated   : same sensor, firmware patched by tools/calibrate_imu.py
set -e
H="$(cd "$(dirname "$0")" && pwd)"; ROOT="$H/.."; TOOLS="$ROOT/tools"
OUT="$H/out"; mkdir -p "$OUT"; SEED=${SEED:-7}
INO="$ROOT/esp32_bno055_quaternion_ekf_v2.ino"

build() {  # build <ino> <exe>
  { echo '#include "Arduino_stub.h"'; cat "$1"; } > "$OUT/fw_$(basename "$2").cpp"
  g++ -O2 -std=c++17 -I"$H/stubs" -o "$2" "$OUT/fw_$(basename "$2").cpp" "$H/replay_main.cpp" -lm
}

python3 "$TOOLS/imu_sim.py" sensor --seed "$SEED" -o "$OUT/sensor.json" >/dev/null
python3 "$TOOLS/imu_sim.py" calib --sensor "$OUT/sensor.json" -o "$OUT/calib_log.csv" >/dev/null

# Uncalibrated firmware = the sketch with its calibration block reset to identity
python3 - "$INO" "$OUT/fw_uncal.ino" "$TOOLS" <<'PY'
import sys; sys.path.insert(0, sys.argv[3]); import calibrate_imu as c, shutil
shutil.copy(sys.argv[1], sys.argv[2]); s = open(sys.argv[2]).read()
import re; s = re.sub(r"// BEGIN CALIBRATION.*?// END CALIBRATION", lambda _: c.calib_block(c.default_cal()), s, flags=re.S)
open(sys.argv[2], "w").write(s)
PY
cp "$OUT/fw_uncal.ino" "$OUT/fw_cal.ino"
python3 "$TOOLS/calibrate_imu.py" fit "$OUT/calib_log.csv" -o "$OUT/cal.json" --ino "$OUT/fw_cal.ino" > "$OUT/fit_report.txt"
# Level step: 15 s of the IMU sitting still on the level platform -> mounting tilt
python3 "$TOOLS/imu_sim.py" gimbal --sensor "$OUT/sensor.json" --scenario still --seed 9 -o "$OUT/level_raw.csv" --truth "$OUT/level_truth.csv"
head -n 15001 "$OUT/level_raw.csv" > "$OUT/level_log.csv"
cp "$OUT/fw_cal.ino" "$OUT/fw_lvl.ino"; cp "$OUT/cal.json" "$OUT/cal_lvl.json"
python3 "$TOOLS/calibrate_imu.py" level "$OUT/level_log.csv" --cal "$OUT/cal_lvl.json" --ino "$OUT/fw_lvl.ino" >> "$OUT/fit_report.txt"
build "$OUT/fw_uncal.ino" "$OUT/sim_uncal"
build "$OUT/fw_cal.ino"   "$OUT/sim_cal"
build "$OUT/fw_lvl.ino"   "$OUT/sim_lvl"

T0=14   # motion starts at 12 s; score from 14 s (after the first period of amplitude ramp-in)
printf "%-14s %-6s %-13s %s\n" "test" "T" "firmware" "error vs truth"
for scen in still pitch roll combo; do for T in 10 2; do
  [ $scen = still ] && [ $T = 2 ] && continue
  base="$OUT/${scen}_T${T}"
  python3 "$TOOLS/imu_sim.py" gimbal --sensor "$OUT/sensor.json" --scenario $scen --period $T --ideal -o "${base}_ideal.csv" --truth "${base}_truth.csv"
  python3 "$TOOLS/imu_sim.py" gimbal --sensor "$OUT/sensor.json" --scenario $scen --period $T -o "${base}_raw.csv" --truth "${base}_truth.csv"
  printf "%-14s %-6s %-13s " $scen "${T}s" ideal;        "$OUT/sim_uncal" "${base}_ideal.csv" "${base}_truth.csv" $T0
  printf "%-14s %-6s %-13s " "" "" uncalibrated;           "$OUT/sim_uncal" "${base}_raw.csv"   "${base}_truth.csv" $T0 "${base}_est_uncal.csv"
  printf "%-14s %-6s %-13s " "" "" calibrated;             "$OUT/sim_cal"   "${base}_raw.csv"   "${base}_truth.csv" $T0 "${base}_est_cal.csv"
  printf "%-14s %-6s %-13s " "" "" "cal + level";            "$OUT/sim_lvl"   "${base}_raw.csv"   "${base}_truth.csv" $T0 "${base}_est_lvl.csv"
done; done
echo; echo "Calibration fit report: $OUT/fit_report.txt   time series: $OUT/*_est_*.csv"
