# BNO055 calibration and simulation tools

Requires Python 3 with `numpy` (and `pyserial` for `capture`).

## Calibrating the real IMU (about 5 minutes)

1. Flash `esp32_bno055_quaternion_ekf_v2.ino`. Close the Arduino Serial Monitor/Plotter, because only one program can use the port at a time.
2. Record. The prompts tell you when to move and when to hold still:
   ```
   python3 calibrate_imu.py capture --port /dev/ttyUSB0 -o calib_log.csv
   ```
   - First 10 s: flat on the table, untouched.
   - 18 poses: rotate to a new orientation (vary the axis), then **rest it** on a face, edge or corner (prop it against a book). Don't hold it in your hand, because hand jitter breaks static detection.
   - 45 s "magnetometer dance": slowly tumble it through every orientation. Do this away from laptops, steel tables and magnets.
3. Fit and patch the sketch, then re-flash:
   ```
   python3 calibrate_imu.py fit calib_log.csv --ino ../esp32_bno055_quaternion_ekf_v2.ino
   ```
   Check the printout. Accel |a| error should be a few mg or less, gyro rotation error well under 1 deg, and mag spread around 1-2 %.
4. Optional, but it removes the last ~0.5 deg. Mount the IMU on the **level** gimbal platform, then:
   ```
   python3 calibrate_imu.py capture --port /dev/ttyUSB0 --mode level -o level.csv
   python3 calibrate_imu.py level level.csv --ino ../esp32_bno055_quaternion_ekf_v2.ino
   ```
   Re-flash. This measures how much the board is tilted relative to the platform, including the chip's own alignment error, which a gravity-only calibration cannot see.

The board's gyro bias also drifts with temperature (0.015 deg/s/K). Let it warm up for 1-2 minutes before the demo. The firmware re-measures gyro bias every time it starts, so keep it still for the first ~5 s after reset.

## What is calibrated, and how

Model: `x_cal = M (x_raw - b)` in the BNO055 sensor frame. In AMG (non-fusion) mode the chip outputs **un-calibrated** data (datasheet Sec. 3.6).

| Sensor | Datasheet error (BST-BNO055-DS000-18, Sec. 1.2) | Removed by |
|---|---|---|
| Accel | zero-g offset ±80 mg typ (±150 max); sensitivity ±1 % (±4 %); cross-axis 1 % (2 %); alignment 0.5° (2°); noise 150 µg/√Hz | multi-position fit: `‖M(a−b)‖ = g` at every static pose, so b and an upper-triangular M (scale + skew) |
| Gyro | zero-rate offset ±1 °/s (±3); sensitivity ±1 % (±3 %); cross-axis ±1 % (±3 %); noise 0.014 °/s/√Hz; offset drift 0.015 °/s/K | bias: averaged at every startup. M (scale + misalignment): integrated gyro must rotate gravity from pose *i* onto pose *i+1* |
| Mag | zero-B offset ±40 µT; gain error ±5 % (±8 %); noise 0.6 µT (regular preset) | ellipsoid fit. Center = hard iron b. M = (shape matrix)^½ maps the ellipsoid to a sphere (soft iron) |
| Mounting | alignment error + how the board sits on the platform | `level` step: roll/pitch on a level platform become a fixed rotation |

Method reference for accel + gyro: D. Tedaldi, A. Pretto, E. Menegatti, *"A Robust and Easy to Implement Method for IMU Calibration without External Equipments,"* IEEE ICRA 2014.

Not modelled or calibrated (mention these in the report as limits): accel nonlinearity (0.5 %FS), temperature dependence of scale factors, and run-to-run bias changes beyond the startup re-measurement.

## Simulation (no hardware needed)

`imu_sim.py` draws a random BNO055 with the datasheet error distributions ("typ" is treated as 1σ, clipped at "max") plus assumed board hard/soft iron. It adds noise from the noise densities and the configured bandwidths, 30 Hz sample-and-hold on the magnetometer, LSB quantization, warm-up drift, and lever-arm acceleration (3 cm) on the gimbal.

`../simulation/run_tests.sh` compiles the **real .ino** on the PC and runs the six project-sheet gimbal tests with a perfect sensor, an uncalibrated sensor, a calibrated sensor, and calibrated plus level. Time series for plots end up in `../simulation/out/*_est_*.csv`.
