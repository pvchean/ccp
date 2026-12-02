#!/usr/bin/env python3
"""
BNO055 calibration tool: records raw data, fits sensor errors, patches the .ino.

Errors estimated (each one is listed in the BNO055 datasheet, Section 1.2):
  Accelerometer : bias (zero-g offset), scale-factor error, axis skew/cross-axis
  Gyroscope     : bias (zero-rate offset), scale-factor error, misalignment /
                  cross-axis relative to the accelerometer axes
  Magnetometer  : hard iron (zero-B offset + board magnetism), soft iron
                  (gain error + field distortion = "non-spherical" readings)
  Mounting      : roll/pitch tilt of the board relative to the gimbal platform

Model (BNO055 sensor frame, Adafruit library units):  x_cal = M @ (x_raw - b)

Methods
  Accel : multi-position calibration. At each static pose ||a|| must equal g, so
          we fit b and an upper-triangular M (scale + skew) by Levenberg-Marquardt.
          (Tedaldi, Pretto & Menegatti, "A Robust and Easy to Implement Method for
          IMU Calibration without External Equipments", IEEE ICRA 2014.)
  Gyro  : the bias comes from the static intervals. M (scale + misalignment) is fit
          so that integrating the calibrated gyro between two static poses rotates
          the gravity vector of pose i onto that of pose i+1 (same paper).
  Mag   : least-squares ellipsoid fit. The center is the hard iron. The ellipsoid
          shape matrix, square-rooted, is the soft-iron correction that maps the
          ellipsoid back onto a sphere of radius |B_local|.
  Mount : average roll/pitch measured while the gimbal platform is level.

Workflow
  1. Flash the sketch. Then:  python3 calibrate_imu.py capture --port /dev/ttyUSB0 -o calib_log.csv
     (follow the on-screen prompts, about 3 minutes)
  2. python3 calibrate_imu.py fit calib_log.csv --ino ../esp32_bno055_quaternion_ekf_v2.ino
  3. Re-flash. Optional, on the level gimbal platform:
     python3 calibrate_imu.py capture --port /dev/ttyUSB0 --mode level -o level.csv
     python3 calibrate_imu.py level level.csv --ino ../esp32_bno055_quaternion_ekf_v2.ino
     and re-flash once more.

Only numpy is required (pyserial for `capture`).
"""
import argparse
import json
import re
import sys
import time
import numpy as np

G = 9.80665
D2R = np.pi / 180.0
T_NED_FROM_SENSOR = np.diag([1.0, -1.0, -1.0])
HEADER = "t_s,ax,ay,az,gx,gy,gz,mx,my,mz"


# ---------------------------------------------------------------------------
# Generic Levenberg-Marquardt (numeric Jacobian), so scipy is not needed
# ---------------------------------------------------------------------------
def levenberg_marquardt(fun, x0, iters=200, tol=1e-12):
    x = np.asarray(x0, float).copy()
    r = fun(x)
    cost = r @ r
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((r.size, x.size))
        for j in range(x.size):
            h = 1e-6 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += h
            J[:, j] = (fun(xp) - r) / h
        A = J.T @ J
        g = J.T @ r
        while True:
            dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            xn = x + dx
            rn = fun(xn)
            cn = rn @ rn
            if cn < cost:
                x, r, lam = xn, rn, lam * 0.3
                done = cost - cn < tol * max(cost, 1e-30)
                cost = cn
                break
            lam *= 10
            if lam > 1e12:
                return x
        if done:
            break
    return x


def expm_so3(w):
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + K
    K /= th
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def load_log(path):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1:4], d[:, 4:7], d[:, 7:10]


def apply(x, b, M):
    return (x - b) @ np.asarray(M).T


# ---------------------------------------------------------------------------
# Static-interval detection
# ---------------------------------------------------------------------------
def moving_mean(x, w):
    k = np.ones(w) / w
    if x.ndim == 1:
        return np.convolve(x, k, mode="same")
    return np.stack([np.convolve(x[:, i], k, mode="same") for i in range(x.shape[1])], 1)


def find_static(t, acc, gyr, win_s=0.5, min_s=1.5, trim_s=0.3, init_s=3.0):
    fs = 1.0 / np.median(np.diff(t))
    w = max(3, int(win_s * fs))
    var = (moving_mean(acc ** 2, w) - moving_mean(acc, w) ** 2).sum(1)
    n0 = int(init_s * fs)
    var0 = np.median(var[w:n0])
    b0 = gyr[:n0].mean(0)
    gdev = moving_mean(np.linalg.norm(gyr - b0, axis=1), w)
    static = (var < max(6 * var0, 1e-4)) & (gdev < 2.0)
    static[:w // 2] = static[w // 2]        # convolution edge effects
    static[-(w // 2):] = static[-(w // 2) - 1]
    # contiguous runs
    runs = []
    edges = np.flatnonzero(np.diff(np.r_[0, static.astype(int), 0]))
    trim = int(trim_s * fs)
    for s, e in zip(edges[::2], edges[1::2]):
        if (e - s) / fs >= min_s:
            runs.append((s + trim, e - trim))
    return runs, var0


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------
def tri_from_params(p):
    return np.array([[p[0], p[1], p[2]], [0, p[3], p[4]], [0, 0, p[5]]])


def fit_accel(acc_means):
    def res(x):
        return np.linalg.norm(apply(acc_means, x[:3], tri_from_params(x[3:])), axis=1) - G
    x0 = np.r_[np.zeros(3), 1, 0, 0, 1, 0, 1]
    x = levenberg_marquardt(res, x0)
    return x[:3], tri_from_params(x[3:]), res(x0), res(x)


def integrate_gravity(v0, w_rad, dt, M):
    """Body-frame representation of a vector fixed in space: v_dot = -w x v."""
    v = v0.copy()
    for wk, h in zip(w_rad @ M.T, dt):
        v = expm_so3(-wk * h) @ v
    return v


def fit_gyro(t, gyr, runs, acc_cal, max_move_s=15.0):
    segs = []
    for (s0, e0), (s1, e1) in zip(runs[:-1], runs[1:]):
        if t[s1] - t[e0] > max_move_s:
            continue
        b = 0.5 * (gyr[s0:e0].mean(0) + gyr[s1:e1].mean(0))
        gi = acc_cal[s0:e0].mean(0)
        gj = acc_cal[s1:e1].mean(0)
        idx = np.arange(e0 - 1, s1)
        segs.append(((gyr[idx] - b) * D2R, np.diff(t[e0 - 1:s1 + 1]),
                     gi / np.linalg.norm(gi), gj / np.linalg.norm(gj)))
    if len(segs) < 4:
        raise SystemExit("ERROR: need at least 4 rotations between static poses for the gyro fit.")

    def res(x):
        M = x.reshape(3, 3)
        return np.concatenate([integrate_gravity(gi, w, dt, M) - gj for w, dt, gi, gj in segs])
    x0 = np.eye(3).ravel()
    x = levenberg_marquardt(res, x0, iters=50)
    ang = lambda r: np.degrees(np.sqrt(np.mean(np.sum(r.reshape(-1, 3) ** 2, 1))))
    return x.reshape(3, 3), ang(res(x0)), ang(res(x)), len(segs)


def fit_mag(mag, field_uT):
    m = mag[np.r_[True, np.any(np.diff(mag, axis=0) != 0, axis=1)]]   # drop held repeats
    x, y, z = m.T
    D = np.column_stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, 2 * x, 2 * y, 2 * z])
    p = np.linalg.lstsq(D, np.ones(len(m)), rcond=None)[0]
    A = np.array([[p[0], p[3], p[4]], [p[3], p[1], p[5]], [p[4], p[5], p[2]]])
    c = -np.linalg.solve(A, p[6:9])
    k = 1 + c @ A @ c
    An = A / k
    ev, V = np.linalg.eigh(An)
    if np.any(ev <= 0):
        raise SystemExit("ERROR: magnetometer data did not form an ellipsoid. "
                         "Rotate the board through MANY more orientations (figure-8, all faces).")
    M = V @ np.diag(np.sqrt(ev)) @ V.T * field_uT
    r_before = np.linalg.norm(m - m.mean(0), axis=1)
    r_after = np.linalg.norm(apply(m, c, M), axis=1)
    return c, M, r_before, r_after, len(m)


# ---------------------------------------------------------------------------
# .ino patching
# ---------------------------------------------------------------------------
def cpp_float(x):
    s = f"{x:.8g}"
    return (s if ("." in s or "e" in s) else s + ".0") + "f"    # "0f" is not valid C++


def cpp_vec(v):
    return "{ " + ", ".join(cpp_float(x) for x in v) + " }"


def cpp_mat(M):
    return "{\n" + ",\n".join("  " + cpp_vec(r) for r in np.asarray(M)) + "\n}"


def calib_block(cal):
    src = cal.get("source", "")
    return f"""// BEGIN CALIBRATION  (generated by tools/calibrate_imu.py{', ' + src if src else ''})
// Model, BNO055 sensor frame & Adafruit units:  x_cal = M * (x_raw - b)
const float ACC_B[3]    = {cpp_vec(cal['acc_b'])};  // m/s^2
const float ACC_M[3][3] = {cpp_mat(cal['acc_M'])};
const float GYR_M[3][3] = {cpp_mat(cal['gyr_M'])};  // bias is re-measured at every startup
const float MAG_B[3]    = {cpp_vec(cal['mag_b'])};  // uT (hard iron)
const float MAG_M[3][3] = {cpp_mat(cal['mag_M'])};  // soft iron
const float MOUNT_ROLL_DEG  = {cal['mount_roll_deg']:.4f}f;  // board tilt on the level platform
const float MOUNT_PITCH_DEG = {cal['mount_pitch_deg']:.4f}f;
// END CALIBRATION"""


def patch_ino(path, cal):
    s = open(path).read()
    pat = re.compile(r"// BEGIN CALIBRATION.*?// END CALIBRATION", re.S)
    if not pat.search(s):
        raise SystemExit(f"ERROR: no '// BEGIN CALIBRATION ... // END CALIBRATION' block in {path}")
    open(path, "w").write(pat.sub(lambda _: calib_block(cal), s, count=1))
    print(f"patched calibration block in {path}  ->  re-flash the ESP32")


def default_cal():
    I = np.eye(3).tolist()
    return {"acc_b": [0, 0, 0], "acc_M": I, "gyr_M": I, "mag_b": [0, 0, 0], "mag_M": I,
            "mount_roll_deg": 0.0, "mount_pitch_deg": 0.0}


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_fit(a):
    t, acc, gyr, mag = load_log(a.log)
    runs, var0 = find_static(t, acc, gyr)
    print(f"log: {len(t)} samples, {t[-1] - t[0]:.0f} s, {1 / np.median(np.diff(t)):.0f} Hz")
    print(f"static poses detected: {len(runs)}")
    if len(runs) < 10:
        raise SystemExit("ERROR: need >= 10 static poses (recommended 18+) for a full accel fit.")

    means = np.array([acc[s:e].mean(0) for s, e in runs])
    acc_b, acc_M, r0, r1 = fit_accel(means)
    acc_cal = apply(acc, acc_b, acc_M)
    print("\nACCELEROMETER (multi-position, ||a|| = g)")
    print(f"  |a| error at poses: rms {np.sqrt(np.mean(r0**2)) / G * 1e3:7.2f} mg  ->  "
          f"{np.sqrt(np.mean(r1**2)) / G * 1e3:6.2f} mg")
    print(f"  bias b [m/s^2]: {np.round(acc_b, 4)}  (= {np.round(acc_b / G * 1e3, 1)} mg)")
    print(f"  scale (diag M): {np.round(np.diag(acc_M), 5)}  skew terms: {np.round(acc_M[np.triu_indices(3, 1)], 5)}")

    gyr_M, e0, e1, nseg = fit_gyro(t, gyr, runs, acc_cal)
    gb = gyr[runs[0][0]:runs[0][1]].mean(0)
    print("\nGYROSCOPE (gravity-rotation fit)")
    print(f"  bias at power-on [deg/s]: {np.round(gb, 3)}  (re-measured at every startup)")
    print(f"  rotation-prediction error over {nseg} moves: rms {e0:.2f} deg  ->  {e1:.2f} deg")
    print(f"  scale (diag M): {np.round(np.diag(gyr_M), 5)}")
    print(f"  M =\n{np.array2string(gyr_M, precision=5, suppress_small=True)}")

    tt = t - t[0]
    sel = np.ones(len(t), bool)
    if a.mag_from is not None: sel &= tt >= a.mag_from
    if a.mag_to is not None:   sel &= tt <= a.mag_to
    mag_b, mag_M, rb, ra, nm = fit_mag(mag[sel], a.mag_field)
    print("\nMAGNETOMETER (ellipsoid fit -> sphere of radius %.1f uT)" % a.mag_field)
    print(f"  {nm} unique samples. Field-magnitude spread: before {rb.std() / rb.mean() * 100:5.1f} %  ->  "
          f"after {ra.std() / ra.mean() * 100:4.2f} %")
    print(f"  hard iron b [uT]: {np.round(mag_b, 2)}")
    print(f"  soft iron M =\n{np.array2string(mag_M, precision=4, suppress_small=True)}")

    s, e = runs[0]
    print("\nSTATIC NOISE (first still interval, calibrated, 1-sigma) -> use in report / R tuning")
    print(f"  accel [mg]   : {np.round(acc_cal[s:e].std(0) / G * 1e3, 2)}")
    print(f"  gyro [deg/s] : {np.round((gyr[s:e] @ gyr_M.T).std(0), 3)}")
    mc = apply(mag[s:e], mag_b, mag_M)
    print(f"  mag [uT]     : {np.round(mc.std(0), 3)}")

    cal = default_cal()
    if a.cal_in:
        cal.update(json.load(open(a.cal_in)))
    cal.update({"acc_b": acc_b.tolist(), "acc_M": acc_M.tolist(), "gyr_M": gyr_M.tolist(),
                "mag_b": mag_b.tolist(), "mag_M": mag_M.tolist(), "source": f"fit of {a.log.split('/')[-1]}",
                "gyro_bias_dps_poweron": gb.tolist()})
    json.dump(cal, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")
    if a.ino:
        patch_ino(a.ino, cal)
    else:
        print("\n" + calib_block(cal))


def cmd_magfit(a):
    t, acc, gyr, mag = load_log(a.log)
    tt = t - t[0]
    sel = tt >= a.skip
    mag_b, mag_M, rb, ra, nm = fit_mag(mag[sel], a.mag_field)
    mm = mag[sel]
    print(f"log: {len(t)} samples, {t[-1] - t[0]:.0f} s (skipping first {a.skip:g} s)")
    print(f"raw mag range [uT]: min {np.round(mm.min(0), 1)}  max {np.round(mm.max(0), 1)}")
    print("\nMAGNETOMETER (ellipsoid fit -> sphere of radius %.1f uT)" % a.mag_field)
    print(f"  {nm} unique samples. Field-magnitude spread: before {rb.std() / rb.mean() * 100:5.1f} %  ->  "
          f"after {ra.std() / ra.mean() * 100:4.2f} %")
    print(f"  hard iron b [uT]: {np.round(mag_b, 2)}  (|b| = {np.linalg.norm(mag_b):.1f})")
    print(f"  soft iron M =\n{np.array2string(mag_M, precision=4, suppress_small=True)}")
    cal = default_cal()
    cal.update(json.load(open(a.cal)))
    cal.update({"mag_b": mag_b.tolist(), "mag_M": mag_M.tolist(),
                "source": cal.get("source", "") + f" + mag from {a.log.split('/')[-1]}"})
    json.dump(cal, open(a.cal, "w"), indent=2)
    print(f"\nupdated mag in {a.cal} (accel/gyro unchanged)")
    if a.ino:
        patch_ino(a.ino, cal)


def cmd_level(a):
    t, acc, gyr, mag = load_log(a.log)
    cal = json.load(open(a.cal))
    f = apply(acc, np.array(cal["acc_b"]), cal["acc_M"]) @ T_NED_FROM_SENSOR.T
    f = f[len(f) // 10:].mean(0)
    roll = np.degrees(np.arctan2(-f[1], -f[2]))
    pitch = np.degrees(np.arcsin(np.clip(f[0] / np.linalg.norm(f), -1, 1)))
    print(f"board tilt on the level platform: roll {roll:+.3f} deg, pitch {pitch:+.3f} deg")
    cal["mount_roll_deg"], cal["mount_pitch_deg"] = float(roll), float(pitch)
    json.dump(cal, open(a.cal, "w"), indent=2)
    print(f"updated {a.cal}")
    if a.ino:
        patch_ino(a.ino, cal)


def cmd_capture(a):
    import serial  # pyserial
    ser = serial.Serial(a.port, a.baud, timeout=0.05)
    print("Waiting for the ESP32 (it resets when the port opens).")
    print("If nothing happens within ~5 s, press the ESP32 EN/RST button.")
    if a.mode == "calib":
        plan = [(10, "Set the IMU down FLAT and DON'T TOUCH IT (gyro bias / reference)")]
        for i in range(18):
            plan += [(3, f"MOVE: rotate to a NEW orientation (pose {i + 1}/18). Vary the axis!"),
                     (4, f"HOLD STILL (pose {i + 1}/18). Rest it on a face/edge, don't hand-hold")]
        plan += [(90, "MAG DANCE: slowly tumble through EVERY orientation, figure-8s, all faces"),
                 (5, "Set it down and hold still. Done soon...")]
        print("\nTip: good poses = the 6 faces, plus tilted edges/corners propped against a book.")
    elif a.mode == "mag":
        plan = [(5, "Hold the IMU at arm's length, away from laptop/speakers/steel. Get ready..."),
                (a.seconds, "MAG DANCE: slowly rotate through EVERY orientation (360 deg about each axis, flips, figure-8s)")]
    else:
        plan = [(a.seconds, "Keep the IMU still ON THE LEVEL GIMBAL PLATFORM")]
    total = sum(p[0] for p in plan)

    rows, t0, started, last_msg = [], None, False, None
    deadline = time.time() + 30
    while True:
        if not started:
            ser.write(b"r")
            if time.time() > deadline:
                raise SystemExit("ERROR: no RAW data. Is the new firmware flashed? Right port/baud?")
        line = ser.readline().decode(errors="ignore").strip()
        if not line.startswith("RAW,"):
            continue
        parts = line.split(",")
        if len(parts) != 11:
            continue
        v = [float(x) for x in parts[1:]]
        if t0 is None:
            t0, started = v[0], True
            print("\nRecording started.\n")
        el = (v[0] - t0) / 1000.0
        rows.append([el] + v[1:])
        acc_t = 0
        for dur, msg in plan:
            acc_t += dur
            if el < acc_t:
                if msg != last_msg:
                    print(f"[{el:5.0f}/{total} s] {msg}")
                    last_msg = msg
                break
        if el >= total:
            break
    ser.close()
    np.savetxt(a.out, np.array(rows), delimiter=",", header=HEADER, comments="",
               fmt=["%.3f"] + ["%.2f"] * 3 + ["%.4f"] * 6)
    print(f"\nwrote {a.out} ({len(rows)} samples)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="record RAW data from the ESP32")
    c.add_argument("--port", required=True, help="e.g. /dev/ttyUSB0 or COM5")
    c.add_argument("--baud", type=int, default=115200)
    c.add_argument("--mode", choices=["calib", "level", "mag"], default="calib")
    c.add_argument("--seconds", type=float, default=15, help="duration for --mode level / mag (use 90+ for mag)")
    c.add_argument("-o", "--out", default="calib_log.csv")
    f = sub.add_parser("fit", help="fit accel/gyro/mag calibration from a capture")
    f.add_argument("log")
    f.add_argument("--mag-field", type=float, default=52.3,
                   help="local geomagnetic field strength in uT (NOAA calculator). Only scales |m|")
    f.add_argument("--mag-from", type=float, help="use mag samples only from this time [s] (e.g. start of the mag dance)")
    f.add_argument("--mag-to", type=float, help="use mag samples only up to this time [s]")
    f.add_argument("--cal-in", help="existing calibration JSON (keeps its mount angles)")
    f.add_argument("-o", "--out", default="imu_calibration.json")
    f.add_argument("--ino", help="sketch to patch (between BEGIN/END CALIBRATION markers)")
    mf = sub.add_parser("magfit", help="refit only the magnetometer from a --mode mag capture")
    mf.add_argument("log")
    mf.add_argument("--cal", default="imu_calibration.json", help="existing calibration JSON to update")
    mf.add_argument("--skip", type=float, default=5.0, help="ignore the first N seconds (get-ready time)")
    mf.add_argument("--mag-field", type=float, default=52.3)
    mf.add_argument("--ino")
    lv = sub.add_parser("level", help="measure board tilt on the level platform")
    lv.add_argument("log")
    lv.add_argument("--cal", default="imu_calibration.json")
    lv.add_argument("--ino")
    a = ap.parse_args()
    {"fit": cmd_fit, "level": cmd_level, "capture": cmd_capture, "magfit": cmd_magfit}[a.cmd](a)


if __name__ == "__main__":
    main()
