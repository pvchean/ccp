#!/usr/bin/env python3
"""
BNO055 sensor error model and motion simulator.

Every sensor-error number below comes from the Bosch BNO055 datasheet,
BST-BNO055-DS000-18, Revision 1.8 (October 2021), Section 1.2, unless it is
marked ASSUMPTION. The datasheet gives "typ" and "max" values. This model
treats "typ" as one standard deviation and clips random draws at "max".

Important datasheet fact (Section 3.6): in non-fusion modes such as AMG, the
BNO055 outputs *un-calibrated* sensor data. None of the errors below are
removed by the chip, so we must calibrate them ourselves.

Measurement model used for each sensor (BNO055 sensor frame, library units):

    raw = quantize( S @ x_true + b + noise )

    S = (I + diag(scale_err)) @ (I + cross_axis) @ R_align   (accel, gyro)
    S = soft_iron  (incl. gain error),  b = zero-B offset + hard iron  (mag)

Usage:
    python3 imu_sim.py sensor --seed 7 -o sensor.json
    python3 imu_sim.py calib  --sensor sensor.json -o calib_log.csv
    python3 imu_sim.py gimbal --sensor sensor.json --scenario pitch --period 2 \
                              -o pitch_T2_raw.csv --truth pitch_T2_truth.csv
"""
import argparse
import json
import numpy as np

G = 9.80665
D2R = np.pi / 180.0

# ---------------------------------------------------------------------------
# Datasheet parameters (BST-BNO055-DS000-18 rev 1.8, Section 1.2)
# ---------------------------------------------------------------------------
DS = {
    # Accelerometer
    "acc_offset_typ_mg": 80.0,      # Zero-g offset, typ +/-80 mg
    "acc_offset_max_mg": 150.0,     #                max +/-150 mg
    "acc_sens_tol_typ": 0.01,       # Sensitivity tolerance typ +/-1 %
    "acc_sens_tol_max": 0.04,       #                       max +/-4 %
    "acc_cross_typ": 0.01,          # Cross-axis sensitivity typ 1 %
    "acc_cross_max": 0.02,          #                        max 2 %
    "acc_align_typ_deg": 0.5,       # Alignment error vs package typ 0.5 deg
    "acc_align_max_deg": 2.0,       #                            max 2 deg
    "acc_noise_ug_rthz": 150.0,     # Output noise density 150 ug/sqrt(Hz)
    "acc_bw_hz": 250.0,             # bandwidth we configure (ACC_CONFIG = 0x15)
    "acc_lsb": 0.01,                # 1 m/s^2 = 100 LSB
    "acc_tco_mg_per_K": 1.0,        # Zero-g offset temp drift typ 1 mg/K
    # Gyroscope
    "gyr_offset_typ_dps": 1.0,      # Zero-rate offset typ +/-1 deg/s
    "gyr_offset_max_dps": 3.0,      #                  max +/-3 deg/s
    "gyr_sens_tol_typ": 0.01,       # Sensitivity tolerance typ +/-1 %
    "gyr_sens_tol_max": 0.03,       #                       max +/-3 %
    "gyr_cross_typ": 0.01,          # Cross-axis sensitivity typ +/-1 %
    "gyr_cross_max": 0.03,          #                        max +/-3 %
    "gyr_noise_dps_rthz": 0.014,    # 0.014 deg/s/sqrt(Hz) (0.1 deg/s rms @ 47 Hz)
    "gyr_bw_hz": 230.0,             # bandwidth we configure (GYR_CONFIG_0 = 0x08)
    "gyr_lsb": 1.0 / 16.0,          # 1 deg/s = 16 LSB
    "gyr_tco_dps_per_K": 0.015,     # Zero-rate offset temp drift typ 0.015 deg/s/K
    # Magnetometer
    "mag_offset_typ_uT": 40.0,      # Zero-B offset typ +/-40 uT (uncalibrated)
    "mag_gain_err_typ": 0.05,       # Gain error typ +/-5 %
    "mag_gain_err_max": 0.08,       #            max +/-8 %
    "mag_noise_uT": 0.6,            # Output noise, regular preset 0.6 uT rms
    "mag_odr_hz": 30.0,             # ODR we configure (MAG_CONFIG = 0x0F)
    "mag_lsb": 1.0 / 16.0,          # 1 uT = 16 LSB
}

# ASSUMPTIONS (not in the datasheet: these depend on your board and wiring)
ASSUME = {
    "hard_iron_uT": 15.0,           # extra offset from the PCB, ESP32, wires, headers
    "soft_iron_diag": 0.04,         # soft-iron stretch per axis (1 sigma)
    "soft_iron_offdiag": 0.03,      # soft-iron coupling between axes (1 sigma)
    "warmup_dT_K": 3.0,             # self-heating after power-on
    "warmup_tau_s": 180.0,          # self-heating time constant
    "enbw_factor": 1.11,            # noise bandwidth of a 2nd-order filter = 1.11 * f_c
}

# Approximate geomagnetic field, central Ohio (NED, uT). ASSUMPTION: look up
# your exact value with NOAA's magnetic field calculator if you need it.
B_NED = np.array([19.6, -2.4, 48.4])


# ---------------------------------------------------------------------------
# Rotation helpers (aerospace 3-2-1 Euler, C_bn maps NED -> body)
# ---------------------------------------------------------------------------
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def expm_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def euler_to_dcm(phi, th, psi):
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(th), np.sin(th), np.cos(psi), np.sin(psi)
    return np.array([
        [ct * cp, ct * sp, -st],
        [sf * st * cp - cf * sp, sf * st * sp + cf * cp, sf * ct],
        [cf * st * cp + sf * sp, cf * st * sp - sf * cp, cf * ct]])


def dcm_to_euler(C):
    return (np.arctan2(C[1, 2], C[2, 2]),
            np.arctan2(-C[0, 2], np.hypot(C[0, 0], C[0, 1])),
            np.arctan2(C[0, 1], C[0, 0]))


def rotvec_from_dcm(R):
    """Rotation vector a with R = expm_so3(a). Stable near 180 deg (uses quaternion)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        v = np.zeros(3)
        v[i] = 0.25 * s
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        w = (R[k, j] - R[j, k]) / s
        x, y, z = v
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    vn = np.linalg.norm([x, y, z])
    if vn < 1e-12:
        return np.zeros(3)
    return 2 * np.arctan2(vn, w) * np.array([x, y, z]) / vn


# NED body frame <-> BNO055 sensor frame (180 deg about x; matches the firmware)
T_NED_FROM_SENSOR = np.diag([1.0, -1.0, -1.0])


# ---------------------------------------------------------------------------
# Random sensor instance drawn from the datasheet distributions
# ---------------------------------------------------------------------------
def _draw(rng, typ, mx, size):
    return np.clip(rng.normal(0, typ, size), -mx, mx)


def make_sensor(seed):
    rng = np.random.default_rng(seed)

    def inertial_S(sens_typ, sens_max, cross_typ, cross_max, align_typ, align_max):
        scale = _draw(rng, sens_typ, sens_max, 3)
        cross = np.zeros((3, 3))
        off = ~np.eye(3, dtype=bool)
        cross[off] = _draw(rng, cross_typ, cross_max, 6)
        align = expm_so3(_draw(rng, align_typ, align_max, 3) * D2R) if align_typ else np.eye(3)
        return (np.eye(3) + np.diag(scale)) @ (np.eye(3) + cross) @ align

    acc_S = inertial_S(DS["acc_sens_tol_typ"], DS["acc_sens_tol_max"], DS["acc_cross_typ"],
                       DS["acc_cross_max"], DS["acc_align_typ_deg"], DS["acc_align_max_deg"])
    acc_b = _draw(rng, DS["acc_offset_typ_mg"], DS["acc_offset_max_mg"], 3) * 1e-3 * G
    gyr_S = inertial_S(DS["gyr_sens_tol_typ"], DS["gyr_sens_tol_max"], DS["gyr_cross_typ"],
                       DS["gyr_cross_max"], 0.0, 0.0)
    gyr_b = _draw(rng, DS["gyr_offset_typ_dps"], DS["gyr_offset_max_dps"], 3)
    gyr_tco = rng.normal(0, DS["gyr_tco_dps_per_K"], 3)
    acc_tco = rng.normal(0, DS["acc_tco_mg_per_K"], 3) * 1e-3 * G

    gain = np.diag(1 + _draw(rng, DS["mag_gain_err_typ"], DS["mag_gain_err_max"], 3))
    E = np.diag(rng.normal(0, ASSUME["soft_iron_diag"], 3))
    o = rng.normal(0, ASSUME["soft_iron_offdiag"], 3)
    E[0, 1] = E[1, 0] = o[0]
    E[0, 2] = E[2, 0] = o[1]
    E[1, 2] = E[2, 1] = o[2]
    mag_S = (np.eye(3) + E) @ gain
    mag_b = rng.normal(0, DS["mag_offset_typ_uT"], 3) + rng.normal(0, ASSUME["hard_iron_uT"], 3)

    return {"seed": seed,
            "acc_S": acc_S.tolist(), "acc_b": acc_b.tolist(), "acc_tco": acc_tco.tolist(),
            "gyr_S": gyr_S.tolist(), "gyr_b_dps": gyr_b.tolist(), "gyr_tco": gyr_tco.tolist(),
            "mag_S": mag_S.tolist(), "mag_b": mag_b.tolist()}


# ---------------------------------------------------------------------------
# Sensor measurement generation
# ---------------------------------------------------------------------------
def measure(sensor, t, f_body, w_body, C_bn, seed=0, ideal=False):
    """f_body: specific force in NED body (m/s^2), w_body: rad/s, C_bn: (N,3,3).
    Returns raw (N,9) in sensor frame & library units: m/s^2, deg/s, uT."""
    rng = np.random.default_rng(seed + 1000)
    n = len(t)
    T = T_NED_FROM_SENSOR
    acc_true = f_body @ T.T                      # sensor frame
    gyr_true = (w_body / D2R) @ T.T              # deg/s, sensor frame
    mag_true = np.einsum("nij,j->ni", C_bn, B_NED) @ T.T
    if ideal:
        return np.hstack([acc_true, gyr_true, mag_true])

    dT = ASSUME["warmup_dT_K"] * (1 - np.exp(-t / ASSUME["warmup_tau_s"]))[:, None]
    fs = 1.0 / np.median(np.diff(t))
    sd_acc = DS["acc_noise_ug_rthz"] * 1e-6 * G * np.sqrt(ASSUME["enbw_factor"] * DS["acc_bw_hz"])
    sd_gyr = DS["gyr_noise_dps_rthz"] * np.sqrt(ASSUME["enbw_factor"] * DS["gyr_bw_hz"])

    acc = acc_true @ np.array(sensor["acc_S"]).T + np.array(sensor["acc_b"]) \
        + dT * np.array(sensor["acc_tco"]) + rng.normal(0, sd_acc, (n, 3))
    gyr = gyr_true @ np.array(sensor["gyr_S"]).T + np.array(sensor["gyr_b_dps"]) \
        + dT * np.array(sensor["gyr_tco"]) + rng.normal(0, sd_gyr, (n, 3))

    # Magnetometer: new sample at 30 Hz, held in between (sample-and-hold)
    k_upd = np.floor(t * DS["mag_odr_hz"]).astype(int)
    first = np.r_[True, k_upd[1:] != k_upd[:-1]]
    idx = np.maximum.accumulate(np.where(first, np.arange(n), 0))
    mag_noise = np.zeros((n, 3))
    mag_noise[first] = rng.normal(0, DS["mag_noise_uT"], (first.sum(), 3))
    mag = (mag_true @ np.array(sensor["mag_S"]).T + np.array(sensor["mag_b"]) + mag_noise)[idx]

    q = lambda x, lsb: np.round(x / lsb) * lsb
    return np.hstack([q(acc, DS["acc_lsb"]), q(gyr, DS["gyr_lsb"]), q(mag, DS["mag_lsb"])])


def specific_force(C_bn, w, wdot, lever):
    """Gravity reaction plus lever-arm acceleration for rotation about a fixed pivot."""
    f = np.einsum("nij,j->ni", C_bn, np.array([0, 0, -G]))
    a_lin = np.cross(wdot, lever) + np.cross(w, np.cross(w, lever))
    return f + a_lin


# ---------------------------------------------------------------------------
# Trajectories
# ---------------------------------------------------------------------------
def gimbal_trajectory(scenario, period, duration=40.0, lead=12.0, fs=1000.0,
                      amp_deg=30.0, psi0_deg=20.0, lever=(0.0, 0.0, -0.03)):
    """Gimbal test from the project sheet. The first `lead` seconds are
    stationary (firmware startup + calibration), then the sine motion starts."""
    t = np.arange(0, duration, 1 / fs)
    tm = np.clip(t - lead, 0, None)
    w0 = 2 * np.pi / period
    A = amp_deg * D2R
    # Ramp the amplitude in over one period so motion starts smoothly
    ramp = np.clip(tm / period, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    phi = np.zeros_like(t)
    th = np.zeros_like(t)
    if scenario in ("pitch", "combo"):
        th = A * ramp * np.sin(w0 * tm)
    if scenario in ("roll", "combo"):
        ph = 0.5 * np.pi if scenario == "combo" else 0.0   # combo: roll leads pitch by 90 deg
        phi = A * ramp * np.sin(w0 * tm + ph)
    psi = np.full_like(t, psi0_deg * D2R)

    phid, thd, psid = (np.gradient(x, t) for x in (phi, th, psi))
    p = phid - psid * np.sin(th)
    q = thd * np.cos(phi) + psid * np.sin(phi) * np.cos(th)
    r = -thd * np.sin(phi) + psid * np.cos(phi) * np.cos(th)
    w = np.stack([p, q, r], 1)
    wdot = np.gradient(w, t, axis=0)
    C = np.array([euler_to_dcm(a, b, c) for a, b, c in zip(phi, th, psi)])
    f = specific_force(C, w, wdot, np.array(lever))
    return t, f, w, C, np.stack([phi, th, psi], 1)


def calibration_trajectory(seed=0, fs=1000.0, still0=10.0, hold=4.0, move=3.0, dance=45.0):
    """Mimics the guided calibration routine: hold still, then ~18 different
    static poses joined by rotations, then a 'figure-8 dance' for the magnetometer."""
    rng = np.random.default_rng(seed + 55)
    poses_deg = [(180, 0), (90, 0), (-90, 0), (0, 90), (0, -90), (45, 0), (-45, 0),
                 (135, 0), (-135, 0), (0, 45), (0, -45), (45, 45), (-45, -45),
                 (135, 30), (-135, -30), (30, -60), (-30, 60), (0, 0)]
    order = rng.permutation(len(poses_deg) - 1)
    poses = [poses_deg[i] for i in order] + [poses_deg[-1]]
    dt = 1 / fs
    C = euler_to_dcm(0, 0, rng.uniform(-np.pi, np.pi))
    Cs, ws = [], []

    def hold_for(sec):
        for _ in range(int(sec * fs)):
            Cs.append(C.copy())
            ws.append(np.zeros(3))

    hold_for(still0)
    for ph, th in poses:
        target = euler_to_dcm(ph * D2R, th * D2R, rng.uniform(-np.pi, np.pi))
        a = rotvec_from_dcm((target @ C.T).T)   # C_target = exp(-[a]x) C
        n = int(move * fs)
        s = 0.5 * (1 - np.cos(np.pi * np.arange(n + 1) / n))     # smooth 0 -> 1
        for k in range(n):
            wk = a * (s[k + 1] - s[k]) / dt
            C = expm_so3(-wk * dt) @ C
            Cs.append(C.copy())
            ws.append(wk)
        C = target
        hold_for(hold)
    # Magnetometer dance: smooth random rotation covering many headings/tilts
    n = int(dance * fs)
    tt = np.arange(n) * dt
    freqs = rng.uniform(0.1, 0.4, (3, 3))
    phs = rng.uniform(0, 2 * np.pi, (3, 3))
    for k in range(n):
        wk = np.array([np.sum(1.6 * np.sin(2 * np.pi * freqs[i] * tt[k] + phs[i])) / 1.7 for i in range(3)])
        C = expm_so3(-wk * dt) @ C
        Cs.append(C.copy())
        ws.append(wk)
    hold_for(3.0)
    Cs = np.array(Cs)
    w = np.array(ws)
    t = np.arange(len(Cs)) * dt
    f = specific_force(Cs, w, np.gradient(w, t, axis=0), np.zeros(3))  # held at its center
    return t, f, w, Cs


# ---------------------------------------------------------------------------
# File output (same CSV layout the firmware RAW mode / capture tool produces)
# ---------------------------------------------------------------------------
HEADER = "t_s,ax,ay,az,gx,gy,gz,mx,my,mz"


def write_raw(path, t, raw, decimate=1):
    data = np.column_stack([t, raw])[::decimate]
    np.savetxt(path, data, delimiter=",", header=HEADER, comments="",
               fmt=["%.4f"] + ["%.2f"] * 3 + ["%.4f"] * 6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sensor", help="draw a random BNO055 error instance")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("-o", "--out", default="sensor.json")
    c = sub.add_parser("calib", help="simulate a calibration log (100 Hz, like RAW mode)")
    c.add_argument("--sensor", required=True)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("-o", "--out", default="calib_log.csv")
    g = sub.add_parser("gimbal", help="simulate a gimbal test (1 kHz raw + truth)")
    g.add_argument("--sensor", required=True)
    g.add_argument("--scenario", choices=["still", "pitch", "roll", "combo"], required=True)
    g.add_argument("--period", type=float, default=2.0)
    g.add_argument("--seed", type=int, default=2)
    g.add_argument("--ideal", action="store_true", help="perfect sensor (no errors)")
    g.add_argument("-o", "--out", required=True)
    g.add_argument("--truth", required=True)
    a = ap.parse_args()

    if a.cmd == "sensor":
        sen = make_sensor(a.seed)
        with open(a.out, "w") as fh:
            json.dump(sen, fh, indent=2)
        print(f"wrote {a.out}")
        return
    sen = json.load(open(a.sensor))
    if a.cmd == "calib":
        t, f, w, C = calibration_trajectory(seed=a.seed)
        raw = measure(sen, t, f, w, C, seed=a.seed)
        write_raw(a.out, t, raw, decimate=10)            # 1 kHz -> 100 Hz
        print(f"wrote {a.out} ({len(t) // 10} samples, {t[-1]:.0f} s)")
    else:
        still = a.scenario == "still"
        t, f, w, C, eul = gimbal_trajectory("pitch" if still else a.scenario, a.period,
                                            amp_deg=0.0 if still else 30.0)
        raw = measure(sen, t, f, w, C, seed=a.seed, ideal=a.ideal)
        write_raw(a.out, t, raw)
        np.savetxt(a.truth, np.column_stack([t, eul]), delimiter=",",
                   header="t_s,phi,theta,psi", comments="", fmt="%.6f")


if __name__ == "__main__":
    main()
