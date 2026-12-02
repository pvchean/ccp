#!/usr/bin/env python3
"""Live 3D viewer for the ESP32 + BNO055 quaternion EKF sketch.

Reads the sketch's normal telemetry (no firmware change needed):
    Roll_EKF:..  Pitch_EKF:..  Yaw_EKF:..  Roll_RawAcc:..  Pitch_RawAcc:..   (degrees, tab separated)

Shows
  * solid box  = EKF attitude (roll/pitch/yaw, aerospace ZYX, NED: x forward, y right, z down)
  * wire box   = accelerometer-only roll/pitch (yaw 0): what you get without the filter
  * strip charts of roll, pitch, yaw
  * drift readout: change in EKF angles since you pressed 'z' (deg and deg/min)

Keys:  z = zero the drift reference (do this while the board is sitting still)
       r = clear the strip charts
       q = quit

Usage:
    .venv/bin/python viewer.py --port /dev/ttyACM0
    .venv/bin/python viewer.py --demo          # synthetic data, no hardware
    add  --log run.csv  to record everything.
Close other serial programs first (Serial Monitor, miniterm, calibrate_imu.py).
"""
import argparse
import collections
import re
import sys
import threading
import time

import numpy as np

FIELD = re.compile(r"(Roll_EKF|Pitch_EKF|Yaw_EKF|Roll_RawAcc|Pitch_RawAcc):\s*(-?\d+\.?\d*)")
KEYS = ["Roll_EKF", "Pitch_EKF", "Yaw_EKF", "Roll_RawAcc", "Pitch_RawAcc"]
HIST_S = 30.0


def rot_zyx(roll, pitch, yaw):
    r, p, y = np.radians([roll, pitch, yaw])
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx          # body -> NED


# board-shaped box: 6 (x fwd) x 4 (y right) x 1 (z down)
V = np.array([[sx * 3.0, sy * 2.0, sz * 0.5] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
FACES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


class Source:
    """Background thread that fills self.latest with the newest sample dict."""

    def __init__(self, port, baud, demo, logpath):
        self.latest, self.lock, self.n = None, threading.Lock(), 0
        self.log = open(logpath, "w") if logpath else None
        if self.log:
            self.log.write("t_s," + ",".join(KEYS) + "\n")
        self.t0 = time.time()
        self.queue = collections.deque(maxlen=20000)
        target = self._demo if demo else self._serial
        self.err = None
        threading.Thread(target=target, args=(port, baud), daemon=True).start()

    def _push(self, d):
        t = time.time() - self.t0
        with self.lock:
            self.latest = d
            self.queue.append((t, d))
            self.n += 1
        if self.log:
            self.log.write(f"{t:.3f}," + ",".join(f"{d[k]:.2f}" for k in KEYS) + "\n")

    def _serial(self, port, baud):
        try:
            import serial
            ser = serial.Serial(port, baud, timeout=0.2)
        except Exception as e:              # noqa: BLE001
            self.err = f"cannot open {port}: {e}"
            return
        while True:
            try:
                line = ser.readline().decode(errors="ignore")
            except Exception as e:          # noqa: BLE001
                self.err = f"serial error: {e}"
                return
            found = dict(FIELD.findall(line))
            if len(found) == 5:
                self._push({k: float(found[k]) for k in KEYS})

    def _demo(self, port, baud):
        rng = np.random.default_rng(0)
        while True:
            t = time.time() - self.t0
            roll = 25 * np.sin(0.7 * t)
            pitch = 15 * np.sin(0.45 * t + 1)
            yaw = 40 * np.sin(0.2 * t) + 0.5 * t          # slow drift
            self._push({"Roll_EKF": roll, "Pitch_EKF": pitch, "Yaw_EKF": yaw,
                        "Roll_RawAcc": roll + rng.normal(0, 1.5), "Pitch_RawAcc": pitch + rng.normal(0, 1.5)})
            time.sleep(0.02)

    def drain(self):
        with self.lock:
            items = list(self.queue)
            self.queue.clear()
        return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="e.g. /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--demo", action="store_true", help="synthetic data instead of serial")
    ap.add_argument("--log", help="record to this CSV")
    ap.add_argument("--save-frame", help="render ~2 s of data to this PNG and exit (headless test)")
    a = ap.parse_args()
    if not a.demo and not a.port:
        ap.error("give --port or --demo")

    import matplotlib
    if a.save_frame:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    src = Source(a.port, a.baud, a.demo, a.log)

    fig = plt.figure(figsize=(12, 6.5))
    ax3 = fig.add_axes([0.01, 0.05, 0.50, 0.90], projection="3d")
    axr, axp, axy = (fig.add_axes([0.58, y, 0.40, 0.25]) for y in (0.70, 0.38, 0.06))
    ax3.set_xlim(-4, 4); ax3.set_ylim(-4, 4); ax3.set_zlim(4, -4)       # z down
    ax3.set_xlabel("X fwd (N)"); ax3.set_ylabel("Y right (E)"); ax3.set_zlabel("Z down")
    ax3.view_init(elev=22, azim=-125)
    ax3.set_box_aspect((1, 1, 1))
    ax3.plot([-4, 4], [0, 0], [0, 0], color="0.8", lw=0.8)
    ax3.plot([0, 0], [-4, 4], [0, 0], color="0.8", lw=0.8)

    solid = Poly3DCollection([V[f] for f in FACES], alpha=0.75, edgecolor="k")
    solid.set_facecolor(["#4C78A8", "#4C78A8", "#72B7B2", "#72B7B2", "#F58518", "#E45756"])
    ax3.add_collection3d(solid)
    ghost_lines = [ax3.plot([0, 0], [0, 0], [0, 0], color="#E45756", lw=1.2, ls="--")[0] for _ in EDGES]
    nose = ax3.plot([0, 0], [0, 0], [0, 0], color="k", lw=3)[0]            # +X marker
    title = ax3.set_title("waiting for data...")
    legend_txt = fig.text(0.02, 0.02, "solid = EKF   dashed red = accel-only (no yaw)   [z] zero drift  [r] clear  [q] quit",
                          fontsize=8)
    hud = fig.text(0.02, 0.95, "", family="monospace", fontsize=9, va="top")

    lines = {}
    for axx, name, col in ((axr, "Roll", "#4C78A8"), (axp, "Pitch", "#54A24B"), (axy, "Yaw", "#B279A2")):
        lines[name + "_EKF"], = axx.plot([], [], color=col, lw=1.4, label="EKF")
        if name != "Yaw":
            lines[name + "_RawAcc"], = axx.plot([], [], color="#E45756", lw=0.8, alpha=0.7, label="accel only")
        axx.set_ylabel(f"{name} [deg]"); axx.grid(alpha=0.3); axx.legend(loc="upper left", fontsize=7)
    axy.set_xlabel("time [s]")

    hist = {k: collections.deque() for k in KEYS}
    ts = collections.deque()
    state = {"ref": None, "ref_t": None, "last": None}

    def on_key(ev):
        if ev.key == "z" and state["last"] is not None:
            state["ref"], state["ref_t"] = dict(state["last"]), time.time()
        elif ev.key == "r":
            ts.clear(); [h.clear() for h in hist.values()]
        elif ev.key == "q":
            plt.close(fig)
    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_):
        if src.err:
            title.set_text(src.err)
        for t, d in src.drain():
            ts.append(t)
            for k in KEYS:
                hist[k].append(d[k])
            state["last"] = d
        while ts and ts[0] < ts[-1] - HIST_S if ts else False:
            ts.popleft(); [h.popleft() for h in hist.values()]
        d = state["last"]
        if d is None:
            return
        R = rot_zyx(d["Roll_EKF"], d["Pitch_EKF"], d["Yaw_EKF"])
        P = V @ R.T
        solid.set_verts([P[f] for f in FACES])
        Rg = rot_zyx(d["Roll_RawAcc"], d["Pitch_RawAcc"], 0.0)
        G = V @ Rg.T
        for ln, (i, j) in zip(ghost_lines, EDGES):
            ln.set_data_3d([G[i, 0], G[j, 0]], [G[i, 1], G[j, 1]], [G[i, 2], G[j, 2]])
        tip = R @ np.array([3.8, 0, 0])
        nose.set_data_3d([0, tip[0]], [0, tip[1]], [0, tip[2]])
        title.set_text(f"EKF  roll {d['Roll_EKF']:+7.2f}   pitch {d['Pitch_EKF']:+7.2f}   yaw {d['Yaw_EKF']:+7.2f}")

        msg = f"samples {src.n}\n"
        if state["ref"]:
            dt = max(time.time() - state["ref_t"], 1e-3)
            dy = d["Yaw_EKF"] - state["ref"]["Yaw_EKF"]
            dyaw = (dy + 180) % 360 - 180
            dr = d["Roll_EKF"] - state["ref"]["Roll_EKF"]
            dp = d["Pitch_EKF"] - state["ref"]["Pitch_EKF"]
            msg += (f"since zero ({dt:5.0f} s):\n  d_roll  {dr:+6.2f} deg  ({dr / dt * 60:+6.2f} /min)\n"
                    f"  d_pitch {dp:+6.2f} deg  ({dp / dt * 60:+6.2f} /min)\n"
                    f"  d_yaw   {dyaw:+6.2f} deg  ({dyaw / dt * 60:+6.2f} /min)")
        else:
            msg += "press [z] while still to measure drift"
        hud.set_text(msg)

        if len(ts) > 2:
            x = np.array(ts) - ts[-1]
            for k, ln in lines.items():
                ln.set_data(x, np.array(hist[k]))
            for axx, ks in ((axr, ["Roll_EKF", "Roll_RawAcc"]), (axp, ["Pitch_EKF", "Pitch_RawAcc"]), (axy, ["Yaw_EKF"])):
                lo = min(min(hist[k]) for k in ks); hi = max(max(hist[k]) for k in ks)
                pad = max(2.0, 0.1 * (hi - lo))
                axx.set_xlim(-HIST_S, 0); axx.set_ylim(lo - pad, hi + pad)

    if a.save_frame:
        for _ in range(100):
            time.sleep(0.02)
            update(None)
        fig.savefig(a.save_frame, dpi=90)
        print("saved", a.save_frame, "samples", src.n)
        return
    anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)   # noqa: F841
    plt.show()


if __name__ == "__main__":
    sys.exit(main())
