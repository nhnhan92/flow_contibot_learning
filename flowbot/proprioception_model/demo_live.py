"""
demo_live.py — Real-time tip-position estimate vs OptiTrack ground truth.

Two modes, chosen by whether --ckpt_dir is given:
  proprioception (--ckpt_dir given) : estimate = proprioception model's prediction
                                      from PWM + flow sensors
  forward kinematics (no --ckpt_dir): estimate = kinematic model's tip position pc
                                      from the PWM command (--pressure_model)
Everything else is identical: the same live update, and the OptiTrack ground
truth evaluates whichever estimate is active (X/Y/Z error panels, MAE).

Layout:
  Left  : fixed-bounds 3D scatter  blue=estimate  green=GT (OptiTrack)
  Right : rolling-window panels — X/Y/Z estimate error + Euclidean (3D) error

Usage
-----
    # proprioception model
    python flowbot/proprioception_model/demo_live.py \
        --ckpt_dir flowbot/proprioception_model/checkpoints/free_human/freeload

    # forward kinematic model
    python flowbot/proprioception_model/demo_live.py
    python flowbot/proprioception_model/demo_live.py --pressure_model learned

    # Disable OptiTrack:
    python ... --no_optitrack

    # Record to MP4:
    python ... --record

    # Replay from a saved CSV (no hardware):
    python ... --csv_run data/flow_tip/seed1.csv
    python ... --csv_run data/TROpaper_data/paper_data/circle/circle_z12.5r20_PID_20260708_092451_3.53.csv
    # same log, resending every logged PWM at its original time (step()/PID sequence)
    python ... --csv_run data/TROpaper_data/paper_data/circle/circle_z12.5r20_PID_20260708_092451_3.53.csv \\
               --csv_mode trajectory [--replay_speed 0.5]

Terminal commands:
    r           random PWM
    5 10 20     set PWM
    q           quit

Coordinate frame
----------------
Model predicts in opti_to_manip frame (same as opti_x_mm training labels).
OptiTrack GT is also read in opti_to_manip frame.  No extra flip applied.
Both are relative to the rest pose (GT origin = position at start-up), so the
forward-kinematics pc is reported relative to its own rest pose too:
pc(pwm) - pc(pwm = 0 0 0).  --pred_signs applies to the estimate in both modes.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

_PROG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROG_DIR not in sys.path:
    sys.path.insert(0, _PROG_DIR)

from flowbot.proprioception_model.dataset import (
    StandardScaler,
    _compute_features,
    parse_feature_groups,
    FEATURE_NAMES,
)
from flowbot.proprioception_model.model import PropMLP, PlainMLP

BAUD_RATE = 115200
N_WINDOW  = 100


class SerialReader:
    """Background thread reading proc_flow1/2/3 + current PWM from Arduino CSV."""

    def __init__(self, ser, maxlen: int = 200):
        self._ser    = ser
        self._buf: deque = deque(maxlen=maxlen)
        self._lock   = threading.Lock()
        self._stop   = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                line = self._ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception:
                break
            if not line or not line[0].isdigit():
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            try:
                row = {
                    "proc_flow1": float(parts[2]),
                    "proc_flow2": float(parts[4]),
                    "proc_flow3": float(parts[6]),
                    # pwm_cur NOT read — it includes Arduino base offset (149+),
                    # but the model expects 0–26 command values.
                }
            except (ValueError, IndexError):
                continue
            with self._lock:
                self._buf.append(row)

    def latest(self) -> Optional[dict]:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def stop(self):
        self._stop.set()


REST_Z_MM = 82.0 + 13.5   # l0 + lu: tip height at rest in the IK (absolute) frame


def load_csv_trajectory(path: str) -> list:
    """
    Every row of an execute_task(_pid) log for --csv_mode trajectory:
    [{"t": s since first row, "pwm": (3,) float, "ref": (3,) mm or None}, ...].

    The log holds every PWM the run actually sent (fb.step() during MOVE, PID
    corrections during HOLD), so replaying it row by row at the logged times
    reproduces the original command sequence. ref = commanded target minus the
    rest height (same rest-relative frame as the model / OptiTrack here).
    """
    import pandas as pd
    df = pd.read_csv(path)
    need = {"t_s", "pwm_1", "pwm_2", "pwm_3", "cmd_pc_x", "cmd_pc_y", "cmd_pc_z"}
    if not need <= set(df.columns):
        raise SystemExit(f"[demo] --csv_mode trajectory needs an execute_task(_pid) log "
                         f"(columns {sorted(need)}); {Path(path).name} has {list(df.columns)}")
    df = df.dropna(subset=["t_s", "pwm_1", "pwm_2", "pwm_3"]).reset_index(drop=True)
    t = df["t_s"].values.astype(float)
    t = t - t[0]
    rest = np.array([0.0, 0.0, REST_Z_MM])
    out = []
    for i, r in df.iterrows():
        ref = np.array([r.cmd_pc_x, r.cmd_pc_y, r.cmd_pc_z], dtype=float)
        out.append({"t": float(t[i]),
                    "pwm": np.array([r.pwm_1, r.pwm_2, r.pwm_3], dtype=np.float32),
                    "ref": None if np.isnan(ref).any() else ref - rest})
    n_change = int((np.abs(np.diff(df[["pwm_1", "pwm_2", "pwm_3"]].values, axis=0)).sum(1) > 0).sum())
    print(f"[demo] {Path(path).name}: trajectory replay, {len(out)} rows over {t[-1]:.1f} s "
          f"({n_change} PWM changes)")
    return out


def load_csv_waypoints(path: str) -> list:
    """
    Waypoints for --csv_run as [{"pwm": (3,) float, "ref": (3,) mm or None}, ...].

    Accepted formats
      * collect_free_human / test_pos CSVs (pwm1_cmd.., opti_x_mm..): every row is a
        waypoint, ref = its OptiTrack position (already relative to rest).
      * execute_task(_pid) logs (pwm_1.., cmd_pc_x.., e.g. paper_data/circle): logged
        continuously, so one waypoint per hold phase (cmd_pc constant) using the PWM at
        the END of the hold (what the FF/PID settled on); ref = commanded target minus
        the rest height, i.e. the same rest-relative frame as the model / OptiTrack here.
    """
    import pandas as pd
    df = pd.read_csv(path)
    cols = set(df.columns)

    def _ref(r, names, z_off=0.0):
        v = np.array([r[n] for n in names], dtype=float)
        return None if np.isnan(v).any() else v - np.array([0.0, 0.0, z_off])

    out = []
    if {"pwm1_cmd", "pwm2_cmd", "pwm3_cmd"} <= cols:
        ref_cols = ["opti_x_mm", "opti_y_mm", "opti_z_mm"] if "opti_x_mm" in cols else None
        for _, r in df.dropna(subset=["pwm1_cmd", "pwm2_cmd", "pwm3_cmd"]).iterrows():
            out.append({"pwm": np.array([r.pwm1_cmd, r.pwm2_cmd, r.pwm3_cmd], dtype=np.float32),
                        "ref": _ref(r, ref_cols) if ref_cols else None})
        return out

    if {"pwm_1", "pwm_2", "pwm_3", "cmd_pc_x", "cmd_pc_y", "cmd_pc_z"} <= cols:
        cmd = df[["cmd_pc_x", "cmd_pc_y", "cmd_pc_z"]].values.astype(float)
        moving = np.r_[True, np.linalg.norm(np.diff(cmd, axis=0), axis=1) > 0.01]
        seg = np.cumsum(moving)                       # new segment whenever cmd_pc changes
        for s_id in np.unique(seg):
            idx = np.where(seg == s_id)[0]
            if len(idx) < 2:                          # transit row, not a hold
                continue
            r = df.iloc[idx[-1]]
            out.append({"pwm": np.array([r.pwm_1, r.pwm_2, r.pwm_3], dtype=np.float32),
                        "ref": _ref(r, ["cmd_pc_x", "cmd_pc_y", "cmd_pc_z"], REST_Z_MM)})
        print(f"[demo] {Path(path).name}: task log, {len(df)} rows -> {len(out)} hold waypoints "
              f"(PWM at end of each hold; ref = commanded target, rest-relative)")
        return out

    raise SystemExit(f"[demo] {path}: unknown CSV format. Need pwm1_cmd/pwm2_cmd/pwm3_cmd "
                     f"(collection CSV) or pwm_1..3 + cmd_pc_x..z (execute_task log). "
                     f"Columns: {list(df.columns)}")


def _apply_gt_signs(xyz: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Multiply each axis by its sign (+1 or -1) to align live GT with training frame."""
    return xyz.astype(float) * signs


def _default_port() -> str:
    import serial.tools.list_ports
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if any(k in (p.description or "").lower()
               for k in ("arduino", "ch340", "cp210", "usb serial")):
            return p.device
    return ports[0].device if ports else ("COM9" if sys.platform == "win32" else "/dev/ttyACM0")



def main():
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import matplotlib.gridspec as gridspec

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir",    default=None,
                        help="Proprioception checkpoint dir. Given: estimate = model prediction. "
                             "Omitted: estimate = forward kinematic model's pc.")
    parser.add_argument("--pressure_model", choices=["linear", "learned", "direct"], default="direct",
                        help="Forward-kinematics mode only: PWM->length model (default linear; "
                             "'direct' = fitted flowbot/pwm2length.json)")
    parser.add_argument("--output",  '-o',    type=str, default=None)
    parser.add_argument("--port",        default=None)
    parser.add_argument("--pwm_min",     type=int, default=0)
    parser.add_argument("--pwm_max",     type=int, default=26)
    parser.add_argument("--x_lim",      type=float, default=30.0)
    parser.add_argument("--z_lo",       type=float, default=-5.0)
    parser.add_argument("--z_hi",       type=float, default=25.0)
    parser.add_argument("--no_optitrack", action="store_true")
    parser.add_argument("--opti_ip",    default="150.65.146.84")
    parser.add_argument("--local_ip",   default="150.65.146.84")
    parser.add_argument("--opti_id",    type=int, default=1)
    parser.add_argument("--opti_alpha", type=float, default=-1.7130938553348356)
    parser.add_argument("--record",     action="store_true")
    parser.add_argument("--csv_run",    default=None)
    parser.add_argument("--csv_delay",  type=float, default=1.5,
                        help="Settling time (s) at each CSV waypoint before recording (default 2.0)")
    parser.add_argument("--record_window", type=float, default=0.2,
                        help="Duration (s) to capture data after settling at each waypoint (default 0.5)")
    parser.add_argument("--ramp_step",  type=int, default=1,
                        help="Max PWM increment per ramp step in CSV replay (default 1)")
    parser.add_argument("--csv_mode",   choices=["hold", "trajectory"], default="hold",
                        help="hold: go to each waypoint's final PWM (ramp, settle, short record "
                             "window). trajectory: execute_task(_pid) logs only -- resend every "
                             "logged PWM at its logged time (the step()/PID sequence), logging "
                             "every frame.")
    parser.add_argument("--replay_speed", type=float, default=1.0,
                        help="--csv_mode trajectory: time scale (1 = original timing, 0.5 = half speed)")
    parser.add_argument("--device",     default="cpu")
    # Frame alignment.
    # opti_to_manip output (M-frame) = IK/task frame — no sign flip needed for GT.

    parser.add_argument("--pred_signs", type=float, nargs=3, default=[1, 1, 1],
                        metavar=("SX", "SY", "SZ"),
                        help="Sign per axis applied to model output to reach IK frame. "
                             "Use -1 -1 1 for old model; 1 1 1 after retraining on new data.")
    parser.add_argument("--gt_signs", type=float, nargs=3, default=[1, 1, 1],
                        metavar=("SX", "SY", "SZ"),
                        help="Sign per axis applied to optitrack GT (default: 1 1 1 — M-frame = IK frame)")
    args = parser.parse_args()
    pred_signs = np.array(args.pred_signs, dtype=float)
    gt_signs   = np.array(args.gt_signs,   dtype=float)

    # ── Estimator: proprioception model or forward kinematics ─────────────────
    ckpt = Path(args.ckpt_dir) if args.ckpt_dir else None
    mode = "proprio" if ckpt is not None else "fk"

    if mode == "proprio":
        with open(ckpt / "train_config.yaml") as f:
            cfg = yaml.safe_load(f)

        feature_indices = cfg.get("feature_indices") or parse_feature_groups(
            cfg.get("features", "flow,K,diff"))
        input_size = len(feature_indices)
        print(f"[demo] Features ({input_size}): {[FEATURE_NAMES[i] for i in feature_indices]}")

        arch   = cfg.get("arch",       "resmlp")
        hidden = cfg.get("hidden",     128)
        blocks = cfg.get("num_blocks", 3)

        if arch == "plainmlp":
            model = PlainMLP(input_size=input_size, hidden_size=hidden,
                             num_layers=blocks, dropout=0.0, output_size=3)
        else:
            model = PropMLP(input_size=input_size, hidden_size=hidden,
                            num_blocks=blocks, dropout=0.0, output_size=3)

        model.load_state_dict(torch.load(ckpt / "best_model.pt", map_location=args.device))
        model.eval()
        x_scaler = StandardScaler.load(ckpt / "scaler_x.pkl")
        y_scaler = StandardScaler.load(ckpt / "scaler_y.pkl")
        print(f"[demo] Mode: PROPRIOCEPTION  checkpoint: {args.ckpt_dir}")

        @torch.no_grad()
        def _estimate(pwm: np.ndarray, flow: np.ndarray) -> np.ndarray:
            X   = _compute_features(pwm.astype(np.float32),
                                     flow.astype(np.float32))[feature_indices]
            X_s = x_scaler.transform(X[None])
            y_s = model(torch.tensor(X_s, dtype=torch.float32)).numpy()
            return y_scaler.inverse_transform(y_s)[0] * pred_signs   # opti_to_manip frame (same as training)

        est_name, est_short, run_prefix = "Predicted (model)", "pred", "proprioception_test"
    else:
        from learning.hardware.flowbot import build_kinematic_model
        kin = build_kinematic_model(args.pressure_model)

        def _fk_pc(pwm: np.ndarray) -> np.ndarray:
            fk = kin.forward_kinematics_from_pressures(kin.pwm_to_pressure(np.asarray(pwm, dtype=float)))
            return np.asarray(fk["pc"], dtype=float).reshape(3,)

        # GT is relative to the rest pose, so report pc relative to the model's rest pose too.
        pc_rest = _fk_pc(np.zeros(3))
        print(f"[demo] Mode: FORWARD KINEMATICS  pressure_model={args.pressure_model}  "
              f"rest pc={np.round(pc_rest, 2)} mm (subtracted)")

        def _estimate(pwm: np.ndarray, flow: np.ndarray) -> np.ndarray:
            return (_fk_pc(pwm) - pc_rest) * pred_signs   # flow unused: pc depends on PWM only

        est_name, est_short, run_prefix = "Forward kinematics", "fk", "fk_test"

    # ── Shared state ──────────────────────────────────────────────────────────
    _pwm     = np.zeros(3, dtype=np.float32)
    _flow:    list[Optional[np.ndarray]] = [None]   # None until first sample
    _cmd_pc:  list[Optional[np.ndarray]] = [None]   # reference position from CSV row

    _pred_buf = deque(maxlen=N_WINDOW)
    _gt_buf   = deque(maxlen=N_WINDOW)
    _quit     = threading.Event()

    # ── Serial setup (always needed — CSV replay controls real hardware) ────────
    import serial as _serial_mod
    port        = args.port or _default_port()
    _ser        = _serial_mod.Serial(port, BAUD_RATE, timeout=1.0)
    time.sleep(0.5)
    _ser.reset_input_buffer()
    _ser_reader = SerialReader(_ser)
    print(f"[demo] Serial: {port}")

    # ── CSV replay waypoints ──────────────────────────────────────────────────
    csv_rows = None
    if args.csv_run is not None:
        if args.csv_mode == "trajectory":
            if args.replay_speed <= 0:
                raise SystemExit("--replay_speed must be > 0")
            csv_rows = load_csv_trajectory(args.csv_run)
            print(f"[demo] CSV replay (trajectory): {len(csv_rows)} rows  "
                  f"speed x{args.replay_speed}")
        else:
            csv_rows = load_csv_waypoints(args.csv_run)
            print(f"[demo] CSV replay: {len(csv_rows)} waypoints  "
                  f"hold={args.csv_delay}s  ramp_step={args.ramp_step}")

    # ── OptiTrack ─────────────────────────────────────────────────────────────
    opti        = None
    opti_origin = np.zeros(3)
    if not args.no_optitrack:
        from flowbot.online_optitrack import MotiveNatNetReader, FLOWBOT_MARKER_POSITIONS_M
        opti = MotiveNatNetReader(
            server_ip=args.opti_ip, local_ip=args.local_ip,
            use_multicast=False, rigid_body_id=args.opti_id,
            alpha=np.deg2rad(args.opti_alpha),
            # local_marker_positions_m=FLOWBOT_MARKER_POSITIONS_M
        )
        opti.start()
        time.sleep(1.0)
        s = opti.get_latest()
        if s is not None:
            opti_origin = np.array(s.pos_xyz)
            print(f"[demo] OptiTrack origin: {opti_origin}")
        else:
            print("[demo] OptiTrack: no sample yet")

    # ── PWM command ───────────────────────────────────────────────────────────
    def _send_pwm(pwm: np.ndarray):
        nonlocal _pwm
        _pwm = pwm.astype(np.float32)
        if _ser is not None:
            try:
                _ser.write(f"{int(pwm[0])} {int(pwm[1])} {int(pwm[2])}\n".encode())
            except Exception as e:
                print(f"  [serial] {e}")

    # ── Terminal input ────────────────────────────────────────────────────────
    def _terminal_loop():
        rng = np.random.default_rng()
        print("\n[demo] Commands: 'r' random | '5 10 20' set PWM | 'q' quit\n")
        _ser.write(b"sf\n")  
        while not _quit.is_set():
            try:
                cmd = input("> ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                _quit.set(); break
            if cmd in ("q", "quit"):
                _quit.set(); break
            elif cmd == "r":
                pwm = rng.integers(args.pwm_min, args.pwm_max + 1, size=3)
                _send_pwm(pwm); print(f"  → PWM {pwm}")
            else:
                parts = cmd.split()
                if len(parts) == 3:
                    try:
                        pwm = np.clip([int(p) for p in parts], args.pwm_min, args.pwm_max)
                        _send_pwm(np.array(pwm)); print(f"  → PWM {pwm}")
                    except ValueError:
                        print("  Use '5 10 20' or 'r'")
                elif cmd:
                    print("  Unknown command.")

    threading.Thread(target=_terminal_loop, daemon=True).start()

    # ── CSV replay thread ─────────────────────────────────────────────────────
    # Sequence per waypoint:
    #   1. Ramp PWM to target (±ramp_step per step at _RAMP_DT interval)
    #   2. Settle for csv_delay seconds (robot reaches position, flow stabilises)
    #   3. Open record window for record_window seconds (data logged here)
    #   4. Close record window, move to next waypoint
    # In live mode (no CSV), _log_active stays True so every frame is logged.
    _RAMP_DT    = 0.08   # ramp interval (s) — matches animation interval
    _log_active: list[bool] = [csv_rows is None]   # True always in live mode

    def _trajectory_replay():
        """Resend the logged PWM sequence at the logged times; log every frame."""
        t_start = time.perf_counter()
        _log_active[0] = True
        n = len(csv_rows)
        last_sent = None
        for index, row in enumerate(csv_rows):
            if _quit.is_set():
                break
            wait = t_start + row["t"] / args.replay_speed - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            _cmd_pc[0] = row["ref"]
            pwm = row["pwm"].astype(int)
            if last_sent is None or np.any(pwm != last_sent):    # only on change
                _send_pwm(pwm)
                last_sent = pwm
            if index % 50 == 0 or index == n - 1:
                print(f"  row {index + 1}/{n}  t={row['t']:.1f}s  PWM={pwm[0]},{pwm[1]},{pwm[2]}")
        _log_active[0] = False

    if csv_rows is not None:
        def _csv_loop():
            _ser.write(b"sf\n")
            _ser.write(f"10 10 10\n".encode())
            input("Press Enter to start CSV replay (or Ctrl+C to cancel)...")
            if args.csv_mode == "trajectory":
                _trajectory_replay()
                input("CSV replay finished. Press Enter to exit...")
                time.sleep(2.0)
                _ser.write(b"r\n")
                _quit.set()
                return
            for index, row in enumerate(csv_rows):
                if _quit.is_set():
                    break
                target = row["pwm"]
                print(f"Point {index + 1}/{len(csv_rows)}: PWM={target[0]:.0f},{target[1]:.0f},{target[2]:.0f}")
                # Reference position from the CSV (logged as cmd_pc), relative to rest
                _cmd_pc[0] = row["ref"]

                # 1. Ramp to target
                while not _quit.is_set():
                    diff = target - _pwm
                    if np.max(np.abs(diff)) <= 0.5:
                        break
                    step = np.sign(diff) * np.minimum(np.abs(diff), args.ramp_step)
                    _send_pwm((_pwm + step).astype(int))
                    time.sleep(_RAMP_DT)
                if not _quit.is_set():
                    _send_pwm(target.astype(int))   # snap to exact target

                # 2. Settle
                time.sleep(args.csv_delay)

                # 3. Record window
                _log_active[0] = True
                time.sleep(args.record_window)
                _log_active[0] = False
            input("CSV replay finished. Press Enter to exit...")
            time.sleep(2.0)
            _ser.write(b"r\n")
            _quit.set()

        threading.Thread(target=_csv_loop, daemon=True).start()

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 8))
    fig.canvas.manager.set_window_title(
        "Proprioception — Live Demo" if mode == "proprio" else "Forward Kinematics — Live Demo")
    status_text = fig.text(
        0.5, 0.97,
        "Waiting for data…",
        ha="center", va="top",
        fontsize=10, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#222222", alpha=0.75),
        color="white",
    )
    gs   = gridspec.GridSpec(4, 5, figure=fig, hspace=0.55, wspace=0.55,
                             top=0.91)
    ax3d = fig.add_subplot(gs[:, :2], projection="3d")
    ax_xe = fig.add_subplot(gs[0, 2:])
    ax_ye = fig.add_subplot(gs[1, 2:])
    ax_ze = fig.add_subplot(gs[2, 2:])
    ax_eu = fig.add_subplot(gs[3, 2:])

    lim = args.x_lim
    ax3d.set_xlim(-lim, lim);            ax3d.set_xlabel("X (mm)")
    ax3d.set_ylim(-lim, lim);            ax3d.set_ylabel("Y (mm)")
    ax3d.set_zlim(args.z_lo, args.z_hi); ax3d.set_zlabel("Z (mm)")
    ax3d.set_title(f"Tip Position  blue={est_name}  green=Optitrack", fontsize=9)
    pred_trace, = ax3d.plot([], [], [], color="tab:blue",  lw=1.0, alpha=0.5)
    gt_trace,   = ax3d.plot([], [], [], color="tab:green", lw=1.0, alpha=0.5)
    pred_dot,   = ax3d.plot([], [], [], "o", color="tab:blue",  ms=7,  label=est_name)
    gt_dot,     = ax3d.plot([], [], [], "o", color="tab:green", ms=7,  label="Ground truth")
    ax3d.legend(loc="upper left", fontsize=9)

    err_colors  = ["tab:red", "tab:orange", "tab:purple"]
    err_labels  = ["X error (mm)", "Y error (mm)", "Z error (mm)"]
    err_axes    = [ax_xe, ax_ye, ax_ze]
    err_titles  = ["X error", "Y error", "Z error"]
    err_lines   = []
    for ax, color, ylabel in zip(err_axes, err_colors, err_labels):
        line, = ax.plot([], [], color=color, lw=1.5)
        ax.axhline(0, color="k", lw=1.2, ls="--")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(labelsize=9)
        err_lines.append(line)

    for ax, tb in zip(err_axes, err_titles):
        ax.set_title(f"{tb}  MAE=— mm", fontsize=9)
    # Euclidean (3D distance) error |estimate - GT|, same rolling window
    eu_title = f"Euclidean error |{est_short} - GT|"
    eu_line, = ax_eu.plot([], [], color="tab:brown", lw=1.5)
    ax_eu.axhline(0, color="k", lw=1.2, ls="--")
    ax_eu.set_title(f"{eu_title}  current=— mm", fontsize=9)
    ax_eu.set_ylabel("Error (mm)", fontsize=9)
    ax_eu.set_xlabel("Sample", fontsize=9)
    ax_eu.tick_params(labelsize=9)

    fig.canvas.mpl_connect("close_event", lambda _: _quit.set())
    fig.canvas.mpl_connect("key_press_event",
                            lambda e: _quit.set() if e.key in ("q", "Q", "escape") else None)

    # ── Video recorder + data log ─────────────────────────────────────────────
    _data_log: list[dict] = []
    _t0_demo  = time.perf_counter()

    recorder  = None
    data_path = None
    eps_path  = None
    if args.record:
        from flowbot.video_recorder import VideoRecorder
        ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(args.output) if args.output else \
            (ckpt if ckpt is not None else Path(__file__).parent / "fk_runs")
        out_dir.mkdir(parents=True, exist_ok=True)
        vid_path  = str(out_dir / f"{run_prefix}_{ts}.mp4")
        data_path = str(out_dir / f"{run_prefix}_{ts}.csv")
        eps_path  = str(out_dir / f"{run_prefix}_{ts}.eps")
        recorder  = VideoRecorder(vid_path, fps=15.0, fig=fig)
        print(f"[demo] Recording: {vid_path}")
        print(f"[demo] Data CSV : {data_path}")
        print(f"[demo] Plot EPS : {eps_path}")

    # ── Animation update ──────────────────────────────────────────────────────
    def _update(_):
        nonlocal _pwm

        if _quit.is_set():
            plt.close(fig)
            return

        if _ser_reader is not None:
            row = _ser_reader.latest()
            if row is not None:
                _flow[0] = np.array([row["proc_flow1"], row["proc_flow2"], row["proc_flow3"]],
                                     dtype=np.float32)

        # The model needs a flow reading; forward kinematics only needs the PWM,
        # so it runs (with flow shown as NaN) even before the first sensor line.
        if _flow[0] is None and mode == "proprio":
            return
        flow = _flow[0] if _flow[0] is not None else np.full(3, np.nan, dtype=np.float32)
        # Estimate (model prediction or FK pc), in the IK frame via pred_signs
        pred = _estimate(_pwm, flow)

        # GT from live OptiTrack (works in both live and CSV replay mode)
        gt = None
        if opti is not None:
            s = opti.get_latest()
            if s is not None:
                gt = _apply_gt_signs(opti.opti_to_manip(np.array(s.pos_xyz), opti_origin), gt_signs)

        _pred_buf.append(pred.copy())
        _gt_buf.append(gt)

        if args.record and _log_active[0]:
            p, f   = _pwm, flow
            cmd    = _cmd_pc[0]
            _data_log.append(dict(
                t_s       = round(time.perf_counter() - _t0_demo, 4),
                source    = "model" if mode == "proprio" else f"fk_{args.pressure_model}",  # what pred_* is
                # ── task-log columns (compatible with analyze_task.py) ──────
                cmd_pc_x  = round(float(cmd[0]), 3)  if cmd is not None else float("nan"),
                cmd_pc_y  = round(float(cmd[1]), 3)  if cmd is not None else float("nan"),
                cmd_pc_z  = round(float(cmd[2]), 3)  if cmd is not None else float("nan"),
                opti_mm_x = round(float(gt[0]),  3)  if gt  is not None else float("nan"),
                opti_mm_y = round(float(gt[1]),  3)  if gt  is not None else float("nan"),
                opti_mm_z = round(float(gt[2]),  3)  if gt  is not None else float("nan"),
                # ── estimate: model prediction or FK pc (see 'source') ─────
                pred_x    = round(float(pred[0]), 3),
                pred_y    = round(float(pred[1]), 3),
                pred_z    = round(float(pred[2]), 3),
                # ── sensor inputs ─────────────────────────────────────────
                pwm1      = int(p[0]), pwm2=int(p[1]), pwm3=int(p[2]),
                flow1     = round(float(f[0]), 4), flow2=round(float(f[1]), 4), flow3=round(float(f[2]), 4),
                K1        = round(float(f[0] / (p[0] + 1e-3)), 4),
                K2        = round(float(f[1] / (p[1] + 1e-3)), 4),
                K3        = round(float(f[2] / (p[2] + 1e-3)), 4),
                diff12    = round(float(f[0] - f[1]), 4),
                diff23    = round(float(f[1] - f[2]), 4),
                diff13    = round(float(f[0] - f[2]), 4),
            ))

        # Status bar
        p, f = _pwm, flow
        gt_str = (f"GT=({gt[0]:.1f}, {gt[1]:.1f}, {gt[2]:.1f}) mm"
                  if gt is not None else "GT=—")
        status_text.set_text(
            f"PWM [{int(p[0]):3d} {int(p[1]):3d} {int(p[2]):3d}]"
            f"  Flow [{f[0]:.2f} {f[1]:.2f} {f[2]:.2f}] L/min"
            f"  {est_short}=({pred[0]:.1f}, {pred[1]:.1f}, {pred[2]:.1f}) mm"
            f"  {gt_str}"
        )

        # 3-D traces + dots
        pred_arr = np.array(list(_pred_buf))
        pred_trace.set_data(pred_arr[:, 0], pred_arr[:, 1])
        pred_trace.set_3d_properties(pred_arr[:, 2])
        pred_dot.set_data([pred[0]], [pred[1]])
        pred_dot.set_3d_properties([pred[2]])

        gt_with_pos = [g for g in _gt_buf if g is not None]
        if gt_with_pos:
            gt_arr = np.array(gt_with_pos)
            gt_trace.set_data(gt_arr[:, 0], gt_arr[:, 1])
            gt_trace.set_3d_properties(gt_arr[:, 2])
        if gt is not None:
            gt_dot.set_data([gt[0]], [gt[1]])
            gt_dot.set_3d_properties([gt[2]])

        # Error panels
        n         = len(_pred_buf)
        pred_list = list(_pred_buf)
        gt_list   = list(_gt_buf)
        err_idx   = [i for i, g in enumerate(gt_list) if g is not None]
        if err_idx:
            err_xs  = np.array(err_idx)
            err_mat = np.array([pred_list[i] - gt_list[i] for i in err_idx])
            for dim, (line, ax, tb) in enumerate(zip(err_lines, err_axes, err_titles)):
                line.set_data(err_xs, err_mat[:, dim])
                mae = float(np.mean(np.abs(err_mat[:, dim])))
                ax.set_title(f"{tb}  MAE={mae:.2f} mm", fontsize=8)
                ax.set_xlim(0, max(n, 1))
                ax.relim(); ax.autoscale_view(scalex=False)
            eu = np.linalg.norm(err_mat, axis=1)
            eu_line.set_data(err_xs, eu)
            ax_eu.set_title(f"{eu_title}  current={eu[-1]:.2f} mm", fontsize=8)
            ax_eu.set_xlim(0, max(n, 1))
            ax_eu.relim(); ax_eu.autoscale_view(scalex=False)
        else:
            for line, ax, tb in zip(err_lines, err_axes, err_titles):
                line.set_data([], [])
                ax.set_title(f"{tb}  MAE=— mm", fontsize=8)
            eu_line.set_data([], [])
            ax_eu.set_title(f"{eu_title}  current=— mm", fontsize=8)

        if recorder is not None:
            recorder.capture()

    fig._ani = animation.FuncAnimation(fig, _update,
                                       interval=80, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        _quit.set()

        if recorder is not None:
            recorder.close()
        if args.record and _data_log:
            import pandas as pd
            pd.DataFrame(_data_log).to_csv(data_path, index=False)
            print(f"[demo] Data saved : {data_path}")
            try:
                fig.savefig(eps_path, format="eps", bbox_inches="tight")
                print(f"[demo] Plot saved : {eps_path}")
            except Exception as e:
                print(f"[demo] EPS save failed: {e}")
        if _ser_reader is not None:
            _ser_reader.stop()
        if _ser is not None:
            try:
                _ser.write(b"0 0 0\n")
                time.sleep(2.0)
                _ser.write(b"r\n") 
                _ser.close()
            except Exception:
                pass
        if opti is not None:
            if _ser is not None:
                try:
                    _ser.write(b"0 0 0\n")
                    time.sleep(2.0)
                    _ser.write(b"r\n")
                except Exception:
                    pass
            opti.stop()
        print("[demo] Done.")


if __name__ == "__main__":
    main()
