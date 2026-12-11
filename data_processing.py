"""
data_processing.py — Fit kinematic calibration models from an elongation CSV.

CSV format (produced by data_logging.py elong command):
    t_s, pwm_cmd, proc_flow1, proc_flow2, proc_flow3, proc_press,
    opti_x_mm, opti_y_mm, opti_z_mm

Models fitted:
    direct    : delta_l [mm] = f(pwm)   monotonic curve, no pressure needed
                (flowbot/kinematic_modeling_direct.py, --pressure_model direct)
    pwm2flow  : flow [L/min] = a*pwm + b
    flow2press: pressure [MPa] = a*flow + b
    pwm2press : pressure [MPa] = a*pwm + b  (direct fit, forward model)
    stiffness : k [N/mm] = k0 + a*(1 - exp(-b*delta_l))
    delta_l = opti_z_mm minus its value in the first PWM-0 (rest) segment.

    The pressure / stiffness fits need proc_press to be the BELLOW pressure
    (MPa, > 0). If proc_press is the vacuum sensor (kPa, <= 0) they are skipped.

Usage:
    python data_processing.py                          # uses FILE_PATH below
    python data_processing.py path/to/file.csv        # override from CLI
    python data_processing.py path/to/file.csv --save_direct
                                    # also write flowbot/pwm2length.json
    python data_processing.py a.csv b.csv --save_direct   # pool several sweeps
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# ── Config ────────────────────────────────────────────────────────────────────
FILE_PATH  = "data/elongation_calib/log_elongation_calib_20260706_221343_elongation.csv"
DIRECT_OUT = Path(__file__).parent / "flowbot" / "pwm2length.json"
PWM_MAX    = 26     # top PWM the direct model may command (inverse is clipped here)

D_in       = 5.0    # mm — inner diameter of actuator cross-section
D_out      = 16.5   # mm — outer diameter
Aeff       = np.pi * (D_in + D_out) ** 2 / 16   # effective area (mm²)

SKIP_FRAC  = 0.4    # fraction of each constant-PWM segment to skip (transients)
MIN_EXT_MM = 0.5    # ignore stiffness points where extension is near zero

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("csv", nargs="*", default=[FILE_PATH], help="elongation CSV(s) from data_logging")
parser.add_argument("--save_direct", action="store_true",
                    help=f"save the direct PWM->extension curve to --direct_out (default {DIRECT_OUT})")
parser.add_argument("--direct_out", type=str, default=str(DIRECT_OUT))
parser.add_argument("--pwm_max", type=int, default=PWM_MAX)
args = parser.parse_args()

# ── Step 1: Steady-state segment averaging ────────────────────────────────────
def steady_state_means(df: pd.DataFrame, skip_frac: float = 0.4) -> pd.DataFrame:
    """
    Group consecutive rows with the same pwm_cmd into segments.
    Skip the first skip_frac rows of each segment (transient settling),
    then average the remainder. ext_mm is relative to the first PWM-0 segment.
    """
    seg_id = (df["pwm_cmd"].diff() != 0).cumsum()
    rows = []
    for _, seg in df.groupby(seg_id):
        pwm = seg["pwm_cmd"].iloc[0]
        skip = int(len(seg) * skip_frac)
        steady = seg.iloc[skip:]
        if len(steady) == 0:
            continue
        rows.append({
            "pwm_cmd":    pwm,
            "flow1":      steady["proc_flow1"].mean(),
            "flow2":      steady["proc_flow2"].mean(),
            "flow3":      steady["proc_flow3"].mean(),
            "flow_avg":   steady[["proc_flow1", "proc_flow2", "proc_flow3"]].values.mean(),
            "press":      steady["proc_press"].mean(),
            "z_mm":       steady["opti_z_mm"].mean(),
        })
    ss = pd.DataFrame(rows)
    rest = ss[ss["pwm_cmd"] == 0]
    if len(rest) == 0:
        print("  WARNING: no PWM-0 segment; extension taken as raw opti_z_mm")
        z_rest = 0.0
    else:
        z_rest = rest["z_mm"].iloc[0]
    ss["ext_mm"] = ss["z_mm"] - z_rest
    return ss

# ── Step 2: Load data ─────────────────────────────────────────────────────────
def load_elongation_csv(path: str) -> pd.DataFrame:
    """
    Accepts the 'elong' output (<name>_elongation.csv, column pwm_cmd) or a
    csv-replay output (cmd_pwm1..3, press_kPa) where the three PWMs are equal.
    """
    df = pd.read_csv(path)
    if "pwm_cmd" in df.columns:
        return df
    for c1, c2, c3 in (("cmd_pwm1", "cmd_pwm2", "cmd_pwm3"), ("pwm1_cmd", "pwm2_cmd", "pwm3_cmd")):
        if not {c1, c2, c3} <= set(df.columns):
            continue
        same = (df[c1] == df[c2]) & (df[c2] == df[c3])
        if (~same).any():
            print(f"  {path}: dropping {int((~same).sum())} rows where the 3 PWMs differ "
                  f"(the direct fit needs all bellows driven equally)")
        df = df[same].rename(columns={c1: "pwm_cmd", "press_kPa": "proc_press"}).reset_index(drop=True)
        if len(df) == 0:
            raise SystemExit(f"{path}: no rows with equal PWMs on all 3 bellows -- not an elongation sweep")
        for col in ("proc_flow1", "proc_flow2", "proc_flow3", "proc_press"):
            if col not in df.columns:
                df[col] = np.nan            # flow/pressure fits just see NaN
        return df
    raise SystemExit(
        f"{path}: no 'pwm_cmd' column -- this is not an elongation CSV.\n"
        f"  Columns: {list(df.columns)}\n"
        f"  data_logging's 'elong' command writes two files; use the one ending in "
        f"'_elongation.csv' (the other is the raw serial log).")

ss_list = []
for path in args.csv:
    df = load_elongation_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    print(f"  PWM levels: {sorted(df['pwm_cmd'].unique())}")
    if df["opti_z_mm"].isna().all():
        raise SystemExit(f"  {path}: opti_z_mm is empty (OptiTrack not recorded)")
    ss_list.append(steady_state_means(df, SKIP_FRAC))
ss = pd.concat(ss_list, ignore_index=True)
FILE_PATH = args.csv[0]

# Drop rest state (pwm=0) before fitting models
ss_fit = ss[ss["pwm_cmd"] > 0].copy()
print(f"\nSteady-state segments (pwm>0): {len(ss_fit)}")
print(ss_fit[["pwm_cmd", "flow_avg", "press", "ext_mm"]].to_string(index=False))

# ── Step 3: Fit models ────────────────────────────────────────────────────────

# --- 3a. direct: delta_l = f(pwm), one value per PWM level, made monotonic ---
# Repeated levels (up/down sweeps, several files) are averaged, so hysteresis
# is averaged out. The curve between knots is PCHIP (see kinematic_modeling_direct).
per_level = ss_fit.groupby("pwm_cmd")["ext_mm"].agg(["mean", "std", "count"]).reset_index()
d_pwm = per_level["pwm_cmd"].values.astype(float)
d_ext_raw = per_level["mean"].values
d_ext = np.maximum.accumulate(np.maximum(d_ext_raw, 0.0))
print("\n[direct]  PWM -> extension (mm), per level:")
for pw, e_raw, e, sd, n in zip(d_pwm, d_ext_raw, d_ext, per_level["std"].fillna(0).values,
                               per_level["count"].values):
    flag = "" if np.isclose(e, e_raw) else "   (raised to keep monotonic)"
    print(f"  pwm {pw:5.1f}: {e:7.3f}  (std {sd:.3f}, n={n}){flag}")
if d_pwm.max() < args.pwm_max:
    print(f"  NOTE: sweep stops at PWM {d_pwm.max():.0f}; above it the curve is "
          f"extrapolated linearly up to pwm_max={args.pwm_max}")

from flowbot.kinematic_modeling_direct import Flow_driven_bellow_direct
direct = Flow_driven_bellow_direct(D_in=D_in, D_out=D_out, l0=82, d=28.17, lb=0.0, lu=13.5,
                                   pwm_knots=d_pwm, ext_knots=d_ext, pwm_max=args.pwm_max)
seg_pred = direct.pwm_to_extension(ss_fit["pwm_cmd"].values)
seg_rmse = float(np.sqrt(np.mean((seg_pred - ss_fit["ext_mm"].values) ** 2)))
print(f"  segment RMSE vs curve: {seg_rmse:.3f} mm (repeatability / hysteresis)")

if args.save_direct:
    out = Path(args.direct_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({
            "pwm": [float(v) for v in d_pwm],
            "ext_mm": [float(v) for v in d_ext],
            "pwm_max": int(args.pwm_max),
            "source": ", ".join(Path(p).name for p in args.csv),
            "fitted": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "segment_rmse_mm": seg_rmse,
        }, f, indent=2)
    print(f"  saved -> {out}")

# --- 3b..3e. pressure-based models (only if proc_press is bellow pressure) ---
pwm_v  = ss_fit["pwm_cmd"].values.astype(float)
flow_v = ss_fit["flow_avg"].values
press_v = ss_fit["press"].values
ext_v = ss_fit["ext_mm"].values

flow_ok = bool(np.isfinite(flow_v).all())
pressure_ok = flow_ok and bool(np.isfinite(press_v).all() and press_v.mean() > 0)
if not pressure_ok:
    print("\n[pressure]  proc_press <= 0 -> vacuum sensor (kPa), not bellow pressure;"
          " skipping flow2press / pwm2press / stiffness fits")

# --- 3b. pwm2flow: flow [L/min] = a*pwm + b ---
if flow_ok:
    p2f = np.polyfit(pwm_v, flow_v, 1)
    print(f"\n[pwm2flow]  flow = {p2f[0]:.5f}*pwm + {p2f[1]:.5f}  (L/min)")

stiffness_ok = False
if pressure_ok:
    # --- 3c. flow2press: pressure [MPa] = a*flow + b ---
    f2p = np.polyfit(flow_v, press_v, 1)
    print(f"[flow2press] press = {f2p[0]:.6f}*flow + {f2p[1]:.6f}  (MPa)")

    # --- 3d. pwm2press: press = a*pwm + b  (direct forward fit) ---
    p2p = np.polyfit(pwm_v, press_v, 1)
    print(f"[pwm2press]  press = {p2p[0]:.6f}*pwm + {p2p[1]:.6f}  (MPa)")

    # --- 3e. stiffness: k [N/mm] = k0 + a*(1 - exp(-b*delta_l)) ---
    valid = ext_v > MIN_EXT_MM
    ext_s   = ext_v[valid]
    press_s = press_v[valid]

    k_data = press_s * Aeff / ext_s   # N/mm

    def sat_exp(x, k0, a, b):
        return k0 + a * (1.0 - np.exp(-b * x))

    try:
        p0 = [k_data.min(), k_data.max() - k_data.min(), 0.1]
        popt, _ = curve_fit(sat_exp, ext_s, k_data, p0=p0, maxfev=10000)
        k0, a_k, b_k = popt
        print(f"[stiffness]  k = {k0:.5f} + {a_k:.5f}*(1 - exp(-{b_k:.5f}*delta_l))  (N/mm)")
        stiffness_ok = True
    except (RuntimeError, ValueError, TypeError):
        print("[stiffness]  curve_fit failed — check extension data")

# ── Step 4: Print Python-ready lambdas ────────────────────────────────────────
print("\n" + "=" * 60)
print("# Copy-paste into your kinematic model:")
if flow_ok:
    print(f"pwm2flow_model   = lambda pwm:     {p2f[0]:.5f}*pwm + {p2f[1]:.5f}")
if pressure_ok:
    print(f"flow2press_model = lambda flow:    {f2p[0]:.6f}*flow + {f2p[1]:.6f}")
    print(f"pwm2press_model  = lambda pwm:     {p2p[0]:.6f}*pwm + {p2p[1]:.6f}")
if stiffness_ok:
    print(f"stiffness_model  = lambda delta_l: {k0:.5f} + {a_k:.5f}*(1 - np.exp(-{b_k:.5f}*delta_l))")
print("=" * 60)

# ── Step 5: Plots ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle(Path(FILE_PATH).stem + (f"  (+{len(args.csv) - 1} more)" if len(args.csv) > 1 else ""))
axes = axes.flatten()

def _no_data(ax, title, msg="No valid data"):
    ax.set_title(title)
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes)

# direct: pwm -> extension
ax = axes[0]
ax.scatter(ss_fit["pwm_cmd"], ss_fit["ext_mm"], s=12, alpha=0.5, label="segments")
ax.plot(d_pwm, d_ext, "ko", label="knots")
pwm_dense = np.linspace(0, args.pwm_max, 300)
ax.plot(pwm_dense, direct.pwm_to_extension(pwm_dense), "r-", label="f(pwm)")
ax.axvline(d_pwm.max(), color="gray", ls=":", lw=1)
ax.set_xlabel("PWM command"); ax.set_ylabel("Extension delta_l (mm)")
ax.set_title(f"direct pwm -> length (RMSE {seg_rmse:.2f} mm)"); ax.legend()

# direct: extension -> pwm (inverse)
ax = axes[1]
ext_dense = np.linspace(0, direct.pwm_to_extension(args.pwm_max), 300)
ax.plot(ext_dense, direct.extension_to_pwm(ext_dense), "r-", label="f^-1(delta_l)")
ax.scatter(ss_fit["ext_mm"], ss_fit["pwm_cmd"], s=12, alpha=0.5, label="segments")
ax.set_xlabel("Extension delta_l (mm)"); ax.set_ylabel("PWM")
ax.set_title("direct length -> pwm (inverse)"); ax.legend()

# pwm → flow
ax = axes[2]
pwm_line = np.linspace(pwm_v.min(), pwm_v.max(), 100)
if flow_ok:
    ax.scatter(pwm_v, flow_v, label="data")
    ax.plot(pwm_line, np.polyval(p2f, pwm_line), "r-", label="fit")
    ax.set_xlabel("PWM command"); ax.set_ylabel("Flow avg (L/min)")
    ax.set_title("pwm2flow"); ax.legend()
else:
    _no_data(ax, "pwm2flow", "no flow columns")

if pressure_ok:
    # flow → pressure
    ax = axes[3]
    ax.scatter(flow_v, press_v, label="data")
    flow_line = np.linspace(flow_v.min(), flow_v.max(), 100)
    ax.plot(flow_line, np.polyval(f2p, flow_line), "r-", label="fit")
    ax.set_xlabel("Flow avg (L/min)"); ax.set_ylabel("Pressure (MPa)")
    ax.set_title("flow2press"); ax.legend()

    # pwm → pressure (direct forward)
    ax = axes[4]
    ax.scatter(pwm_v, press_v, label="data")
    ax.plot(pwm_line, np.polyval(p2p, pwm_line), "r-", label="fit")
    ax.set_xlabel("PWM command"); ax.set_ylabel("Pressure (MPa)")
    ax.set_title("pwm2press"); ax.legend()
else:
    _no_data(axes[3], "flow2press", "skipped: no bellow pressure")
    _no_data(axes[4], "pwm2press", "skipped: no bellow pressure")

# extension → stiffness
ax = axes[5]
if stiffness_ok and len(ext_s) > 0:
    ax.scatter(ext_s, k_data, label="data")
    ext_line = np.linspace(ext_s.min(), ext_s.max(), 100)
    ax.plot(ext_line, sat_exp(ext_line, k0, a_k, b_k), "r-", label="fit")
    ax.set_xlabel("Extension delta_l (mm)"); ax.set_ylabel("Stiffness k (N/mm)")
    ax.set_title("stiffness"); ax.legend()
else:
    _no_data(ax, "stiffness", "No valid data" if pressure_ok else "skipped: no bellow pressure")

plt.tight_layout()

out_path = Path(FILE_PATH).with_suffix(".png")
plt.savefig(out_path, dpi=150)
print(f"\nPlot saved to {out_path}")
plt.show()
