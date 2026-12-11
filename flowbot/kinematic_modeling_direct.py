"""
Flow_driven_bellow (direct PWM <-> length variant).

Replaces the actuation part of the model (PWM -> pressure -> stiffness ->
extension) with ONE monotonic curve fitted from an elongation sweep:

    delta_l = f(pwm)        bellow extension (mm) for a PWM command
    pwm     = f^-1(delta_l) its exact numerical inverse

so no bellow pressure measurement is needed, and forward and inverse stay
consistent (pwm -> length -> pwm returns the same pwm). The constant-curvature
kinematics (lengths <-> curvature/bending direction <-> tip position) are
unchanged, inherited from Flow_driven_bellow_linear.

All three bellows share the curve (the elongation sweep drives them equally),
and they are treated as independent -- same as the linear model with
a_delta = b_delta = 0.

To keep every caller working unchanged, the "pressure" of the inherited
interface is simply the PWM itself here:
    pwm_to_pressure(pwm)              -> pwm (float, identity)
    pressures_to_lengths(pb)          -> l0 + f(pb)
    inverse_pressures_from_lengths(l) -> f^-1(l - l0)  (continuous PWM)
    pressure_to_pwm(p)                -> rounded and clipped to [0, pwm_max]

Curve file (JSON), written by data_processing.py --save_direct:
    {"pwm": [...], "ext_mm": [...], "pwm_max": 26, "source": "<csv>", "fitted": "<date>"}
Between the knots the curve is a monotonic PCHIP spline through (0, 0) and the
measured levels; above the highest measured PWM it continues linearly with the
last segment's slope (extend the sweep if that range matters).
"""

import json
from typing import Optional, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator

from flowbot.kinematic_modeling_linear import Flow_driven_bellow_linear


class Flow_driven_bellow_direct(Flow_driven_bellow_linear):

    def __init__(self, D_in: float, D_out: float, l0: float, d: float, lb: float, lu: float,
                 curve_path: Optional[str] = None,
                 pwm_knots: Optional[Sequence[float]] = None,
                 ext_knots: Optional[Sequence[float]] = None,
                 pwm_max: Optional[int] = None,
                 **_unused):
        super().__init__(D_in=D_in, D_out=D_out, l0=l0, d=d, lb=lb, lu=lu)
        if curve_path is not None:
            with open(curve_path) as f:
                curve = json.load(f)
            pwm_knots, ext_knots = curve["pwm"], curve["ext_mm"]
            pwm_max = curve.get("pwm_max", pwm_max)
            self.curve_source = curve.get("source", str(curve_path))
        else:
            self.curve_source = "knots given directly"
        if pwm_knots is None or ext_knots is None:
            raise ValueError("Flow_driven_bellow_direct needs curve_path or pwm_knots + ext_knots")
        self.pwm_max = int(pwm_max if pwm_max is not None else 26)
        self._build_curve(pwm_knots, ext_knots)

    # ------------------------------------------------------------------
    # The fitted curve and its inverse
    # ------------------------------------------------------------------
    def _build_curve(self, pwm_knots, ext_knots):
        pwm = np.asarray(pwm_knots, dtype=float)
        ext = np.asarray(ext_knots, dtype=float)
        order = np.argsort(pwm)
        pwm, ext = pwm[order], ext[order]
        if pwm[0] > 0:                          # anchor: PWM 0 = valve closed = no extension
            pwm, ext = np.r_[0.0, pwm], np.r_[0.0, ext]
        ext = np.maximum.accumulate(np.maximum(ext, 0.0))   # enforce monotonic, non-negative
        if len(pwm) < 2:
            raise ValueError("Need at least one measured PWM level above 0")
        self.pwm_knots, self.ext_knots = pwm, ext
        self._pchip = PchipInterpolator(pwm, ext, extrapolate=False)
        self._end_slope = max((ext[-1] - ext[-2]) / (pwm[-1] - pwm[-2]), 0.0)

        # Dense table for the inverse (monotonic -> np.interp is its inverse).
        self._grid_pwm = np.linspace(0.0, float(self.pwm_max), 4001)
        self._grid_ext = self.pwm_to_extension(self._grid_pwm)

    def pwm_to_extension(self, pwm) -> np.ndarray:
        """f(pwm): extension (mm) for each PWM value (any shape)."""
        pwm = np.clip(np.asarray(pwm, dtype=float), 0.0, None)
        top = self.pwm_knots[-1]
        inside = np.minimum(pwm, top)
        ext = self._pchip(inside)
        return np.where(pwm > top, self.ext_knots[-1] + self._end_slope * (pwm - top), ext)

    def extension_to_pwm(self, delta_l) -> np.ndarray:
        """f^-1(delta_l): continuous PWM for each extension (mm), clipped to [0, pwm_max]."""
        delta_l = np.asarray(delta_l, dtype=float)
        return np.interp(delta_l, self._grid_ext, self._grid_pwm,
                         left=0.0, right=float(self.pwm_max))

    # ------------------------------------------------------------------
    # Inherited interface ("pressure" == PWM here)
    # ------------------------------------------------------------------
    def pwm_to_pressure(self, pwm) -> np.ndarray:
        return np.clip(np.asarray(pwm, dtype=float).reshape(3,), 0.0, float(self.pwm_max))

    def pressure_to_pwm(self, p, pwm_max: Optional[int] = None) -> np.ndarray:
        top = self.pwm_max if pwm_max is None else min(pwm_max, self.pwm_max)
        p = np.asarray(p, dtype=float).reshape(3,)
        return np.clip(np.round(p), 0, top).astype(np.int32)

    def pressures_to_lengths(self, pb) -> np.ndarray:
        return self.l0 + self.pwm_to_extension(np.asarray(pb, dtype=float).reshape(3,))

    def inverse_pressures_from_lengths(self, l) -> np.ndarray:
        l = np.asarray(l, dtype=float).reshape(3,)
        return self.extension_to_pwm(l - self.l0)
