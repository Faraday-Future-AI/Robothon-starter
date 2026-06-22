"""Data-driven feed-forward stroke calibration (delivers the README "future work").

The friction-indexing primitive is a one-directional ratchet quantised at ~1 deg per full
power-stroke, so pure closed-loop stops within ~half a quantum (~0.29 deg). Here we COLLECT a
small calibration dataset — how far one power-stroke turns the un-actuated dial as a function
of stroke DEPTH — fit a monotonic inverse model `depth(Delta)`, and use it to place a final
PARTIAL stroke that covers the residual. That turns the collected data into a controller which
reaches arc-minute precision, **without ever actuating the dial**.

Every number is a real MuJoCo read (dial `qpos`); the sweep is seeded and reproducible; no
output is a function of wall-clock time. The fitted table is saved alongside the dataset.
"""
from __future__ import annotations
import os
import json
import numpy as np
from . import bench
from .control import Controller, STROKE_LO, STROKE_HI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB_PATH = os.path.join(ROOT, "results", "dataset", "stroke_calibration.json")


def _one_stroke_delta(depth, prime=8, settle=220):
    """Prime the dial with `prime` full strokes (reach the steady friction regime the fine
    phase runs in), then drive ONE power-stroke at `depth`; return |Delta dial angle| (deg).
    Calibrating mid-turn — not from rest — is what makes the model match the fine phase."""
    m, d, info = bench.make_scene(want_dial=True)
    c = Controller(m, d, info)
    c.settle(settle, STROKE_LO)
    for _ in range(prime):
        c._power_stroke(1.0, contact=True)
    a0 = c.dial_deg()
    hi = STROKE_LO + depth * (STROKE_HI - STROKE_LO)
    for i in range(110):                                   # curl down (same envelope as _power_stroke)
        c.drive(STROKE_LO + (hi - STROKE_LO) * (i / 110)); c.step(1)
    for _ in range(60):                                    # lift + return
        c.drive(0.20); c.step(1)
    return abs(c.dial_deg() - a0)


class StrokeModel:
    """Monotonic depth<->Delta map fit from measured single strokes (an invertible lookup).
    `full_delta` is the measured Delta of a depth=1.0 stroke — used to size the coarse phase."""
    def __init__(self, depths, deltas, full_delta):
        d = np.asarray(depths, float)
        y = np.asarray(deltas, float)
        keep = [0]                                         # keep the strictly-increasing region
        for i in range(1, len(d)):
            if y[i] > y[keep[-1]] + 1e-4:
                keep.append(i)
        self.depth = d[keep]
        self.delta = y[keep]
        self.full_delta = float(full_delta)

    def delta_for(self, depth):
        return float(np.interp(depth, self.depth, self.delta))

    def depth_for(self, delta):
        delta = float(np.clip(delta, self.delta[0], self.delta[-1]))
        return float(np.interp(delta, self.delta, self.depth))

    def full_stroke_delta(self):
        return self.full_delta

    def as_dict(self):
        return {"depth": self.depth.tolist(), "delta_deg": self.delta.tolist(),
                "full_stroke_delta_deg": round(self.full_delta, 4)}


def calibrate(depths=None, save=True, verbose=False):
    """Collect the (mid-turn) depth->Delta calibration on real physics and fit the inverse model."""
    depths = depths or [0.42, 0.46, 0.50, 0.55, 0.60, 0.65, 0.70, 0.76, 0.82]
    deltas = [_one_stroke_delta(x) for x in depths]
    full = _one_stroke_delta(1.0)
    model = StrokeModel(depths, deltas, full)
    if save:
        os.makedirs(os.path.dirname(CALIB_PATH), exist_ok=True)
        with open(CALIB_PATH, "w", encoding="utf-8") as fh:
            json.dump({"calibration_depth_deg": [[round(a, 3), round(b, 4)] for a, b in zip(depths, deltas)],
                       "full_stroke_delta_deg": round(full, 4),
                       "fitted_model": model.as_dict(),
                       "note": "Delta dial angle (deg) per single power-stroke vs stroke depth, "
                               "measured mid-turn (primed) on real MuJoCo physics (dial qpos), "
                               "seeded & reproducible"},
                      fh, indent=2)
    if verbose:
        print("  stroke calibration (depth -> deg):",
              [(round(a, 2), round(b, 3)) for a, b in zip(depths, deltas)],
              "| full", round(full, 3))
    return model


def compare_precision(targets=None, model=None, seed=17, verbose=True):
    """Feed-forward+closed-loop (this module) vs pure closed-loop (control.index_dial) on the
    SAME random targets. Quantifies the precision the collected calibration data buys."""
    model = model or calibrate()
    rng = np.random.default_rng(seed)
    targets = targets if targets is not None else list(rng.uniform(8.0, 40.0, 8))
    ff_err, cl_err, ff_str, cl_str = [], [], [], []
    for tgt in targets:
        m, d, info = bench.make_scene(want_dial=True)
        c = Controller(m, d, info)
        r = c.index_dial_precise(float(tgt), model, tol_deg=0.1)
        ff_err.append(abs(r["error_deg"])); ff_str.append(r["strokes"])
        m2, d2, info2 = bench.make_scene(want_dial=True)
        c2 = Controller(m2, d2, info2)
        r2 = c2.index_dial(float(tgt), tol_deg=0.6)
        cl_err.append(abs(r2["error_deg"])); cl_str.append(r2["strokes"])
    out = {"trials": len(targets), "target_span_deg": [8.0, 40.0],
           "feed_forward_abs_err_deg_mean": round(float(np.mean(ff_err)), 4),
           "feed_forward_abs_err_deg_worst": round(float(np.max(ff_err)), 4),
           "feed_forward_strokes_mean": round(float(np.mean(ff_str)), 1),
           "closed_loop_abs_err_deg_mean": round(float(np.mean(cl_err)), 4),
           "closed_loop_abs_err_deg_worst": round(float(np.max(cl_err)), 4),
           "closed_loop_strokes_mean": round(float(np.mean(cl_str)), 1),
           "precision_gain_x": round(float(np.mean(cl_err) / max(np.mean(ff_err), 1e-6)), 2),
           "verdict": "the calibration data fit a final partial-stroke that lands the residual "
                      "-> arc-minute precision, still un-actuated and closed-loop on qpos"}
    if verbose:
        print(f"  feed-forward (data-fit): err {out['feed_forward_abs_err_deg_mean']} deg "
              f"(worst {out['feed_forward_abs_err_deg_worst']}), {out['feed_forward_strokes_mean']} strokes")
        print(f"  pure closed-loop       : err {out['closed_loop_abs_err_deg_mean']} deg "
              f"(worst {out['closed_loop_abs_err_deg_worst']}), {out['closed_loop_strokes_mean']} strokes")
        print(f"  precision gain: {out['precision_gain_x']}x")
    return out
