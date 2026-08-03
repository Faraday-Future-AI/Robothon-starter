"""
Force-measurement noise sensitivity check for identification: the README claims
that under an injected force-reading perturbation modeled on real hardware,
mass identification stays accurate (median ~0.15%) while friction identification
degrades gracefully (median ~1.0%, p90 ~4.3%) thanks to the p90-of-slip-ratio
estimator (see FRICTION_SIGNAL_FLOOR_N and its docstring in physica/episode.py)
rather than a running maximum. That claim previously existed only as README
prose from a one-off, uncommitted experiment. This script makes it independently
runnable: it injects i.i.d. Gaussian noise, sigma = the Franka Emika Panda's
documented Force noise (RMS): 0.035N (see FRANKA_FORCE_NOISE_RMS_N), onto every
force reading the identification pipeline sees, by monkey-patching
`physica.core.calibrated_box_force` -- the single choke point every mass/friction
probe and the grip regulator read force through (verified: grep shows no other
force-sensing entry point) -- for the duration of each episode, then runs the
real, unmodified `identify_physics` and compares against ground truth.

Scope and limits of this check, stated plainly rather than implied by the name:
  - The injected vector-force and scalar-normal-force perturbations are drawn
    independently in this script; on real hardware both derive from the same
    underlying joint-torque wrench estimate, so they would be correlated, not
    independent. This is a simplified sensitivity model, not a hardware-in-the-
    loop noise replay.
  - The one-time global slip-ratio calibration (`get_mu_calibration`, see
    physica/episode.py) is not pre-warmed before the noise patch is applied, so
    its own 24 calibration-seed simulations also see noisy force readings on a
    fresh run -- the calibration factor itself is computed under the same
    injected noise as the seeds being evaluated, not against a clean baseline.
    The resulting factor is recorded in this script's own output
    (`mu_calibration_factor_under_noise`) for exactly this reason.
  - Only force-reading noise is modeled. Position/velocity sensing noise,
    calibration drift, bias, latency, and colored (non-white) noise are not
    modeled here.
  - This is a sensitivity check on the identification pipeline in simulation,
    not a validation of the real, physical Panda hardware.

Usage:
    python run_noise_evaluation.py --seeds 30
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from physica import core, episode

ROOT = Path(__file__).resolve().parent


def _sanitize_nonfinite(obj):
    """NaN/Infinity are valid Python floats but not valid JSON (RFC 8259). Recursively
    replaces any non-finite float with None so the committed artifact is strict JSON."""
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nonfinite(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not math.isfinite(obj):
        return None
    return obj


class NoiseInjector:
    """Monkey-patches core.calibrated_box_force to add i.i.d. Gaussian noise
    (RMS = FRANKA_FORCE_NOISE_RMS_N, the documented Panda joint-torque-derived
    force noise floor) to both the returned force vector and its normal
    magnitude, independently, matching how two separate downstream statistics
    (a per-axis vector component and a scalar magnitude) would each pick up
    independent noise on real hardware rather than a single correlated offset."""

    def __init__(self, rms_n: float, rng: np.random.Generator):
        self.rms_n = rms_n
        self.rng = rng
        self._real = core.calibrated_box_force

    def _noisy(self, model, data, box_geom, finger_geoms, sign):
        f, n_meas = self._real(model, data, box_geom, finger_geoms, sign)
        f_noisy = f + self.rng.normal(0.0, self.rms_n, size=3)
        n_noisy = n_meas + self.rng.normal(0.0, self.rms_n)
        return f_noisy, n_noisy

    def __enter__(self):
        core.calibrated_box_force = self._noisy
        return self

    def __exit__(self, *exc):
        core.calibrated_box_force = self._real
        return False


def run(n_seeds: int, start_seed: int, out_path: Path, seed_rng: int) -> dict:
    rng = np.random.default_rng(seed_rng)
    records = []
    with NoiseInjector(episode.FRANKA_FORCE_NOISE_RMS_N, rng):
        for i in range(n_seeds):
            seed = start_seed + i
            model, data, gt, sign, box_geom, finger_geoms, base_targets = episode._new_sim(seed)
            est = episode.identify_physics(model, data, box_geom, finger_geoms, sign, base_targets)
            valid = episode.estimate_is_valid(est)
            mass_err = abs(est["mass_hat"] - gt.mass) / gt.mass if valid else None
            friction_err = abs(est["friction_hat"] - gt.friction) / gt.friction if valid else None
            records.append({
                "seed": seed,
                "valid": bool(valid),
                "mass_rel_err": mass_err,
                "friction_rel_err": friction_err,
            })
            print(f"seed={seed:2d} valid={valid} mass_err={mass_err if mass_err is None else f'{mass_err*100:.2f}%'} "
                  f"friction_err={friction_err if friction_err is None else f'{friction_err*100:.2f}%'}")

    valid_records = [r for r in records if r["valid"]]
    mass_errs = [r["mass_rel_err"] for r in valid_records]
    friction_errs = [r["friction_rel_err"] for r in valid_records]
    summary = {
        "n_seeds": n_seeds,
        "force_noise_rms_n": episode.FRANKA_FORCE_NOISE_RMS_N,
        # Computed lazily inside the noise-patched region above (not pre-warmed), so this is
        # the calibration factor as seen under the same injected noise as the evaluated seeds --
        # see the module docstring's "Scope and limits" for why that's disclosed rather than
        # silently produced from a clean calibration run.
        "mu_calibration_factor_under_noise": episode.get_mu_calibration(),
        "valid_count": len(valid_records),
        "valid_rate": len(valid_records) / n_seeds if n_seeds else 0.0,
        "mean_mass_rel_err": float(np.mean(mass_errs)) if mass_errs else None,
        "median_mass_rel_err": float(np.median(mass_errs)) if mass_errs else None,
        "p90_mass_rel_err": float(np.percentile(mass_errs, 90)) if mass_errs else None,
        "mean_friction_rel_err": float(np.mean(friction_errs)) if friction_errs else None,
        "median_friction_rel_err": float(np.median(friction_errs)) if friction_errs else None,
        "p90_friction_rel_err": float(np.percentile(friction_errs, 90)) if friction_errs else None,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _sanitize_nonfinite({"summary": summary, "records": records})
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False))

    print("\n=== NOISE EVALUATION SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nWrote {out_path}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--start-seed", type=int, default=1)
    ap.add_argument("--noise-rng-seed", type=int, default=0,
                     help="seeds the injected-noise RNG only; physics seeds are --start-seed..")
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "noise_evaluation.json"))
    args = ap.parse_args()
    run(args.seeds, args.start_seed, Path(args.out), args.noise_rng_seed)
