"""
Fault-injection check for the epistemic interlock: the 128-seed evaluation
reports a 100% causal-falsification pass rate and a 0% interlock trigger
rate, which demonstrates the identification pipeline is accurate but does
NOT, by itself, demonstrate that the interlock can actually block execution
when given a wrong model. This script deliberately corrupts otherwise-correct
identification results by a known factor, re-runs the real falsification
test against ground truth object state, and confirms the interlock correctly
flags the mismatch and would abort -- fail-closed behavior demonstrated
directly, not just asserted as an architectural property.

Writes results/interlock_fault_injection.json (per-seed records + aggregate)
and exits nonzero unless every requested seed produced a valid identification
that was then corrupted and blocked -- so a passing exit code means exactly
what the printed summary claims, not just "ran without crashing".

Usage:
    python verify_interlock.py --seeds 16
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from physica import episode

ROOT = Path(__file__).resolve().parent


def _sanitize_nonfinite(obj):
    """NaN/Infinity are valid Python floats but not valid JSON (RFC 8259). Recursively
    replaces any non-finite float with None so the committed artifact is strict JSON."""
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nonfinite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def run(n_seeds: int, start_seed: int, out_path: Path) -> tuple[list[dict], int, int]:
    cases = [
        ("mass_underestimate_5x", lambda m, f: (m / 5.0, f)),
        ("mass_overestimate_5x", lambda m, f: (m * 5.0, f)),
        ("friction_overestimate_4x", lambda m, f: (m, f * 4.0)),
        ("friction_underestimate_4x", lambda m, f: (m, f / 4.0)),
    ]

    records = []
    skipped = 0
    total = 0
    caught = 0
    for i in range(n_seeds):
        seed = start_seed + i
        model, data, gt, sign, box_geom, finger_geoms, base_targets = episode._new_sim(seed)
        est = episode.identify_physics(model, data, box_geom, finger_geoms, sign, base_targets)
        if not episode.estimate_is_valid(est):
            skipped += 1
            continue  # can't meaningfully corrupt an already-invalid estimate

        case_name, corrupt = cases[i % len(cases)]
        bad_mass, bad_friction = corrupt(est["mass_hat"], est["friction_hat"])

        # Fresh sim so the corrupted test starts from the same clean object state the real
        # falsification test would, not from wherever identify_physics left the object.
        model2, data2, gt2, sign2, box_geom2, finger_geoms2, base_targets2 = episode._new_sim(seed)
        causal = episode.falsification_test(
            model2, data2, box_geom2, finger_geoms2, sign2, base_targets2, seed,
            bad_mass, bad_friction,
            friction_source=est.get("friction_source", "slip_ratio"),
            probe_peak_held_n=est.get("friction_probe_peak_n", 0.0),
        )
        total += 1
        blocked = not causal["causal_pass"]
        caught += blocked
        records.append({
            "seed": seed,
            "corruption_case": case_name,
            "true_mass": gt.mass,
            "true_friction": gt.friction,
            "corrupted_mass": bad_mass,
            "corrupted_friction": bad_friction,
            "predicted_hold": causal["predicted_hold"],
            "actual_hold": causal["actual_hold"],
            "causal_pass": causal["causal_pass"],
            "execution_blocked": blocked,
        })
        print(f"seed={seed:2d} case={case_name:26s} true_mass={gt.mass:.3f} true_mu={gt.friction:.3f} "
              f"corrupted_mass={bad_mass:.3f} corrupted_mu={bad_friction:.3f} "
              f"interlock_blocked={blocked}")

    rejection_rate = caught / total if total else 0.0
    print(f"\n{caught}/{total} deliberately corrupted identifications were correctly blocked "
          f"by the interlock before execution ({rejection_rate*100:.1f}%). "
          f"({skipped} seed(s) skipped: identification itself was invalid.)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _sanitize_nonfinite({
        "requested_seeds": n_seeds,
        "start_seed": start_seed,
        "completed_cases": total,
        "skipped_cases": skipped,
        "blocked_cases": caught,
        "rejection_rate": rejection_rate,
        "records": records,
    })
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(f"Wrote {out_path}")

    return records, total, caught


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--start-seed", type=int, default=1)
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "interlock_fault_injection.json"))
    args = ap.parse_args()
    _, total_cases, blocked_cases = run(args.seeds, args.start_seed, Path(args.out))

    if total_cases != args.seeds or blocked_cases != args.seeds:
        print(f"\nFAIL: expected all {args.seeds} requested seeds to produce a valid identification "
              f"that was then corrupted and blocked; got {total_cases} completed, {blocked_cases} blocked.",
              file=sys.stderr)
        sys.exit(1)
