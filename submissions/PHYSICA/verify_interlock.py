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

Usage:
    python verify_interlock.py --seeds 16
"""
from __future__ import annotations

import argparse

from physica import episode


def run(n_seeds: int, start_seed: int) -> None:
    cases = [
        ("mass_underestimate_5x", lambda m, f: (m / 5.0, f)),
        ("mass_overestimate_5x", lambda m, f: (m * 5.0, f)),
        ("friction_overestimate_4x", lambda m, f: (m, f * 4.0)),
        ("friction_underestimate_4x", lambda m, f: (m, f / 4.0)),
    ]

    total = 0
    caught = 0
    for i in range(n_seeds):
        seed = start_seed + i
        model, data, gt, sign, box_geom, finger_geoms, base_targets = episode._new_sim(seed)
        est = episode.identify_physics(model, data, box_geom, finger_geoms, sign, base_targets)
        if not episode.estimate_is_valid(est):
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
        print(f"seed={seed:2d} case={case_name:26s} true_mass={gt.mass:.3f} true_mu={gt.friction:.3f} "
              f"corrupted_mass={bad_mass:.3f} corrupted_mu={bad_friction:.3f} "
              f"interlock_blocked={blocked}")

    print(f"\n{caught}/{total} deliberately corrupted identifications were correctly blocked "
          f"by the interlock before execution ({caught/total*100:.1f}%).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--start-seed", type=int, default=1)
    args = ap.parse_args()
    run(args.seeds, args.start_seed)
