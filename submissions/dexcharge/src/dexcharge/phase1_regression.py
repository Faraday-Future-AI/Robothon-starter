from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, load_config
from .episode import run_episode


OUTPUT_DIR = PROJECT_ROOT / "outputs"

EXPECTED_OUTCOMES: dict[int, dict[str, bool]] = {
    101: {"baseline": True, "tactile": True},
    102: {"baseline": False, "tactile": True},
    103: {"baseline": False, "tactile": True},
    104: {"baseline": False, "tactile": True},
    105: {"baseline": False, "tactile": True},
    106: {"baseline": False, "tactile": True},
    107: {"baseline": False, "tactile": True},
    108: {"baseline": False, "tactile": True},
    109: {"baseline": False, "tactile": True},
    110: {"baseline": True, "tactile": True},
    111: {"baseline": True, "tactile": True},
    112: {"baseline": False, "tactile": False},
    113: {"baseline": False, "tactile": True},
    114: {"baseline": True, "tactile": True},
    115: {"baseline": False, "tactile": False},
    116: {"baseline": False, "tactile": False},
}


def run_phase1_regression() -> dict[str, Any]:
    cfg = load_config()
    records: list[dict[str, Any]] = []
    start = time.perf_counter()
    for seed in sorted(EXPECTED_OUTCOMES):
        records.append(run_episode(seed=seed, controller_name="baseline", config=cfg, record_telemetry=False))
        records.append(run_episode(seed=seed, controller_name="tactile", config=cfg, record_telemetry=False))

    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for record in records:
        controller = "baseline" if record["controller"] == "OpenLoopBaseline" else "tactile"
        by_seed.setdefault(int(record["seed"]), {})[controller] = record

    mismatches: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for seed, expected in EXPECTED_OUTCOMES.items():
        pair = by_seed[seed]
        baseline_success = bool(pair["baseline"]["success"])
        tactile_success = bool(pair["tactile"]["success"])
        row = {
            "seed": seed,
            "expected_baseline": expected["baseline"],
            "actual_baseline": baseline_success,
            "expected_tactile": expected["tactile"],
            "actual_tactile": tactile_success,
            "baseline_reason": pair["baseline"]["failure_reason"],
            "tactile_reason": pair["tactile"]["failure_reason"],
            "baseline_peak_force_n": pair["baseline"]["peak_contact_force_n"],
            "tactile_peak_force_n": pair["tactile"]["peak_contact_force_n"],
        }
        paired_rows.append(row)
        if baseline_success != expected["baseline"] or tactile_success != expected["tactile"]:
            mismatches.append(row)

    baseline_successes = sum(1 for row in paired_rows if row["actual_baseline"])
    tactile_successes = sum(1 for row in paired_rows if row["actual_tactile"])
    paired_improvement = sum(1 for row in paired_rows if row["actual_tactile"] and not row["actual_baseline"])
    worst_force = max(max(row["baseline_peak_force_n"], row["tactile_peak_force_n"]) for row in paired_rows)
    hard_violations = sum(
        int(record.get("force_threshold_violation", False))
        for record in records
    )
    finite_count = sum(int(record["finite_state"]) for record in records)

    first = [run_episode(seed=s, controller_name="tactile", config=cfg, record_telemetry=False) for s in (101, 102, 103, 104)]
    second = [run_episode(seed=s, controller_name="tactile", config=cfg, record_telemetry=False) for s in (101, 102, 103, 104)]
    first_pairs = [(r["seed"], r["success"], r["failure_reason"]) for r in first]
    second_pairs = [(r["seed"], r["success"], r["failure_reason"]) for r in second]
    deterministic = first_pairs == second_pairs

    checks = {
        "outcomes_identical": not mismatches,
        "baseline_successes_is_4": baseline_successes == 4,
        "tactile_successes_at_least_13": tactile_successes >= 13,
        "paired_improvement_at_least_9": paired_improvement >= 9,
        "worst_force_le_23_n": worst_force <= 23.0,
        "zero_hard_force_violations": hard_violations == 0,
        "deterministic_replay_pass": deterministic,
        "finite_state_pass_32": finite_count == 32,
    }
    result = {
        "passed": all(checks.values()),
        "runtime_s": round(time.perf_counter() - start, 6),
        "checks": checks,
        "baseline_successes": baseline_successes,
        "tactile_successes": tactile_successes,
        "paired_improvement": paired_improvement,
        "worst_peak_contact_force_n": worst_force,
        "hard_threshold_violations": hard_violations,
        "finite_state_pass_count": finite_count,
        "deterministic_replay": {
            "status": "PASS" if deterministic else "FAIL",
            "first": first_pairs,
            "second": second_pairs,
        },
        "mismatches": mismatches,
        "paired_rows": paired_rows,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "phase1_regression.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def main() -> int:
    result = run_phase1_regression()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
