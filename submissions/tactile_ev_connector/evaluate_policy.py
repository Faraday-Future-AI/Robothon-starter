from __future__ import annotations

import argparse
import json

from run import RESULTS, TARGET_DEPTH, run_trial, write_scene


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate tactile closed-loop insertion against the open-loop baseline."
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-success", type=float, default=0.95)
    parser.add_argument("--out", default=RESULTS / "policy_eval.json")
    parser.add_argument("--include-results", action="store_true", help="include every rollout row in the JSON report")
    args = parser.parse_args()

    write_scene()
    closed_results = []
    baseline_results = []
    for seed in range(args.seed, args.seed + args.episodes):
        closed, _ = run_trial(seed, "closed_loop", collect=False)
        baseline, _ = run_trial(seed, "baseline", collect=False)
        closed_results.append(closed)
        baseline_results.append(baseline)

    closed_success = sum(1 for item in closed_results if item.success)
    baseline_success = sum(1 for item in baseline_results if item.success)
    closed_depths = [item.depth_m for item in closed_results]
    closed_y = [item.y_error_m for item in closed_results]
    baseline_y = [item.y_error_m for item in baseline_results]
    report = {
        "project": "Tactile EV Connector Clinic",
        "controller": "tactile state machine with per-finger slip recovery and pose feedback",
        "episodes": args.episodes,
        "target_depth_m": TARGET_DEPTH,
        "closed_loop_success_count": closed_success,
        "closed_loop_success_rate": round(closed_success / max(1, args.episodes), 4),
        "baseline_success_count": baseline_success,
        "baseline_success_rate": round(baseline_success / max(1, args.episodes), 4),
        "success_count_delta": closed_success - baseline_success,
        "summary": {
            "closed_loop_mean_depth_m": round(sum(closed_depths) / max(1, len(closed_depths)), 5),
            "closed_loop_mean_y_error_m": round(sum(closed_y) / max(1, len(closed_y)), 5),
            "baseline_mean_y_error_m": round(sum(baseline_y) / max(1, len(baseline_y)), 5),
            "failed_closed_loop_seeds": [item.seed for item in closed_results if not item.success],
        },
    }
    if args.include_results:
        report["closed_loop_results"] = [item.as_dict() for item in closed_results]
        report["baseline_results"] = [item.as_dict() for item in baseline_results]
    out_path = args.out
    if isinstance(out_path, str):
        from pathlib import Path

        out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["closed_loop_success_rate"] >= args.min_success else 2


if __name__ == "__main__":
    raise SystemExit(main())
