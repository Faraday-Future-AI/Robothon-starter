from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .grasp_episode import load_hand_config, run_grasp_episode
from .grasp_recovery import _stable_hash


OUTPUT_DIR = PROJECT_ROOT / "outputs"
HOLDOUT_SEEDS = list(range(1201, 1233))


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _compact(row: dict[str, Any]) -> dict[str, Any]:
    metrics = row["metrics"]
    return {
        "seed": int(row["seed"]),
        "controller": row["controller"],
        "success": bool(row["success"]),
        "failure_reason": row["failure_reason"],
        "hidden_randomization": row["hidden_randomization"],
        "metrics": {
            "lift_height_m": metrics["lift_height_m"],
            "transport_distance_m": metrics["transport_distance_m"],
            "max_transport_translation_drift_m": metrics["max_transport_translation_drift_m"],
            "max_transport_orientation_drift_deg": metrics["max_transport_orientation_drift_deg"],
            "max_tug_induced_translation_drift_m": metrics["max_tug_induced_translation_drift_m"],
            "peak_actual_pad_force_n": metrics["peak_actual_pad_force_n"],
            "peak_total_actual_pad_force_n": metrics["peak_total_actual_pad_force_n"],
            "object_dropped": metrics["object_dropped"],
            "premature_tug_requests": metrics["premature_tug_requests"],
            "tug_survived": metrics["tug_survived"],
            "tug_state": metrics["tug_state"],
            "continuous_tug_sample_count": metrics["continuous_tug_sample_count"],
            "finite_state": metrics["finite_state"],
        },
        "state_transition_sequence_hash": _stable_hash(row.get("state_timeline", [])),
        "command_stream_hash": _stable_hash(row.get("finger_commands", [])),
        "tug_sample_hash": _stable_hash(metrics.get("tug_samples", [])),
    }


def _determinism(records: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    for row in records:
        replay = run_grasp_episode(seed=int(row["seed"]), controller_name="adaptive", config=cfg, record_telemetry=False)
        checks = {
            "success": replay["success"] == row["success"],
            "failure_reason": replay["failure_reason"] == row["failure_reason"],
            "state_transition_sequence_hash": _stable_hash(replay.get("state_timeline", [])) == _stable_hash(row.get("state_timeline", [])),
            "command_stream_hash": _stable_hash(replay.get("finger_commands", [])) == _stable_hash(row.get("finger_commands", [])),
            "tug_sample_hash": _stable_hash(replay["metrics"].get("tug_samples", [])) == _stable_hash(row["metrics"].get("tug_samples", [])),
            "max_tug_induced_translation_drift_m": replay["metrics"]["max_tug_induced_translation_drift_m"] == row["metrics"]["max_tug_induced_translation_drift_m"],
            "peak_force": replay["metrics"]["peak_actual_pad_force_n"] == row["metrics"]["peak_actual_pad_force_n"],
        }
        if not all(checks.values()):
            mismatches.append({"seed": row["seed"], "checks": checks})
    return {"status": "PASS" if not mismatches else "FAIL", "mismatches": mismatches}


def run_holdout() -> dict[str, Any]:
    cfg = load_hand_config()
    records = [
        run_grasp_episode(seed=seed, controller_name="adaptive", config=cfg, record_telemetry=False)
        for seed in HOLDOUT_SEEDS
    ]
    compact = [_compact(row) for row in records]
    raw_path = OUTPUT_DIR / "phase2a_r4_holdout_rollouts.jsonl"
    _write_jsonl(raw_path, compact)
    reloaded = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    successes = sum(1 for row in reloaded if row["success"])
    drops = sum(1 for row in reloaded if row["metrics"]["object_dropped"])
    hard_force = sum(
        1
        for row in reloaded
        if row["metrics"]["peak_actual_pad_force_n"] > 25.0
        or row["metrics"]["peak_total_actual_pad_force_n"] > 80.0
    )
    premature = sum(int(row["metrics"]["premature_tug_requests"]) for row in reloaded)
    contiguous_ok = all(
        (not row["success"])
        or (
            row["metrics"]["continuous_tug_sample_count"] == 150
            and row["metrics"]["tug_state"] == "COMPLETE"
            and row["metrics"]["tug_survived"]
        )
        for row in reloaded
    )
    finite = sum(1 for row in reloaded if row["metrics"]["finite_state"])
    determinism = _determinism(records, cfg)

    stress_cfg = json.loads(json.dumps(cfg))
    stress_cfg["success"]["tug_force_n"] = 4.25
    stress = run_grasp_episode(seed=215, controller_name="adaptive", config=stress_cfg, record_telemetry=False)
    stress_payload = {
        "seed": 215,
        "diagnostic_tug_force_n": 4.25,
        "official_gate_unchanged": True,
        "success": stress["success"],
        "failure_reason": stress["failure_reason"],
        "drop": bool(stress["metrics"]["object_dropped"]),
        "max_tug_induced_translation_drift_m": stress["metrics"]["max_tug_induced_translation_drift_m"],
        "max_tug_induced_translation_drift_mm": round(stress["metrics"]["max_tug_induced_translation_drift_m"] * 1000.0, 6),
        "continuous_tug_sample_count": stress["metrics"]["continuous_tug_sample_count"],
        "tug_state": stress["metrics"]["tug_state"],
    }
    _write_json(OUTPUT_DIR / "phase2a_r4_seed215_margin_stress.json", stress_payload)

    payload = {
        "scope": "phase2a_r4_holdout_characterization",
        "seeds": HOLDOUT_SEEDS,
        "adaptive_successes": successes,
        "attempts": len(reloaded),
        "drops": drops,
        "hard_force_violations": hard_force,
        "premature_tug_requests": premature,
        "contiguous_4n_tug_successful_episodes": "PASS" if contiguous_ok else "FAIL",
        "finite_state_count": finite,
        "deterministic_replay": determinism["status"],
        "deterministic_replay_details": determinism,
        "failed_seeds": [row["seed"] for row in reloaded if not row["success"]],
        "raw_sha256": _sha256_path(raw_path),
        "stress_test": stress_payload,
        "passed": (
            successes >= 28
            and drops == 0
            and hard_force == 0
            and premature == 0
            and contiguous_ok
            and finite == len(reloaded)
            and determinism["status"] == "PASS"
        ),
    }
    _write_json(OUTPUT_DIR / "phase2a_r4_holdout_metrics.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> int:
    return 0 if run_holdout()["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
