from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATASET_DIR = PROJECT_DIR / "dataset"


REQUIRED_SUMMARY_FIELDS = [
    "uuid",
    "duration_s",
    "demo_video_duration_rule_pass",
    "rules_alignment_pass",
    "task_gates_passed",
    "task_gate_count",
    "object_snap_events",
    "cap_rotation_success",
    "load_hold_success",
    "contact_causality_pass",
    "feedback_success_rate",
    "baseline_success_rate",
]

KEY_EVIDENCE_FILES = [
    PROJECT_DIR / "registration.json",
    PROJECT_DIR / "scene.xml",
    PROJECT_DIR / "run_demo.py",
    PROJECT_DIR / "validate_submission.py",
    PROJECT_DIR / "README.md",
    PROJECT_DIR / "JUDGE_BRIEF.md",
    PROJECT_DIR / "submission_manifest.json",
    OUTPUT_DIR / "demo.mp4",
    OUTPUT_DIR / "summary.json",
    OUTPUT_DIR / "validator_report.json",
    OUTPUT_DIR / "submission_readiness_report.json",
    OUTPUT_DIR / "contact_timeline.json",
    DATASET_DIR / "task_suite_report.json",
    DATASET_DIR / "stress_eval.json",
    DATASET_DIR / "contact_causality_report.json",
    DATASET_DIR / "residual_tactile_policy_report.json",
]


def _portable(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scene_counts(scene_path: Path) -> dict[str, int]:
    try:
        root = ET.parse(scene_path).getroot()
    except Exception:
        return {"body_count": 0, "joint_count": 0, "geom_count": 0, "site_count": 0, "sensor_count": 0, "actuator_count": 0}
    return {
        "body_count": len(root.findall(".//body")),
        "joint_count": len(root.findall(".//joint")),
        "geom_count": len(root.findall(".//geom")),
        "site_count": len(root.findall(".//site")),
        "sensor_count": len(list(root.findall(".//sensor/*"))),
        "actuator_count": len(list(root.findall(".//actuator/*"))),
    }


def build_reproducibility_audit(
    *,
    output_dir: Path = OUTPUT_DIR,
    dataset_dir: Path = DATASET_DIR,
    update_summary: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    summary = _load_json(output_dir / "summary.json", {})
    registration = _load_json(PROJECT_DIR / "registration.json", {})
    readiness = _load_json(output_dir / "submission_readiness_report.json", {})
    missing_fields = [field for field in REQUIRED_SUMMARY_FIELDS if field not in summary]
    manifest_rows: list[dict[str, Any]] = []
    for path in KEY_EVIDENCE_FILES:
        manifest_rows.append(
            {
                "path": _portable(path),
                "exists": path.exists(),
                "bytes": path.stat().st_size if path.exists() else 0,
                "sha256": _sha256(path) if path.exists() else "",
            }
        )

    scene_counts = _scene_counts(PROJECT_DIR / "scene.xml")
    command_manifest = [
        "python submissions/dexhand_lab/run_demo.py",
        "python submissions/dexhand_lab/run_demo.py --episodes 3 --seed 42 --no-video --difficulty medium",
        "python submissions/dexhand_lab/run_stress_eval.py --seeds 32",
        "python submissions/dexhand_lab/validate_submission.py",
    ]
    missing_files = [row["path"] for row in manifest_rows if not row["exists"]]
    uuid_match = (
        str(registration.get("uuid", "")).strip()
        == str(summary.get("uuid", "")).strip()
        == str(readiness.get("registration_uuid", "")).strip()
    )
    audit_pass = bool(
        not missing_fields
        and not missing_files
        and uuid_match
        and bool(summary.get("demo_video_duration_rule_pass"))
        and scene_counts["joint_count"] >= 15
        and scene_counts["sensor_count"] >= 5
        and scene_counts["actuator_count"] >= 10
    )
    report = {
        "project": "DexHand Lab",
        "reproducibility_audit_available": True,
        "reproducibility_audit_pass": audit_pass,
        "registration_uuid": registration.get("uuid"),
        "uuid_consistency_pass": uuid_match,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "command_manifest": command_manifest,
        "validator_status_at_audit_time": summary.get("validation_passed", "not_run_yet"),
        "missing_summary_fields": missing_fields,
        "missing_evidence_files": missing_files,
        "evidence_file_count": len(manifest_rows),
        "evidence_manifest_path": "submissions/dexhand_lab/dataset/evidence_file_manifest.csv",
        "scene_mjcf_counts": scene_counts,
        "asset_dependency_mode": "self-contained MJCF primitives plus generated local evidence; no runtime network asset download",
        "summary_sha256": next((row["sha256"] for row in manifest_rows if row["path"].endswith("outputs/summary.json")), ""),
        "demo_sha256": next((row["sha256"] for row in manifest_rows if row["path"].endswith("outputs/demo.mp4")), ""),
        "honest_scope": "Reproducibility audit verifies local files, hashes, schemas, and MJCF counts; it is not an official event score.",
    }
    report_path = dataset_dir / "reproducibility_audit.json"
    manifest_path = dataset_dir / "evidence_file_manifest.csv"
    scorecard_path = output_dir / "reproducibility_scorecard.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scorecard_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "exists", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    update = {
        "reproducibility_audit_available": True,
        "reproducibility_audit_pass": audit_pass,
        "reproducibility_audit_report_path": "submissions/dexhand_lab/dataset/reproducibility_audit.json",
        "reproducibility_scorecard_path": "submissions/dexhand_lab/outputs/reproducibility_scorecard.json",
        "evidence_file_manifest_path": "submissions/dexhand_lab/dataset/evidence_file_manifest.csv",
        "evidence_manifest_file_count": len(manifest_rows),
        "scene_body_count": scene_counts["body_count"],
        "scene_joint_count": scene_counts["joint_count"],
        "scene_geom_count": scene_counts["geom_count"],
        "scene_site_count": scene_counts["site_count"],
        "scene_sensor_count": scene_counts["sensor_count"],
        "scene_actuator_count": scene_counts["actuator_count"],
        "asset_dependency_mode": report["asset_dependency_mode"],
    }
    if update_summary:
        summary_path = output_dir / "summary.json"
        if summary_path.exists():
            summary.update(update)
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return update


def main() -> int:
    result = build_reproducibility_audit()
    print("DexHand reproducibility audit")
    print("-----------------------------")
    print(f"Pass: {str(bool(result['reproducibility_audit_pass'])).lower()}")
    print(f"Evidence files: {int(result['evidence_manifest_file_count'])}")
    print(f"Scene joints/sensors/actuators: {result['scene_joint_count']}/{result['scene_sensor_count']}/{result['scene_actuator_count']}")
    return 0 if result["reproducibility_audit_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
