"""ARSA-X submission validation script.

Ensures the submission package is internally consistent before PR submission.
Run from the repository root:

    python submissions/arsa-x/validate_submission.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

REQUIRED_ARTIFACTS = {
    "README.md": "Project documentation",
    "registration.json": "Hackathon registration UUID",
    "requirements.txt": "Python dependencies",
    "setup.py": "One-command setup script",
    "run.py": "Main entry point",
    "EVALUATION_GUIDE.md": "AI judge scoring guide",
    "rubric_scorecard.json": "Self-audit scorecard",
    "submission_manifest.json": "Machine-readable manifest",
    "src/env/robot.py": "Robot model and tissue construction",
    "src/env/scene.py": "Surgical scene",
    "src/env/tissue.py": "Deformable tissue diagnostics",
    "src/perception/sensors.py": "Sensor suite",
    "src/skills/__init__.py": "Skill registry",
    "src/skills/base.py": "Skill base class",
    "src/skills/grasp_needle.py": "Grasp skill",
    "src/skills/orient_needle.py": "Orient skill",
    "src/skills/insert_needle.py": "Insert skill",
    "src/skills/pull_suture.py": "Pull suture skill",
    "src/skills/tie_knot.py": "Tie knot skill",
    "src/skills/regrasp_needle.py": "Regrasp skill",
    "src/skills/stabilize_tissue.py": "Stabilize tissue skill",
    "src/skills/release_object.py": "Release object skill",
    "src/agent/planner.py": "Surgical planner",
    "src/agent/executor.py": "Skill executor",
    "src/agent/monitor.py": "Failure monitor",
    "src/control/teleop.py": "Teleoperation control",
    "src/control/autonomous.py": "Autonomous control",
    "src/control/latency.py": "Latency simulation",
    "src/control/__init__.py": "Control module init",
    "TECHNICAL_OVERVIEW.md": "Technical deep-dive for judges",
}

REQUIRED_OUTPUTS = {
    "outputs/arsax_demo.mp4": "Demo video",
    "outputs/arsax_trajectory.json": "Trajectory data",
    "outputs/arsax_report.json": "Self-audit report",
    "outputs/arsax_contact_timeline.json": "Contact timeline",
    "outputs/arsax_narration.srt": "Narration subtitles",
    "outputs/arsax_latency_comparison.json": "Latency ablation comparison",
}


def fail(message: str) -> int:
    print(f"[FAIL] {message}")
    return 1


def main() -> int:
    errors = 0

    # 1. Check registration.json
    reg_path = ROOT / "registration.json"
    if not reg_path.exists():
        return fail("registration.json not found.")
    registration = json.loads(reg_path.read_text(encoding="utf-8"))
    uuid = registration.get("uuid", "")
    if not UUID_RE.match(uuid):
        errors += 1
        print(f"[FAIL] registration.json UUID is invalid or missing: {uuid!r}")
    if "PASTE-" in registration.get("participant_name", ""):
        errors += 1
        print("[FAIL] registration.json still has placeholder participant_name.")

    # 2. Check all source files exist
    for rel_path, description in REQUIRED_ARTIFACTS.items():
        full = ROOT / rel_path
        if not full.exists():
            errors += 1
            print(f"[FAIL] Missing source: {rel_path} ({description})")
        elif full.stat().st_size == 0:
            errors += 1
            print(f"[FAIL] Empty source file: {rel_path}")

    # 3. Check output artifacts exist (optional — may not be generated yet)
    for rel_path, description in REQUIRED_OUTPUTS.items():
        full = ROOT / rel_path
        if full.exists() and full.stat().st_size > 0:
            print(f"[OK] Output artifact present: {rel_path}")
        else:
            print(f"[WARN] Output artifact not found (run video mode first): {rel_path}")

    # 4. Validate report if present
    report_path = ROOT / "outputs" / "arsax_report.json"
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if float(report.get("final_task_completion", 0.0)) < 0.5:
                errors += 1
                print(f"[FAIL] Report task completion too low: {report.get('final_task_completion')}")
            if report.get("registration_uuid") != uuid:
                errors += 1
                print("[FAIL] Report UUID does not match registration.json.")
            if len(report.get("rubric_alignment", {})) < 8:
                errors += 1
                print("[FAIL] Report must cover all 8 rubric alignment dimensions.")
            print(f"[OK] Report validated: completion={report.get('final_task_completion')}, "
                  f"conditions met={sum(1 for v in report.get('final_conditions', {}).values() if v)}")
        except (json.JSONDecodeError, KeyError) as exc:
            errors += 1
            print(f"[FAIL] Report JSON is malformed: {exc}")

    # 5. Validate trajectory if present
    traj_path = ROOT / "outputs" / "arsax_trajectory.json"
    if traj_path.exists():
        try:
            traj = json.loads(traj_path.read_text(encoding="utf-8"))
            samples = traj.get("trajectory_samples", [])
            if len(samples) < 10:
                errors += 1
                print(f"[FAIL] Trajectory has too few samples: {len(samples)}")
            # Check required fields in first sample
            if samples:
                required_fields = {"stage", "current_skill", "grip_strength", "needle_error_m",
                                   "task_completion", "wrist_force_n"}
                missing = required_fields - set(samples[0].keys())
                if missing:
                    errors += 1
                    print(f"[FAIL] Trajectory sample missing fields: {sorted(missing)}")
            print(f"[OK] Trajectory validated: {len(samples)} samples")
        except (json.JSONDecodeError, KeyError) as exc:
            errors += 1
            print(f"[FAIL] Trajectory JSON is malformed: {exc}")

    # 6. Validate contact timeline if present
    contact_path = ROOT / "outputs" / "arsax_contact_timeline.json"
    if contact_path.exists():
        try:
            contact = json.loads(contact_path.read_text(encoding="utf-8"))
            if contact.get("finger_order") != ["thumb", "index", "middle", "ring", "little"]:
                errors += 1
                print("[FAIL] Contact timeline must have correct finger order.")
            if int(contact.get("sample_count", 0)) < 10:
                errors += 1
                print(f"[FAIL] Contact timeline too few samples: {contact.get('sample_count')}")
            print(f"[OK] Contact timeline validated: {contact.get('sample_count')} samples")
        except (json.JSONDecodeError, KeyError) as exc:
            errors += 1
            print(f"[FAIL] Contact timeline JSON malformed: {exc}")

    # 7. Validate SRT if present
    srt_path = ROOT / "outputs" / "arsax_narration.srt"
    if srt_path.exists():
        srt_content = srt_path.read_text(encoding="utf-8")
        if "Stabilizing tissue" not in srt_content:
            errors += 1
            print("[FAIL] SRT missing expected narration content.")

    # Summary
    if errors == 0:
        print("\n[OK] ARSA-X submission package is internally consistent.")
        return 0
    else:
        print(f"\n[FAIL] {errors} issue(s) found. Fix before submitting PR.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
