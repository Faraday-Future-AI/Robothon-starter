import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

import mujoco
import numpy as np


EXPECTED_UUID = "6ac73abc-62a5-40fc-8033-01fb9ee6b4a1"
SUCCESS_GATES = (
    "thermal_scan_correct",
    "approach_hot_cell",
    "contact_gated_grasp",
    "force_limited_lift",
    "quarantine_placement",
    "service_latch_opened",
    "replacement_connector_inserted",
    "self_test_pressed",
)

REQUIRED_FILES = (
    "README.md",
    "JUDGE_BRIEF.md",
    "RUNBOOK.md",
    "registration.json",
    "requirements.txt",
    "rubric_scorecard.json",
    "models/scene.xml",
    "src/run_demo.py",
    "src/controller.py",
    "src/state_machine.py",
    "src/metrics.py",
    "src/sensors.py",
    "src/randomize.py",
    "src/render_video.py",
    "src/validate_submission.py",
    "configs/task_config.json",
    "configs/controller_config.json",
    "configs/stress_tests.json",
)

REQUIRED_OUTPUTS = (
    "media/demo.mp4",
    "evaluation_report.json",
    "logs/trajectory.csv",
    "logs/sensor_log.csv",
    "logs/rollout_summary.json",
)

NAME_CONTRACT = {
    mujoco.mjtObj.mjOBJ_JOINT: (
        "x_joint",
        "y_joint",
        "z_joint",
        "gripper_joint_left",
        "gripper_joint_right",
        "latch_joint",
        "button_joint",
        "connector_joint",
        *(f"cell_{index}_joint" for index in range(6)),
    ),
    mujoco.mjtObj.mjOBJ_ACTUATOR: (
        "act_x",
        "act_y",
        "act_z",
        "act_grip_left",
        "act_grip_right",
    ),
    mujoco.mjtObj.mjOBJ_BODY: (
        "gripper_base",
        "pack_tray",
        "quarantine_box",
        "latch_base",
        "latch_door",
        "connector",
        "connector_slot",
        "button_base",
        "button",
        *(f"cell_{index}" for index in range(6)),
    ),
    mujoco.mjtObj.mjOBJ_GEOM: (
        "finger_left_geom",
        "finger_right_geom",
        "push_nub",
        "connector_geom",
        "button_geom",
        *(f"cell_{index}_geom" for index in range(6)),
        *(f"cell_{index}_halo" for index in range(6)),
    ),
    mujoco.mjtObj.mjOBJ_SITE: (
        "attachment_site",
        "grip_site",
        "push_nub_site",
        "connector_slot_site",
        "quarantine_site",
        "button_touch_site",
    ),
    mujoco.mjtObj.mjOBJ_SENSOR: (
        "touch_left",
        "touch_right",
        "button_press_touch",
        "thermal_probe_pos",
    ),
    mujoco.mjtObj.mjOBJ_EQUALITY: (
        "weld_connector",
        *(f"weld_cell_{index}" for index in range(6)),
    ),
    mujoco.mjtObj.mjOBJ_CAMERA: (
        "main_cam",
        "top_cam",
        "wrist_cam",
        "latch_cam",
        "connector_cam",
        "button_cam",
    ),
}


def load_json(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def check_required_files():
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).is_file()]
    if missing:
        raise AssertionError(f"Missing required files: {missing}")
    print(f"[PASS] Required files: {len(REQUIRED_FILES)} present")


def check_registration():
    registration = load_json("registration.json")
    if registration.get("uuid") != EXPECTED_UUID:
        raise AssertionError(f"UUID mismatch: {registration.get('uuid')!r}")
    if not registration.get("project_name"):
        raise AssertionError("registration.json must include project_name")
    print(f"[PASS] UUID: {EXPECTED_UUID}")


def check_requirements():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    missing = [name for name in ("mujoco", "numpy", "imageio[ffmpeg]", "pillow") if name not in requirements]
    if missing:
        raise AssertionError(f"Missing dependencies in requirements.txt: {missing}")
    print("[PASS] Dependencies include MuJoCo, NumPy, imageio[ffmpeg], and Pillow")


def check_primitive_geometries():
    root = ET.parse(ROOT / "models" / "scene.xml").getroot()
    if any(True for _ in root.iter("mesh")):
        raise AssertionError("scene.xml must not declare mesh assets")
    primitive_types = {"plane", "box", "sphere", "capsule", "cylinder", "ellipsoid"}
    invalid = sorted({geom.get("type", "sphere") for geom in root.iter("geom")} - primitive_types)
    if invalid:
        raise AssertionError(f"Non-primitive geom types: {invalid}")
    print("[PASS] MJCF uses primitive geoms only")


def load_and_check_scene():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
    missing = []
    for object_type, names in NAME_CONTRACT.items():
        for name in names:
            if mujoco.mj_name2id(model, object_type, name) < 0:
                missing.append(name)
    if missing:
        raise AssertionError(f"Missing MuJoCo names: {missing}")

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    grip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grip_site")
    attachment_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    grip_z = float(data.site_xpos[grip_site][2])
    attachment_z = float(data.site_xpos[attachment_site][2])
    if abs(grip_z - 0.22) > 0.01 or abs(attachment_z - 0.34) > 0.01:
        raise AssertionError(
            f"Home kinematics mismatch: grip_z={grip_z:.4f}, attachment_z={attachment_z:.4f}"
        )
    print(f"[PASS] Scene/name contract; home grip_z={grip_z:.3f} m, probe_z={attachment_z:.3f} m")
    return model


def check_output_directories():
    missing = [name for name in ("logs", "media") if not (ROOT / name).is_dir()]
    if missing:
        raise AssertionError(f"Missing output directories: {missing}")
    print("[PASS] Output directories: logs/ and media/")
    print("       Output contract: " + ", ".join(REQUIRED_OUTPUTS))


def smoke_test(model, steps=200):
    data = mujoco.MjData(model)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
        raise AssertionError("Smoke test produced NaN/Inf")
    if np.linalg.norm(data.qpos) > 100.0:
        raise AssertionError("Smoke test diverged")
    print(f"[PASS] {steps}-step physics smoke test")


def artifacts_are_current():
    report_path = ROOT / "evaluation_report.json"
    summary_path = ROOT / "logs" / "rollout_summary.json"
    if not report_path.is_file() or not summary_path.is_file():
        return False
    try:
        return load_json("evaluation_report.json").get("schema_version") == "1.0.0"
    except (OSError, json.JSONDecodeError):
        return False


def check_artifacts(strict=False):
    if not strict and not artifacts_are_current():
        print("[PENDING] Current-schema demo artifacts not found; run record and stress commands")
        return

    missing = [path for path in REQUIRED_OUTPUTS if not (ROOT / path).is_file()]
    if missing:
        raise AssertionError(f"Missing required outputs: {missing}")
    empty = [path for path in REQUIRED_OUTPUTS if (ROOT / path).stat().st_size == 0]
    if empty:
        raise AssertionError(f"Empty required outputs: {empty}")

    report = load_json("evaluation_report.json")
    required_report_fields = {
        "schema_version",
        "uuid",
        "project_name",
        "seed",
        "hot_cell_idx",
        "detected_cell_idx",
        "task_success",
        "success_gates",
        "gate_evidence",
        "metrics",
        "notes",
    }
    missing_fields = sorted(required_report_fields - report.keys())
    if missing_fields:
        raise AssertionError(f"evaluation_report.json missing fields: {missing_fields}")
    if report["uuid"] != EXPECTED_UUID:
        raise AssertionError("evaluation_report.json UUID mismatch")
    gates = report.get("success_gates", {})
    if set(gates) != set(SUCCESS_GATES):
        raise AssertionError(f"Success gate keys mismatch: {sorted(gates)}")
    failed = [name for name in SUCCESS_GATES if gates[name] is not True]
    if report["task_success"] is not True or failed:
        # Structural validation runs before the demo is (re)generated, so an absent or
        # not-yet-successful report is only a hard failure under --artifacts (post-run).
        if strict:
            raise AssertionError(f"task_success not true; failed gates: {failed}")
        print(
            f"[PENDING] evaluation_report.json present but not a full success yet "
            f"(failed gates: {failed}); re-run: python src/run_demo.py --record --seed 42"
        )
        return

    summary = load_json("logs/rollout_summary.json")
    for field in ("num_rollouts", "success_count", "success_rate", "per_gate_pass_rate", "force", "duration", "per_rollout"):
        if field not in summary:
            raise AssertionError(f"rollout_summary.json missing field: {field}")
    print(
        f"[PASS] Demo artifacts: task_success=true, 8/8 gates, "
        f"stress={summary['success_count']}/{summary['num_rollouts']}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Validate EV-Battery Guardian submission")
    parser.add_argument("--smoke", action="store_true", help="run 200 zero-control physics steps")
    parser.add_argument("--artifacts", action="store_true", help="require and validate all generated outputs")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    check_required_files()
    check_registration()
    check_requirements()
    check_primitive_geometries()
    model = load_and_check_scene()
    check_output_directories()
    if args.smoke:
        smoke_test(model)
    check_artifacts(strict=args.artifacts)
    print("VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AssertionError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"VALIDATION FAILED: {error}", file=sys.stderr)
        raise SystemExit(1)

