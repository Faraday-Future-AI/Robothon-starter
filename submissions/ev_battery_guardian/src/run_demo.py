import argparse
import json
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCAL_DEPS = ROOT / ".runtime_deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

import mujoco
import numpy as np

from controller import Controller
from metrics import MetricsLogger, aggregate_rollouts
from randomize import apply_randomization, seed_everything
from render_video import VideoRenderer
from sensors import Sensors
from state_machine import StateMachine


def load_json(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def set_hot_visual(model, hot_cell_idx):
    hot_material = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "cell_hot")
    hot_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"cell_{hot_cell_idx}_geom")
    halo_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"cell_{hot_cell_idx}_halo")
    if min(hot_material, hot_geom, halo_geom) < 0:
        raise ValueError("Hot-cell visual contract is incomplete")
    model.geom_matid[hot_geom] = hot_material
    model.geom_rgba[halo_geom] = np.array([1.0, 0.10, 0.0, 0.78])


def build_snapshot(data, controller, sensors, state_machine, seed):
    qpos = controller.get_pos()
    finger_qpos = controller.get_gripper_qpos()
    tip = controller.get_tip_pos()
    hot_cell = sensors.cell_position(state_machine.hot_cell_idx)
    connector = sensors.connector_position()
    probe = sensors.probe_position()
    left, right = sensors.touch_forces()
    over_cell_idx, temperature = sensors.thermal_reading(state_machine.config["scan_xy_tolerance_m"])
    slot = np.asarray(state_machine.config["stations"]["connector_slot"], dtype=float)
    weld_active = bool(np.any(data.eq_active))
    return {
        "time": float(data.time),
        "state": state_machine.state,
        "seed": int(seed),
        "tip_x": float(tip[0]),
        "tip_y": float(tip[1]),
        "tip_z": float(tip[2]),
        "qpos_x": float(qpos[0]),
        "qpos_y": float(qpos[1]),
        "qpos_z": float(qpos[2]),
        "grip_cmd": float(controller.gripper_target),
        "finger_l_qpos": float(finger_qpos[0]),
        "finger_r_qpos": float(finger_qpos[1]),
        "hot_cell_x": float(hot_cell[0]),
        "hot_cell_y": float(hot_cell[1]),
        "hot_cell_z": float(hot_cell[2]),
        "connector_x": float(connector[0]),
        "connector_y": float(connector[1]),
        "connector_z": float(connector[2]),
        "latch_angle": sensors.latch_angle(),
        "button_depth": sensors.button_depth(),
        "touch_left_n": float(left),
        "touch_right_n": float(right),
        "grip_force_n": float(max(left, right)),
        "button_touch_n": sensors.button_touch(),
        "probe_x": float(probe[0]),
        "probe_y": float(probe[1]),
        "probe_z": float(probe[2]),
        "over_cell_idx": int(over_cell_idx),
        "read_temp_norm": float(temperature),
        "weld_active": int(weld_active),
        "seat_error_m": float(np.linalg.norm(connector[:2] - slot[:2])),
    }


def mirror_rollout_zero(log_dir, report):
    write_json(ROOT / "evaluation_report.json", report)
    write_json(ROOT / "logs" / "evaluation_report.json", report)
    shutil.copyfile(log_dir / "trajectory.csv", ROOT / "logs" / "trajectory.csv")
    shutil.copyfile(log_dir / "sensor_log.csv", ROOT / "logs" / "sensor_log.csv")


def run_rollout(rollout_index, seed, record, registration, task_config):
    print(f"\n=== Rollout {rollout_index} | seed {seed} ===")
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
    rng = seed_everything(seed)
    realized = apply_randomization(model, rng, ROOT / "configs" / "stress_tests.json")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    controller = Controller(model, data, ROOT / "configs" / "controller_config.json")
    sensors = Sensors(model, data, realized["temperatures_norm"])
    state_machine = StateMachine(
        model,
        data,
        controller,
        sensors,
        task_config,
        realized["hot_cell_idx"],
        on_hot_detected=lambda index: set_hot_visual(model, index),
    )
    log_dir = ROOT / "logs" / f"rollout_{rollout_index}"
    metrics = MetricsLogger(log_dir)
    renderer = VideoRenderer(model, data, ROOT / "media" / "demo.mp4") if record else None

    max_steps = int(90.0 / model.opt.timestep)
    done = False
    success = False
    try:
        for _ in range(max_steps):
            done, success = state_machine.update(data.time)
            controller.step(data.time)
            mujoco.mj_step(model, data)
            snapshot = build_snapshot(data, controller, sensors, state_machine, seed)
            metrics.log(snapshot)
            if renderer:
                renderer.render_step(snapshot, state_machine)
            if done:
                break
        if not done:
            state_machine.abort(data.time, "global 90 s simulation timeout")
    finally:
        if renderer:
            renderer.close()

    report = metrics.finalize(
        registration=registration,
        seed=seed,
        rollout_index=rollout_index,
        hot_cell_idx=state_machine.hot_cell_idx,
        detected_cell_idx=state_machine.detected_cell_idx,
        state_gates=state_machine.success_gates,
        gate_evidence=state_machine.gate_evidence,
        task_config=task_config,
        final_state=state_machine.state,
        fail_reason=state_machine.fail_reason,
        timestep=model.opt.timestep,
    )
    report["randomization"] = realized
    write_json(log_dir / "evaluation_report.json", report)
    print(
        f"Result: {'SUCCESS' if report['task_success'] else 'FAIL'} | "
        f"gates={sum(report['success_gates'].values())}/8 | "
        f"max_force={report['metrics']['max_force_n']:.3f} N | "
        f"duration={report['metrics']['duration_s']:.2f} s"
    )
    return report, log_dir


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="EV-Battery Guardian deterministic MuJoCo demo")
    parser.add_argument("--record", action="store_true", help="record rollout 0 to media/demo.mp4")
    parser.add_argument("--stress", action="store_true", help="run deterministic seeded stress rollouts")
    parser.add_argument("--num-rollouts", type=int, default=10, help="number of stress rollouts")
    parser.add_argument("--seed", type=int, default=42, help="base deterministic seed")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    registration = load_json("registration.json")
    task_config = load_json("configs/task_config.json")
    num_rollouts = args.num_rollouts if args.stress else 1
    if num_rollouts < 1:
        raise SystemExit("--num-rollouts must be at least 1")

    reports = []
    for rollout_index in range(num_rollouts):
        report, log_dir = run_rollout(
            rollout_index,
            args.seed + rollout_index,
            record=args.record and rollout_index == 0,
            registration=registration,
            task_config=task_config,
        )
        reports.append(report)
        if rollout_index == 0:
            mirror_rollout_zero(log_dir, report)

    summary = aggregate_rollouts(reports, args.seed, task_config["force_limit_n"])
    write_json(ROOT / "logs" / "rollout_summary.json", summary)
    print(
        f"\nAggregate: {summary['success_count']}/{summary['num_rollouts']} successful "
        f"({summary['success_rate'] * 100:.1f}%)"
    )
    return 0 if summary["success_count"] == summary["num_rollouts"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

