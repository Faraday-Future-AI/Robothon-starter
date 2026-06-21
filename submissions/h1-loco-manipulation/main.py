#!/usr/bin/env python3
"""
main.py — H1 Humanoid Loco-Manipulation Simulator
Robothon 2026 · Idea 1: Navigate → Open Door → Grasp → Carry → Place

Usage:
  python main.py                # scripted demo (auto-runs FSM)
  python main.py --teleop       # keyboard teleoperation
  python main.py --trials N     # run N scripted trials, print metrics table

Controls (teleop mode):
  W/S       forward / backward
  A/D       turn left / right
  Q/E       strafe left / right
  I/K/J/L   right arm pitch / yaw
  R         reset episode
  Space     toggle demo mode
  ESC       quit
"""
import argparse
import sys
import time
import json
import pathlib
import numpy as np
import mujoco
import mujoco.viewer

from loco_control import STAND_POSE, N_ACT, ACTUATOR
from task_env import TaskEnv

SCENE_XML = pathlib.Path(__file__).parent / "assets" / "scene.xml"


# ── Keyboard state (for viewer key callbacks) ────────────────────────────────
_keys: dict[int, bool] = {}

def _key_cb(key: int, action: int):
    _keys[key] = (action != 0)  # action 0 = release


def _teleop_ctrl(base: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Read keyboard state → velocity commands and arm delta."""
    from mujoco.viewer import KEY_W, KEY_S, KEY_A, KEY_D, KEY_Q, KEY_E
    vx   = (_keys.get(ord('W'), False) - _keys.get(ord('S'), False)) * 1.0
    turn = (_keys.get(ord('A'), False) - _keys.get(ord('D'), False)) * 0.8
    vy   = (_keys.get(ord('Q'), False) - _keys.get(ord('E'), False)) * 0.5
    # Arm nudges
    d_sp = (_keys.get(ord('I'), False) - _keys.get(ord('K'), False)) * 0.02
    d_sy = (_keys.get(ord('J'), False) - _keys.get(ord('L'), False)) * 0.02
    base[ACTUATOR["right_shoulder_pitch"]] = np.clip(
        base[ACTUATOR["right_shoulder_pitch"]] + d_sp, -3.14, 3.14)
    base[ACTUATOR["right_shoulder_yaw"]] = np.clip(
        base[ACTUATOR["right_shoulder_yaw"]] + d_sy, -1.57, 1.57)
    return base, float(vx), float(vy), float(turn)


# ── Main simulation loop ─────────────────────────────────────────────────────

def run(teleop: bool = False, n_trials: int = 1, render: bool = True):
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data  = mujoco.MjData(model)
    env   = TaskEnv(model, data)

    all_metrics: list[dict] = []
    _arm_ctrl   = STAND_POSE.copy()  # persistent teleop arm state
    _demo_mode  = [not teleop]        # mutable flag for space-toggle

    def _run_trial(trial_idx: int, viewer=None):
        nonlocal _arm_ctrl
        env.reset()
        _arm_ctrl = STAND_POSE.copy()
        step = 0
        dt   = model.opt.timestep

        while not env.done:
            step += 1

            if teleop and not _demo_mode[0]:
                _arm_ctrl, vx, vy, turn = _teleop_ctrl(_arm_ctrl)
                from loco_control import WalkingController
                # Use env's walking controller with teleop commands
                loco_ctrl = env.walk.step(dt, vx=vx, vy=vy, turn=turn)
                # Merge: locomotion for legs, teleop for arms
                ctrl = loco_ctrl.copy()
                ctrl[ACTUATOR["right_shoulder_pitch"]] = _arm_ctrl[ACTUATOR["right_shoulder_pitch"]]
                ctrl[ACTUATOR["right_shoulder_yaw"]]   = _arm_ctrl[ACTUATOR["right_shoulder_yaw"]]
                ctrl = env.bal.correct(ctrl, __import__('loco_control').get_pelvis_euler(data))
            else:
                ctrl = env.step(dt)

            # Apply grasp kinematics if holding bottle
            env.apply_grasp_kinematics()

            data.ctrl[:] = ctrl
            mujoco.mj_step(model, data)

            if viewer is not None:
                viewer.sync()

            # Timeout safety
            if step > 40_000:
                break

        m = env.summary()
        m["trial"] = trial_idx
        all_metrics.append(m)
        return m

    if render:
        with mujoco.viewer.launch_passive(
            model, data,
            key_callback=_key_cb,
            show_left_ui=False,
        ) as viewer:
            viewer.cam.distance = 4.5
            viewer.cam.elevation = -20
            viewer.cam.azimuth   = 160

            for i in range(n_trials):
                print(f"\n▶ Trial {i+1}/{n_trials}  state={env.state}")
                m = _run_trial(i + 1, viewer)
                _print_metrics(m)
                if n_trials > 1 and i < n_trials - 1:
                    time.sleep(1.0)
    else:
        for i in range(n_trials):
            m = _run_trial(i + 1)
            _print_metrics(m)

    if n_trials > 1:
        _print_aggregate(all_metrics)

    return all_metrics


def _print_metrics(m: dict):
    print(
        f"  Trial {m['trial']:>2} | "
        f"state={m['final_state']:<10} | "
        f"door={'✓' if m['door_opened'] else '✗'} | "
        f"grasp={'✓' if m['grasp_success'] else '✗'} | "
        f"place={'✓' if m['place_success'] else '✗'} | "
        f"time={m.get('total_time_s', 0):.1f}s | "
        f"falls={m.get('fall_count', 0)}"
    )


def _print_aggregate(metrics: list[dict]):
    n = len(metrics)
    print(f"\n{'─'*60}")
    print(f"  Aggregate over {n} trials:")
    print(f"    Door open rate  : {sum(m['door_opened']  for m in metrics)/n*100:.0f}%")
    print(f"    Grasp rate      : {sum(m['grasp_success'] for m in metrics)/n*100:.0f}%")
    print(f"    Place rate      : {sum(m['place_success'] for m in metrics)/n*100:.0f}%")
    times = [m.get('total_time_s', 0) for m in metrics]
    print(f"    Avg time        : {np.mean(times):.1f}s  (σ={np.std(times):.1f}s)")
    print(f"    Avg falls/trial : {np.mean([m.get('fall_count',0) for m in metrics]):.1f}")
    print(f"{'─'*60}")
    # Write JSON metrics
    out = pathlib.Path("metrics.json")
    out.write_text(json.dumps({"trials": metrics,
                               "summary": {
                                   "n": n,
                                   "door_rate":  sum(m['door_opened'] for m in metrics)/n,
                                   "grasp_rate": sum(m['grasp_success'] for m in metrics)/n,
                                   "place_rate": sum(m['place_success'] for m in metrics)/n,
                                   "mean_time":  float(np.mean(times)),
                               }}, indent=2))
    print(f"  Metrics saved → {out.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="H1 Humanoid Loco-Manipulation")
    ap.add_argument("--teleop",  action="store_true", help="Keyboard teleoperation mode")
    ap.add_argument("--trials",  type=int, default=1,  help="Number of scripted trials")
    ap.add_argument("--no-render", action="store_true", help="Headless (no viewer)")
    args = ap.parse_args()

    run(
        teleop=args.teleop,
        n_trials=args.trials,
        render=not args.no_render,
    )
