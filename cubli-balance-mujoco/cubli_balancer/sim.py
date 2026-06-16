from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .controller import ReactionWheelController
from .state import set_corner_balance_state, target_alignment_error
from .story import (
    CONTACT_CORNER_BODY,
    STORY_EVENTS,
    apply_spin,
    apply_push,
    control_step,
    phase_for_time,
    platform_contact_anchor,
    lock_contact_corner,
    reset_story,
    rotation_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "assets" / "cubli.xml"


def _load_mujoco():
    try:
        import mujoco
        import mujoco.viewer
    except ImportError as exc:
        raise SystemExit(
            "MuJoCo is not installed in this Python environment.\n"
            "Install it with:\n\n"
            "  python -m pip install -r requirements.txt\n\n"
            "Then run:\n\n"
            "  python run_demo.py"
        ) from exc

    return mujoco


def run_demo(duration: float = 60.0, hold_open: bool = True, scripted: bool = True) -> None:
    mujoco = _load_mujoco()

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    reset_story(mujoco, model, data, tilt_deg=0.5)
    controller = ReactionWheelController()

    pending = {
        "push": 0.0,
        "reset": False,
        "tilt": False,
        "replay": False,
        "flat": False,
        "manual_delta": 0.0,
        "toggle_auto": False,
    }
    story_pushes = [event for event in STORY_EVENTS if event.push or event.spin]
    next_story_push = 0
    story_start_time = 0.0
    auto_story = scripted
    manual_platform_deg: float | None = None
    manual_target_deg = 0.0
    manual_rate_deg_s = 8.0
    last_manual_push_time = -10.0
    push_cooldown = 1.5
    cubli_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cubli")

    def on_key(keycode: int) -> None:
        key = chr(keycode).upper() if 0 <= keycode < 256 else ""
        if key == "P":
            pending["push"] = 4.0
        elif key == "L":
            pending["push"] = 7.0
        elif key == "T":
            pending["tilt"] = True
        elif key == "R":
            pending["reset"] = True
        elif key == "S":
            pending["replay"] = True
        elif key == "F":
            pending["flat"] = True
        elif key == "X":
            pending["manual_delta"] += 5.0
        elif key in ("Y", "Z"):
            pending["manual_delta"] -= 5.0
        elif key == "A":
            pending["toggle_auto"] = True

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.16])
        viewer.cam.distance = 2.15
        viewer.cam.azimuth = 92
        viewer.cam.elevation = -7
        print("MuJoCo viewer is running.")
        print("Controls:")
        print("  P/L = push / large push")
        print("  S = replay platform-lift story")
        print("  R = reset cube and replay story")
        print("  T = reset with visible tilt")
        print("  F = flat platform and pause story")
        print("  X/Y/Z = smoothly raise/lower platform target by 5 deg")
        print("  A = toggle automatic platform story")
        print("Story: near corner balance -> platform lift -> recovery on slope.")
        print("Close the viewer window when you are done.")
        print(f"Phase: {phase_for_time(0.0)}")
        last_phase = phase_for_time(0.0)

        while viewer.is_running() and data.time < duration:
            step_started = time.perf_counter()
            story_time = data.time - story_start_time
            sample = control_step(
                mujoco,
                model,
                data,
                controller,
                story_time=story_time,
                manual_platform_deg=manual_platform_deg,
            )
            current_phase = sample.phase
            if current_phase != last_phase:
                print(f"Phase: {current_phase}")
                last_phase = current_phase

            cube_rotation = rotation_matrix(mujoco, data.qpos[3:7])
            contact_world = data.qpos[0:3] + cube_rotation @ CONTACT_CORNER_BODY
            contact_drift = float(np.linalg.norm(contact_world - platform_contact_anchor(data, sample.platform_deg)))
            viewer.set_texts(
                [
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_100,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        "Controls",
                        "X raise 5deg | Y/Z lower 5deg\n"
                        "F flat | S replay | R reset\n"
                        "P push | L large push | A auto on/off\n"
                        "Goal: wheel momentum stabilizes attitude",
                    ),
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_100,
                        mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                        "Physics State",
                        f"phase: {sample.phase}\n"
                        f"platform: {sample.platform_deg:4.1f} deg\n"
                        f"corner error: {sample.error_deg:4.2f} deg\n"
                        f"contact drift: {contact_drift * 1000:4.1f} mm\n"
                        f"wheel momentum: {sample.wheel_momentum:5.3f}\n"
                        "contact: no-slip high-friction point",
                    ),
                ]
            )

            if pending["toggle_auto"]:
                auto_story = not auto_story
                if auto_story:
                    story_start_time = data.time
                    manual_platform_deg = None
                    manual_target_deg = 0.0
                    next_story_push = 0
                    print("Automatic platform story ON.")
                else:
                    manual_platform_deg = sample.platform_deg
                    manual_target_deg = sample.platform_deg
                    print(f"Automatic platform story OFF at {manual_platform_deg:.1f} deg.")
                pending["toggle_auto"] = False

            if pending["reset"]:
                reset_story(mujoco, model, data, tilt_deg=2.0)
                story_start_time = data.time
                manual_platform_deg = None
                manual_target_deg = 0.0
                auto_story = True
                next_story_push = 0
                pending["reset"] = False
                print("Reset cube and replay platform-lift story.")

            if pending["tilt"]:
                reset_story(mujoco, model, data, tilt_deg=10.0)
                story_start_time = data.time
                manual_platform_deg = None
                manual_target_deg = 0.0
                auto_story = True
                next_story_push = 0
                pending["tilt"] = False
                print("Reset with a visible 10-degree tilt and replay story.")

            if pending["replay"]:
                story_start_time = data.time
                manual_platform_deg = None
                manual_target_deg = 0.0
                auto_story = True
                next_story_push = 0
                pending["replay"] = False
                print("Replay platform-lift story.")

            if pending["flat"]:
                manual_platform_deg = sample.platform_deg if manual_platform_deg is None else manual_platform_deg
                manual_target_deg = 0.0
                auto_story = False
                pending["flat"] = False
                print("Manual platform target: flat 0 deg.")

            if pending["manual_delta"]:
                current_angle = sample.platform_deg if manual_platform_deg is None else manual_platform_deg
                manual_platform_deg = current_angle
                manual_target_deg = float(np.clip(manual_target_deg + pending["manual_delta"], 0.0, 35.0))
                auto_story = False
                print(f"Manual platform target: {manual_target_deg:.1f} deg.")
                pending["manual_delta"] = 0.0

            if manual_platform_deg is not None:
                max_step = manual_rate_deg_s * model.opt.timestep
                delta = float(np.clip(manual_target_deg - manual_platform_deg, -max_step, max_step))
                manual_platform_deg += delta

            if pending["push"]:
                alignment_error = sample.error_deg
                body_rate_norm = float(np.linalg.norm(data.qvel[3:6]))
                recovered = alignment_error < 4.0 and body_rate_norm < 1.2 and data.qpos[2] > 0.28
                cooldown_ready = data.time - last_manual_push_time >= push_cooldown

                if recovered and cooldown_ready:
                    apply_push(data, pending["push"])
                    last_manual_push_time = data.time
                    print(f"Manual push applied: {pending['push']:.1f} rad/s")
                else:
                    print(
                        "Push ignored: not recovered yet "
                        f"(error={alignment_error:.1f} deg, rate={body_rate_norm:.1f} rad/s)."
                    )
                pending["push"] = 0.0

            if auto_story and next_story_push < len(story_pushes):
                event = story_pushes[next_story_push]
                if story_time >= event.time:
                    if event.push:
                        apply_push(data, event.push)
                    if event.spin:
                        apply_spin(data, event.spin)
                    print(
                        f"Story disturbance at {story_time:.1f}s: "
                        f"push={event.push:.2f}, spin={event.spin:.2f}"
                    )
                    next_story_push += 1

            if (
                abs(data.qpos[0]) > 1.5
                or abs(data.qpos[1]) > 1.5
                or data.qpos[2] < 0.16
                or sample.error_deg > 35.0
            ):
                reset_story(mujoco, model, data, tilt_deg=8.0)
                print("Safety reset: cube moved too far or fell.")

            mujoco.mj_step(model, data)
            cube_rotation = rotation_matrix(mujoco, data.qpos[3:7])
            lock_contact_corner(mujoco, model, data, cube_rotation, sample.platform_deg)
            viewer.sync()

            sleep_for = model.opt.timestep - (time.perf_counter() - step_started)
            if sleep_for > 0:
                time.sleep(sleep_for)

        while hold_open and viewer.is_running():
            viewer.sync()
            time.sleep(0.05)
