from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from cubli_balancer.rescue import enable_magnetic_dock, rescue_control_step, rescue_controller
from cubli_balancer.sim import MODEL_PATH
from cubli_balancer.state import set_corner_balance_state


def smooth_story_angle(time_s: float) -> float:
    if time_s < 5.0:
        return 0.0
    if time_s < 15.0:
        progress = (time_s - 5.0) / 10.0
        return 30.0 * (0.5 - 0.5 * np.cos(np.pi * progress))
    if time_s < 24.0:
        return 30.0
    if time_s < 32.0:
        progress = (time_s - 24.0) / 8.0
        return 30.0 * (0.5 + 0.5 * np.cos(np.pi * progress))
    return 0.0


def phase(time_s: float) -> str:
    if time_s < 5.0:
        return "deploy + acquire beacon"
    if time_s < 15.0:
        return "climb unstable wreckage"
    if time_s < 24.0:
        return "reject aftershock + hold link"
    return "recover + upload telemetry"


def reset(model, data) -> None:
    set_corner_balance_state(mujoco, model, data, tilt_deg=0.5)
    data.mocap_pos[0] = np.array([0.0, 0.0, 0.052])
    enable_magnetic_dock(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Cubli rescue sensor mission.")
    parser.add_argument("--duration", type=float, default=120.0)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    reset(model, data)
    controller = rescue_controller()
    pending = {"push": 0.0, "reset": False, "replay": False, "toggle": False, "delta": 0.0}
    auto = True
    story_start = 0.0
    manual_angle = 0.0
    manual_target = 0.0
    link_samples = 0
    total_samples = 0

    def on_key(keycode: int) -> None:
        key = chr(keycode).upper() if 0 <= keycode < 256 else ""
        if key == "P":
            pending["push"] = 0.25
        elif key == "L":
            pending["push"] = 0.45
        elif key == "R":
            pending["reset"] = True
        elif key == "S":
            pending["replay"] = True
        elif key == "A":
            pending["toggle"] = True
        elif key == "X":
            pending["delta"] += 5.0
        elif key in ("Y", "Z"):
            pending["delta"] -= 5.0

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.22])
        viewer.cam.distance = 2.45
        viewer.cam.azimuth = 102
        viewer.cam.elevation = -6
        print("Cubli rescue sensor node is running.")
        print("P/L push | S replay | R reset | A auto/manual | X raise | Y/Z lower")

        while viewer.is_running() and data.time < args.duration:
            started = time.perf_counter()
            story_time = float(data.time - story_start)
            if auto:
                angle = smooth_story_angle(story_time)
            else:
                step = 8.0 * model.opt.timestep
                manual_angle += float(np.clip(manual_target - manual_angle, -step, step))
                angle = manual_angle

            sample = rescue_control_step(model, data, controller, angle)
            total_samples += 1
            link_samples += int(sample.pointing_error_deg < 5.0)
            uptime = 100.0 * link_samples / total_samples
            viewer.set_texts(
                [
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_100,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        "Rescue Controls",
                        "P/L push | S replay | R reset\nA auto/manual | X raise | Y/Z lower\nGoal: keep cyan sensor upright",
                    ),
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_100,
                        mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                        "Mission Telemetry",
                        f"phase: {phase(story_time) if auto else 'manual'}\n"
                        f"slope: {sample.platform_deg:4.1f} deg\n"
                        f"pointing: {sample.pointing_error_deg:4.2f} deg\n"
                        f"dock: {sample.dock_error_mm:4.2f} mm\n"
                        f"payload: {sample.payload_accel_g:4.2f} g\n"
                        f"link: {'LOCKED' if sample.pointing_error_deg < 5.0 else 'LOST'} ({uptime:.1f}%)",
                    ),
                ]
            )

            if pending["push"]:
                impulse = pending["push"]
                data.qvel[3:6] += np.array([impulse, -0.55 * impulse, 0.35 * impulse])
                pending["push"] = 0.0
            if pending["reset"] or pending["replay"]:
                reset(model, data)
                story_start = float(data.time)
                auto = True
                link_samples = 0
                total_samples = 0
                pending["reset"] = False
                pending["replay"] = False
            if pending["toggle"]:
                auto = not auto
                manual_angle = sample.platform_deg
                manual_target = manual_angle
                pending["toggle"] = False
            if pending["delta"]:
                if auto:
                    auto = False
                    manual_angle = sample.platform_deg
                    manual_target = manual_angle
                manual_target = float(np.clip(manual_target + pending["delta"], 0.0, 35.0))
                pending["delta"] = 0.0

            mujoco.mj_step(model, data)
            viewer.sync()
            remaining = model.opt.timestep - (time.perf_counter() - started)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
