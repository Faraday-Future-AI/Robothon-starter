from __future__ import annotations

import argparse

import mujoco
import numpy as np

from cubli_balancer.rescue import RescueConfig, enable_magnetic_dock, rescue_control_step, rescue_controller
from cubli_balancer.sim import MODEL_PATH
from cubli_balancer.state import set_corner_balance_state


def platform_schedule(time_s: float, max_deg: float = 30.0) -> float:
    if time_s < 1.0:
        return 0.0
    if time_s < 5.0:
        return max_deg * (time_s - 1.0) / 4.0
    return max_deg


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the magnetic-dock rescue controller.")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--max-deg", type=float, default=30.0)
    parser.add_argument("--push", type=float, default=0.35)
    parser.add_argument("--tilt-gain", type=float, default=300.0)
    parser.add_argument("--rate-gain", type=float, default=0.0)
    parser.add_argument("--wheel-damping", type=float, default=0.0)
    parser.add_argument("--reaction-sign", type=float, default=1.0)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    set_corner_balance_state(mujoco, model, data, tilt_deg=0.5)
    data.mocap_pos[0] = np.array([0.0, 0.0, 0.052])
    enable_magnetic_dock(model, data)
    controller = rescue_controller(
        RescueConfig(
            tilt_gain=args.tilt_gain,
            rate_gain=args.rate_gain,
            wheel_damping=args.wheel_damping,
            reaction_sign=args.reaction_sign,
        )
    )

    max_error = 0.0
    max_dock_error = 0.0
    sample = None
    for step in range(int(args.duration / model.opt.timestep)):
        angle = platform_schedule(float(data.time), args.max_deg)
        sample = rescue_control_step(model, data, controller, angle)
        max_error = max(max_error, sample.pointing_error_deg)
        max_dock_error = max(max_dock_error, sample.dock_error_mm)
        if step == int(2.5 / model.opt.timestep):
            data.qvel[3:6] += np.array([args.push, -0.57 * args.push, 0.43 * args.push])
        mujoco.mj_step(model, data)

    assert sample is not None
    print(f"final_error_deg={sample.pointing_error_deg:.3f}")
    print(f"max_error_deg={max_error:.3f}")
    print(f"max_dock_error_mm={max_dock_error:.3f}")
    print(f"wheel_momentum={sample.wheel_momentum:.3f}")


if __name__ == "__main__":
    main()
