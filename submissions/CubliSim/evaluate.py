from __future__ import annotations

import argparse
from dataclasses import dataclass

import mujoco
import numpy as np

from cubli_balancer.controller import ReactionWheelController, estimate_tilt_axis
from cubli_balancer.sim import MODEL_PATH
from cubli_balancer.state import CORNER_AXIS_BODY, set_corner_balance_state, target_alignment_error


@dataclass
class TrialResult:
    push: float
    final_error_deg: float
    max_error_deg: float
    final_height_m: float
    recovered: bool


def run_trial(push: float, duration: float, tilt_deg: float) -> TrialResult:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    set_corner_balance_state(mujoco, model, data, tilt_deg=tilt_deg)
    controller = ReactionWheelController()

    max_error = 0.0
    final_error = tilt_deg
    push_step = int(0.4 * duration / model.opt.timestep)

    for step in range(int(duration / model.opt.timestep)):
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
        rotation = rotation.reshape(3, 3)

        final_error = target_alignment_error(rotation)
        max_error = max(max_error, final_error)

        tilt_axis_world = estimate_tilt_axis(rotation, CORNER_AXIS_BODY)
        tilt_axis_body = rotation.T @ tilt_axis_world
        body_rate = rotation.T @ data.qvel[3:6].copy()
        wheel_rate = data.qvel[6:9].copy()
        data.ctrl[:] = controller.torque(tilt_axis_body, body_rate, wheel_rate)

        if step == push_step:
            data.qvel[3:6] += np.array([push, -0.5 * push, 0.0])

        mujoco.mj_step(model, data)

    recovered = final_error < 1.0 and data.qpos[2] > 0.28
    return TrialResult(push, final_error, max_error, float(data.qpos[2]), recovered)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Cubli corner-balance recovery.")
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--tilt-deg", type=float, default=2.0)
    parser.add_argument("--pushes", type=float, nargs="*", default=[0.0, 0.05, 0.1, 0.2, 0.3])
    args = parser.parse_args()

    print("push_rad_s,final_error_deg,max_error_deg,final_height_m,recovered")
    for push in args.pushes:
        result = run_trial(push=push, duration=args.duration, tilt_deg=args.tilt_deg)
        print(
            f"{result.push:.3f},"
            f"{result.final_error_deg:.3f},"
            f"{result.max_error_deg:.3f},"
            f"{result.final_height_m:.3f},"
            f"{result.recovered}"
        )


if __name__ == "__main__":
    main()
