import numpy as np
import mujoco

from cubli_balancer.controller import ReactionWheelController, estimate_tilt_axis
from cubli_balancer.sim import MODEL_PATH
from cubli_balancer.state import CORNER_AXIS_BODY, set_corner_balance_state, target_alignment_error


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    set_corner_balance_state(mujoco, model, data, tilt_deg=2.0)
    controller = ReactionWheelController()

    max_error = 0.0

    for step in range(3000):
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
        rotation = rotation.reshape(3, 3)

        tilt_axis_world = estimate_tilt_axis(rotation, CORNER_AXIS_BODY)
        tilt_axis_body = rotation.T @ tilt_axis_world
        body_rate = rotation.T @ data.qvel[3:6].copy()
        wheel_rate = data.qvel[6:9].copy()
        data.ctrl[:] = controller.torque(tilt_axis_body, body_rate, wheel_rate)

        if step == 1200:
            data.qvel[3:6] += np.array([0.2, -0.1, 0.0])

        mujoco.mj_step(model, data)
        max_error = max(max_error, target_alignment_error(rotation))

    print(f"Simulated {data.time:.3f}s")
    print(f"Final cube height: {data.qpos[2]:.3f} m")
    print(f"Final corner alignment error: {target_alignment_error(rotation):.2f} deg")
    print(f"Max corner alignment error: {max_error:.2f} deg")
    print(f"Final wheel rates: {data.qvel[6:9]}")


if __name__ == "__main__":
    main()
