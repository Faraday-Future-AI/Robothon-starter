from __future__ import annotations

import time

import mujoco
import mujoco.viewer

from run import contact_metrics, control_baseline, control_closed_loop, load_model, set_initial_state, write_scene


def main() -> int:
    write_scene()
    model, names = load_model()
    data = mujoco.MjData(model)
    set_initial_state(model, data, names, seed=0)
    mode = {"name": "closed_loop"}
    state = {"phase": "approach", "clock": 0}

    def key_callback(keycode: int) -> None:
        if keycode == ord(" "):
            set_initial_state(model, data, names, seed=0)
            state["phase"] = "approach"
            state["clock"] = 0
        elif keycode == ord("1"):
            mode["name"] = "closed_loop"
        elif keycode == ord("2"):
            mode["name"] = "baseline"
        elif keycode == ord("0"):
            mode["name"] = "hold"

    print("Teleop presets: 1=closed-loop, 2=baseline, 0=hold, space=reset")
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        step = 0
        while viewer.is_running():
            normal, _, margin, _, _ = contact_metrics(model, data)
            if mode["name"] == "closed_loop":
                phase, clock, _ = control_closed_loop(
                    model, data, names, str(state["phase"]), int(state["clock"]), normal, margin
                )
                state["phase"] = phase
                state["clock"] = clock
            elif mode["name"] == "baseline":
                control_baseline(data, names, step)
            mujoco.mj_step(model, data)
            viewer.sync()
            step += 1
            time.sleep(float(model.opt.timestep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
