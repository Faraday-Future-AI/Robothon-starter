"""
Step 1 verification script.

Confirms the vendored Franka Emika Panda MJCF loads standalone in MuJoCo,
reads the REAL simulation timestep off the compiled model (never assumed),
derives the settling-window step count from it, steps the arm from its
built-in 'home' keyframe to check for numerical stability, and tests that
offscreen rendering works in this environment (needed later for the demo
video pipeline).
"""
import os
import sys

import numpy as np
import mujoco

SCENE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "vendor", "mujoco_menagerie",
    "franka_emika_panda", "scene.xml"
)
SETTLING_WINDOW_SECONDS = 1.5


def find_keyframe_id(model, name):
    for i in range(model.nkey):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i) == name:
            return i
    return None


def main():
    scene_path = os.path.abspath(SCENE_PATH)
    print(f"Loading model from: {scene_path}")
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    timestep = model.opt.timestep
    nq, nv, nu, nkey = model.nq, model.nv, model.nu, model.nkey
    print(f"timestep      = {timestep}")
    print(f"nq (coords)   = {nq}")
    print(f"nv (dof)      = {nv}")
    print(f"nu (actuators)= {nu}")
    print(f"nkey          = {nkey}")

    settling_steps = round(SETTLING_WINDOW_SECONDS / timestep)
    print(f"settling_steps = round({SETTLING_WINDOW_SECONDS} / {timestep}) = {settling_steps}")

    home_id = find_keyframe_id(model, "home")
    if home_id is not None:
        mujoco.mj_resetDataKeyframe(model, data, home_id)
        print(f"Reset to 'home' keyframe (id={home_id}).")
    else:
        mujoco.mj_resetData(model, data)
        print("WARNING: no 'home' keyframe found — reset to default zero pose instead.")

    ctrl0 = data.ctrl.copy()
    n_steps = 200
    for i in range(n_steps):
        data.ctrl[:] = ctrl0
        mujoco.mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            print(f"FAIL: non-finite qpos/qvel detected at step {i}")
            sys.exit(1)

    print(
        f"OK: stepped {n_steps} steps from 'home' with no NaN/Inf. "
        f"qpos range [{data.qpos.min():.4f}, {data.qpos.max():.4f}], "
        f"final joint7/gripper ctrl held at {ctrl0}"
    )

    render_path = os.path.join(os.path.dirname(__file__), "verify_render.png")
    try:
        renderer = mujoco.Renderer(model, height=480, width=640)
        renderer.update_scene(data)
        pixels = renderer.render()
        import imageio
        imageio.imwrite(render_path, pixels)
        print(f"OK: offscreen render succeeded -> {render_path}")
    except Exception as e:
        print(f"RENDER FAILED ({os.environ.get('MUJOCO_GL', 'unset')}): {type(e).__name__}: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
