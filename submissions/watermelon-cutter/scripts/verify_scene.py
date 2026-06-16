#!/usr/bin/env python3
"""
Phase 1 verification: load scene.xml, reset to 'home' keyframe, confirm
the blade does NOT overlap the watermelon, and run a static hold test
to confirm the watermelon stays stable.

Usage:
    python scripts/verify_scene.py             # headless
    python scripts/verify_scene.py --viewer    # open interactive viewer
"""
import argparse
import os
import sys

import mujoco
import numpy as np

SCENE_PATH = os.path.join(os.path.dirname(__file__), '..', 'assets', 'scene.xml')


def print_model_info(model: mujoco.MjModel) -> None:
    print("Model info:")
    print(f"  bodies   : {model.nbody}")
    print(f"  joints   : {model.njnt}")
    print(f"  geoms    : {model.ngeom}")
    print(f"  actuators: {model.nu}")
    print(f"  qpos dim : {model.nq}")
    body_names = [model.body(i).name for i in range(model.nbody)]
    print(f"  bodies   : {body_names}")


def check_initial_pose(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """
    Confirm blade and watermelon are not in contact at t=0.
    Runs mj_forward (no step) and inspects contacts.
    Returns True if no blade-watermelon contact found.
    """
    mujoco.mj_forward(model, data)

    blade_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'blade_geom')
    wm_id     = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'wm_whole')
    blade_bdy = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'blade')
    wm_bdy    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'watermelon')

    blade_pos = data.xpos[blade_bdy]
    wm_pos    = data.xpos[wm_bdy]
    dist      = np.linalg.norm(blade_pos - wm_pos)

    print(f"\nInitial pose check (after resetting to 'home' keyframe):")
    print(f"  blade world pos   : {blade_pos.round(4)}")
    print(f"  watermelon pos    : {wm_pos.round(4)}")
    print(f"  blade-wm distance : {dist:.4f} m  (watermelon radius ~0.09-0.12 m)")

    # Check active contacts for blade-wm pair
    n_blade_wm_contacts = 0
    for i in range(data.ncon):
        c = data.contact[i]
        pair = {c.geom1, c.geom2}
        if blade_id in pair and wm_id in pair:
            n_blade_wm_contacts += 1

    print(f"  blade↔watermelon contacts at t=0: {n_blade_wm_contacts}")
    ok = (n_blade_wm_contacts == 0) and (dist > 0.15)
    print(f"  overlap-free: {'YES ✓' if ok else 'NO ✗'}")
    return ok


def run_static_hold(model: mujoco.MjModel, data: mujoco.MjData,
                    n_steps: int = 500) -> bool:
    """
    Hold the arm at home angle via actuator, run n_steps, check watermelon
    position hasn't drifted (should stay at ~(0, 0.28, 0.64)).
    Returns True if watermelon stayed within tolerance.
    """
    # j_swing home angle in radians
    home_angle = data.qpos[model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'j_swing')]]
    data.ctrl[0] = home_angle  # hold arm in place

    mujoco.mj_forward(model, data)  # populate xpos before reading start position
    wm_start = data.xpos[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'watermelon')].copy()

    dt = model.opt.timestep
    print(f"\nStatic hold test ({n_steps} steps = {n_steps*dt:.2f}s), arm held at "
          f"{np.degrees(home_angle):.1f}°:")

    for _ in range(n_steps):
        mujoco.mj_step(model, data)

    wm_end = data.xpos[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'watermelon')]
    drift = np.linalg.norm(wm_end - wm_start)

    print(f"  watermelon start : {wm_start.round(4)}")
    print(f"  watermelon end   : {wm_end.round(4)}")
    print(f"  drift            : {drift:.4f} m")

    # < 30 mm is fine: small drift is normal gravity-settling on the table surface.
    # A value > 30 mm would indicate an unexpected collision force.
    ok = drift < 0.030
    print(f"  stable           : {'YES ✓' if ok else 'NO ✗  (unexpected drift > 30mm)'}")
    return ok


def open_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    # Reset to home before opening viewer so user sees the initial pose
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    data.ctrl[0] = data.qpos[model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'j_swing')]]

    print("\nOpening viewer — arm should be raised ~80° to the right, blade clearly")
    print("away from the watermelon.  Close the window to exit.")
    with mujoco.viewer.launch_passive(model, data) as v:
        while v.is_running():
            mujoco.mj_step(model, data)
            v.sync()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--viewer', action='store_true',
                        help='Open interactive MuJoCo viewer after tests.')
    args = parser.parse_args()

    scene = os.path.abspath(SCENE_PATH)
    print(f"Loading: {scene}")
    try:
        model = mujoco.MjModel.from_xml_path(scene)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    data = mujoco.MjData(model)
    print_model_info(model)

    # Reset to 'home' keyframe (j_swing = 80°, blade raised to the right)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')
    if key_id < 0:
        print("ERROR: 'home' keyframe not found in scene.xml", file=sys.stderr)
        sys.exit(1)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    j_swing_adr = model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'j_swing')]
    print(f"\nReset to keyframe 'home' (id={key_id})")
    print(f"  j_swing qpos = {data.qpos[j_swing_adr]:.4f} rad "
          f"= {np.degrees(data.qpos[j_swing_adr]):.1f}°")

    pose_ok    = check_initial_pose(model, data)
    # Re-reset for the hold test (check_initial_pose calls mj_forward which is fine,
    # but we want a clean data for the step loop)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    static_ok  = run_static_hold(model, data)

    print()
    if pose_ok and static_ok:
        print("ALL CHECKS PASSED ✓")
        print("Phase 1 verification complete — initial state is collision-free and stable.")
    else:
        print("SOME CHECKS FAILED ✗")
        sys.exit(1)

    if args.viewer:
        open_viewer(model, data)
    else:
        print("\nTip: run with --viewer to visually confirm the initial pose.")


if __name__ == '__main__':
    main()
