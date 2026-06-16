#!/usr/bin/env python3
"""
Demo: arm swings from home position and cuts the watermelon.

Phase 2A: swing trajectory only (no cut logic).
Phase 2B: contact-triggered cut — whole watermelon replaced by two halves.

Usage:
    python scripts/run_demo.py               # interactive viewer (real-time)
    python scripts/run_demo.py --headless    # headless, prints trajectory log
"""
import argparse
import os
import sys
import time

import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from src.controller  import SwingController
from src.cut_trigger import CutTrigger

SCENE_PATH = os.path.join(ROOT, 'assets', 'scene.xml')

HEADLESS_DURATION = 4.0   # seconds of simulation in headless mode


# ──────────────────────────────────────────────────────────────────────
def get_ids(model: mujoco.MjModel) -> dict:
    return {
        'key_home' : mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY,   'home'),
        'jnt_swing': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'j_swing'),
        'body_wm'  : mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,  'watermelon'),
        'body_wm_L': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,  'wm_half_L'),
        'body_wm_R': mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,  'wm_half_R'),
    }


# ──────────────────────────────────────────────────────────────────────
def run_headless(model: mujoco.MjModel, data: mujoco.MjData,
                 ids: dict, ctrl: SwingController,
                 cut: CutTrigger) -> None:
    mujoco.mj_resetDataKeyframe(model, data, ids['key_home'])

    qpos_adr = model.jnt_qposadr[ids['jnt_swing']]
    log_dt   = 0.1
    next_log = 0.0

    print(f"{'Time':>6}  {'Phase':>5}  {'j_swing':>8}  {'Event':>8}")
    print("-" * 45)

    while data.time <= HEADLESS_DURATION:
        data.ctrl[0] = ctrl.ctrl_target(data.time)
        mujoco.mj_step(model, data)

        # check cut AFTER step (contacts are now current)
        if cut.check_and_cut(model, data):
            mujoco.mj_forward(model, data)   # sync xpos immediately
            angle = np.degrees(data.qpos[qpos_adr])
            print(f"{data.time:6.2f}  {ctrl.phase_label(data.time):>5}  "
                  f"{angle:7.1f}°  {'CUT! ✓':>8}")

        if data.time >= next_log:
            angle  = np.degrees(data.qpos[qpos_adr])
            event  = "cut" if cut.cut_done else "-"
            print(f"{data.time:6.2f}  {ctrl.phase_label(data.time):>5}  "
                  f"{angle:7.1f}°  {event:>8}")
            next_log += log_dt

    print()
    if cut.cut_done:
        wm_L = data.xpos[ids['body_wm_L']]
        wm_R = data.xpos[ids['body_wm_R']]
        print(f"Cut triggered at t = {cut.cut_time:.3f}s")
        print(f"Left  half final pos : {wm_L.round(3)}")
        print(f"Right half final pos : {wm_R.round(3)}")
        sep = abs(wm_R[0] - wm_L[0])
        print(f"Half separation (x)  : {sep:.3f} m")
        print("PASS: cut logic working ✓")
    else:
        print("FAIL: no cut detected in this run ✗")
        sys.exit(1)


# ──────────────────────────────────────────────────────────────────────
def run_viewer(model: mujoco.MjModel, data: mujoco.MjData,
               ids: dict, ctrl: SwingController,
               cut: CutTrigger) -> None:
    mujoco.mj_resetDataKeyframe(model, data, ids['key_home'])

    qpos_adr  = model.jnt_qposadr[ids['jnt_swing']]
    real_start = time.time()

    print("Viewer open.")
    print("  • Arm holds at +80° for ~0.8 s, then swings down.")
    print("  • On blade contact: whole watermelon disappears,")
    print("    two red halves fly apart.")
    print("Close the window to exit.\n")

    with mujoco.viewer.launch_passive(model, data) as v:
        while v.is_running():
            data.ctrl[0] = ctrl.ctrl_target(data.time)
            mujoco.mj_step(model, data)

            # cut check AFTER step
            if cut.check_and_cut(model, data):
                mujoco.mj_forward(model, data)   # update xpos before sync
                angle = np.degrees(data.qpos[qpos_adr])
                print(f"  *** CUT at t={cut.cut_time:.3f}s, j_swing={angle:.1f}° ***")

            # real-time pacing
            wall = time.time() - real_start
            if data.time > wall:
                time.sleep(data.time - wall)

            v.sync()


# ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true',
                        help='Headless run with trajectory + cut log.')
    args = parser.parse_args()

    scene = os.path.abspath(SCENE_PATH)
    print(f"Loading: {scene}")
    model = mujoco.MjModel.from_xml_path(scene)
    data  = mujoco.MjData(model)

    ids  = get_ids(model)
    ctrl = SwingController()
    cut  = CutTrigger(model)

    if args.headless:
        run_headless(model, data, ids, ctrl, cut)
    else:
        run_viewer(model, data, ids, ctrl, cut)


if __name__ == '__main__':
    main()
