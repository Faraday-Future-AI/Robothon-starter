#!/usr/bin/env python3
"""
Demo: arm swings from home position and cuts the watermelon.

Phase 2A: swing trajectory only (no cut logic).
Phase 2B: contact-triggered cut — whole watermelon replaced by two halves.

Usage:
    python scripts/run_demo.py               # interactive viewer (real-time)
    python scripts/run_demo.py --headless    # headless, prints trajectory log
    python scripts/run_demo.py --mode teleop # arrow-key teleoperation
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
def run_teleop(model: mujoco.MjModel, data: mujoco.MjData,
               ids: dict) -> None:
    """
    Teleop mode: control the arm interactively from the terminal.

    Controls (focus the TERMINAL window, not the viewer):
      ← →   adjust j_lateral ±5 mm per press
      ↑     trigger swing (only when idle and cut not yet fired)
      ↓     reset to home
      q     quit

    Terminal shows live sensor readings every step.
    MuJoCo viewer opens alongside for visual (if display is available).
    """
    import select
    import termios
    import tty

    def sid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    def gid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    def jid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

    adr_touch = model.sensor_adr[sid('blade_touch')]
    adr_vel   = model.sensor_adr[sid('blade_vel')]
    adr_wm_p  = model.sensor_adr[sid('wm_pos')]

    _sf = sid('swing_frc')
    _lf = sid('lateral_frc')
    adr_sfrc = int(model.sensor_adr[_sf]) if _sf >= 0 else -1
    adr_lfrc = int(model.sensor_adr[_lf]) if _lf >= 0 else -1

    qa_lat = model.jnt_qposadr[jid('j_lateral')]

    HOME_RAD   = np.radians(80.0)
    STRIKE_RAD = np.radians(-45.0)
    SWING_DUR  = 1.8      # seconds for full swing arc
    LAT_STEP   = 0.005    # 5 mm per arrow-key press

    # Geom snapshot for reset
    geom_names = ['wm_whole', 'wm_left', 'wm_right', 'blade_geom',
                  'wm_left_rind', 'wm_right_rind', 'wm_left_face', 'wm_right_face']
    for i in range(1, 6):
        geom_names += [f'wm_left_seed{i}', f'wm_right_seed{i}']
    geom_ids = {k: gid(k) for k in geom_names}

    def _snap():
        return {k: {'rgba':    model.geom_rgba[v].copy(),
                    'contype': int(model.geom_contype[v]),
                    'conaff':  int(model.geom_conaffinity[v])}
                for k, v in geom_ids.items()}

    def _restore(s):
        for k, v in geom_ids.items():
            p = s[k]
            model.geom_rgba[v]        = p['rgba']
            model.geom_contype[v]     = p['contype']
            model.geom_conaffinity[v] = p['conaff']

    mujoco.mj_resetDataKeyframe(model, data, ids['key_home'])
    initial_snap = _snap()

    # Mutable state (mutated inside the loop)
    lat_target  = 0.0
    mode        = 'IDLE'    # IDLE | SWING | DONE
    swing_start = None
    cut         = CutTrigger(model)
    running     = True

    def do_reset():
        nonlocal lat_target, mode, swing_start, cut
        _restore(initial_snap)
        mujoco.mj_resetDataKeyframe(model, data, ids['key_home'])
        lat_target  = 0.0
        mode        = 'IDLE'
        swing_start = None
        cut         = CutTrigger(model)

    def get_key():
        """Non-blocking arrow-key read. Returns escape sequence string or None."""
        dr, _, _ = select.select([sys.stdin], [], [], 0)
        if not dr:
            return None
        ch = sys.stdin.read(1)
        if ch == '\x1b':
            dr2, _, _ = select.select([sys.stdin], [], [], 0.02)
            if dr2:
                ch += sys.stdin.read(1)
                dr3, _, _ = select.select([sys.stdin], [], [], 0.02)
                if dr3:
                    ch += sys.stdin.read(1)
        return ch

    def render_display():
        j_lat = float(data.qpos[qa_lat])
        wm_x  = float(data.sensordata[adr_wm_p])
        spd   = float(np.linalg.norm(data.sensordata[adr_vel:adr_vel + 3]))
        frc   = float(data.sensordata[adr_touch])
        sfrc  = float(data.sensordata[adr_sfrc]) if adr_sfrc >= 0 else 0.0
        lfrc  = float(data.sensordata[adr_lfrc]) if adr_lfrc >= 0 else 0.0
        err   = j_lat - wm_x
        lat_ok = abs(err) < 0.012

        cut_str = (f"FIRED at t={cut.cut_time:.3f}s" if cut.cut_done else "pending")
        gate_str = ("[OK]" if lat_ok else "[--]")

        lines = [
            "\033[H",   # cursor to top — in-place update, minimal flicker
            f"PrecisionCutBench  TELEOP                  t={data.time:6.2f}s",
            "─" * 58,
            "  ← → : lateral ±5mm    "
            "↑ : swing    ↓ : reset    q : quit",
            "  (focus TERMINAL window for key input)",
            "",
            f"  PHASE         {mode}",
            f"  j_lateral    {j_lat * 1000:+6.1f} mm   target: {lat_target * 1000:+6.1f} mm",
            f"  wm_x         {wm_x * 1000:+6.1f} mm",
            f"  lat_err      {err * 1000:+6.1f} mm   {gate_str}",
            "",
            f"  blade_speed  {spd:6.3f} m/s",
            f"  touch_force  {frc:6.1f} N",
            f"  swing_frc    {sfrc:+7.2f} Nm",
            f"  lat_frc      {lfrc:+7.2f} N",
            "",
            f"  cut          {cut_str}",
            "─" * 58,
            "",
        ]
        sys.stdout.write("\n".join(lines))
        sys.stdout.flush()

    fd      = sys.stdin.fileno()
    old_tty = termios.tcgetattr(fd)

    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()

    try:
        tty.setraw(fd)

        # Try to open the viewer (needs a display).
        try:
            _vm = mujoco.viewer.launch_passive(model, data)
            v   = _vm.__enter__()
            has_viewer = True
        except Exception:
            v          = None
            has_viewer = False

        wall_start = time.time()
        step       = 0

        try:
            while running:
                if has_viewer and not v.is_running():
                    break

                key = get_key()
                if key == '\x1b[D':       # ← left
                    lat_target = max(-0.12, lat_target - LAT_STEP)
                elif key == '\x1b[C':     # → right
                    lat_target = min(0.12, lat_target + LAT_STEP)
                elif key == '\x1b[A':     # ↑ up — trigger swing
                    if mode == 'IDLE' and not cut.cut_done:
                        mode        = 'SWING'
                        swing_start = data.time
                elif key == '\x1b[B':     # ↓ down — reset
                    do_reset()
                    wall_start = time.time()
                elif key in ('q', '\x03'):  # q or Ctrl+C
                    running = False
                    break

                # Compute swing command
                if mode == 'SWING':
                    elapsed   = data.time - swing_start
                    frac      = min(1.0, elapsed / SWING_DUR)
                    frac      = frac * frac * (3.0 - 2.0 * frac)  # smoothstep
                    swing_cmd = HOME_RAD + frac * (STRIKE_RAD - HOME_RAD)
                    if frac >= 1.0:
                        mode = 'DONE'
                elif mode == 'DONE':
                    swing_cmd = STRIKE_RAD
                else:
                    swing_cmd = HOME_RAD

                data.ctrl[0] = swing_cmd
                data.ctrl[1] = lat_target
                mujoco.mj_step(model, data)

                if cut.check_and_cut(model, data):
                    mujoco.mj_forward(model, data)
                    mode = 'DONE'

                # Update display every 10 steps (~50 Hz at dt=0.002s)
                if step % 10 == 0:
                    render_display()

                if has_viewer:
                    v.sync()

                # Real-time pacing
                wall = time.time() - wall_start
                if data.time > wall:
                    time.sleep(data.time - wall)

                step += 1

        finally:
            if has_viewer:
                _vm.__exit__(None, None, None)

    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()
        print("Teleop exited.")


# ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true',
                        help='Headless run with trajectory + cut log.')
    parser.add_argument('--mode', choices=['demo', 'teleop'], default='demo',
                        help='demo (default viewer) or teleop (arrow-key control).')
    args = parser.parse_args()

    scene = os.path.abspath(SCENE_PATH)
    print(f"Loading: {scene}")
    model = mujoco.MjModel.from_xml_path(scene)
    data  = mujoco.MjData(model)

    ids  = get_ids(model)
    ctrl = SwingController()
    cut  = CutTrigger(model)

    if args.mode == 'teleop':
        run_teleop(model, data, ids)
    elif args.headless:
        run_headless(model, data, ids, ctrl, cut)
    else:
        run_viewer(model, data, ids, ctrl, cut)


if __name__ == '__main__':
    main()
