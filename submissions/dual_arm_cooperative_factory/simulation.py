"""
dual_arm_cooperative_factory – simulation.py
============================================
Participant UUID : f4a13041-42cb-4665-9b37-3edfc86b65e8
Competition      : Robothon
Task             : Long-Horizon Dual-Arm Cooperative Factory Handover

Controller index map (data.ctrl):
  0  armA_base_rot_act   (degrees, hinge, kp=40)
  1  armA_shoulder_act   (degrees, hinge, kp=40)
  2  armA_fing_L_act     (metres,  slide, kp=20)   0=open, 0.02=closed
  3  armA_fing_R_act     (metres,  slide, kp=20)
  4  armB_base_rot_act   (degrees, hinge, kp=40)
  5  armB_shoulder_act   (degrees, hinge, kp=40)
  6  armB_fing_L_act     (metres,  slide, kp=20)
  7  armB_fing_R_act     (metres,  slide, kp=20)

Phase timeline
--------------
  Phase 1  0.0 – 2.0 s   Arm A descends over cube,   Arm B idle
  Phase 2  2.0 – 4.0 s   Arm A clamps cube
  Phase 3  4.0 – 7.0 s   Arm A lifts & swings to centre; Arm B reaches out
  Phase 4  7.0 – 9.0 s   Arm B clamps (dual custody)
  Phase 5  9.0 – 11.0 s  Arm A releases
  Phase 6  11.0 – 15.0+s Arm A homes; Arm B swings to bin & drops cube
"""

import os
import time
import numpy as np
import mujoco
import mujoco.viewer

# ─── paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
XML_PATH   = os.path.join(SCRIPT_DIR, "scene.xml")

# ─── actuator indices ─────────────────────────────────────────────────────────
A_BASE  = 0   # Arm A base rotation  (deg)
A_SHLDR = 1   # Arm A shoulder lift  (deg)
A_FL    = 2   # Arm A left  finger   (m)
A_FR    = 3   # Arm A right finger   (m)
B_BASE  = 4   # Arm B base rotation  (deg)
B_SHLDR = 5   # Arm B shoulder lift  (deg)
B_FL    = 6   # Arm B left  finger   (m)
B_FR    = 7   # Arm B right finger   (m)

# ─── finger limits ────────────────────────────────────────────────────────────
FINGER_OPEN   = 0.0     # fully open
FINGER_CLOSED = 0.02    # fully closed / gripping

# ─── joint target presets (degrees) ──────────────────────────────────────────
#  Positive shoulder  = arm sweeps forward/up from vertical
#  Negative shoulder  = arm dips below mount plane toward table

A_HOME_BASE   =  0.0
A_HOME_SHLDR  =  0.0     # upright / idle

A_REACH_BASE  =  0.0     # directly over cube (cube at y=-0.4, arm at y=-0.5)
A_REACH_SHLDR = -45.0    # dip down toward table surface

A_LIFT_BASE   =  32.0    # swing toward centre
A_LIFT_SHLDR  = -10.0    # lift cube into mid-air

B_IDLE_BASE   =  0.0
B_IDLE_SHLDR  =  0.0

B_REACH_BASE  = -32.0    # swing toward centre to meet Arm A
B_REACH_SHLDR = -10.0    # match Arm A mid-air height

B_BIN_BASE    =  0.0     # swing back toward bin (bin at y=+0.4, arm at y=+0.5)
B_BIN_SHLDR   = -40.0    # lower over bin


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation, t in [0,1]."""
    t = float(np.clip(t, 0.0, 1.0))
    return a + (b - a) * t


def phase_progress(sim_time: float, t_start: float, t_end: float) -> float:
    """Return normalised progress [0,1] through a phase window."""
    if sim_time <= t_start:
        return 0.0
    if sim_time >= t_end:
        return 1.0
    return (sim_time - t_start) / (t_end - t_start)


def set_ctrl(data: mujoco.MjData, sim_time: float) -> None:
    """
    Finite state machine that writes target values into data.ctrl
    every control step based on elapsed simulation time.
    """

    # ── Phase 1 : Arm A descends to pick position (0 – 2 s) ─────────────────
    if sim_time < 2.0:
        p = phase_progress(sim_time, 0.0, 2.0)
        data.ctrl[A_BASE]  = lerp(A_HOME_BASE,  A_REACH_BASE,  p)
        data.ctrl[A_SHLDR] = lerp(A_HOME_SHLDR, A_REACH_SHLDR, p)
        data.ctrl[A_FL]    = FINGER_OPEN
        data.ctrl[A_FR]    = FINGER_OPEN
        # Arm B stays idle
        data.ctrl[B_BASE]  = B_IDLE_BASE
        data.ctrl[B_SHLDR] = B_IDLE_SHLDR
        data.ctrl[B_FL]    = FINGER_OPEN
        data.ctrl[B_FR]    = FINGER_OPEN

    # ── Phase 2 : Arm A clamps cube (2 – 4 s) ───────────────────────────────
    elif sim_time < 4.0:
        p = phase_progress(sim_time, 2.0, 4.0)
        data.ctrl[A_BASE]  = A_REACH_BASE
        data.ctrl[A_SHLDR] = A_REACH_SHLDR
        data.ctrl[A_FL]    = lerp(FINGER_OPEN, FINGER_CLOSED, p)
        data.ctrl[A_FR]    = lerp(FINGER_OPEN, FINGER_CLOSED, p)
        # Arm B stays idle
        data.ctrl[B_BASE]  = B_IDLE_BASE
        data.ctrl[B_SHLDR] = B_IDLE_SHLDR
        data.ctrl[B_FL]    = FINGER_OPEN
        data.ctrl[B_FR]    = FINGER_OPEN

    # ── Phase 3 : Arm A lifts & swings; Arm B reaches out (4 – 7 s) ─────────
    elif sim_time < 7.0:
        p = phase_progress(sim_time, 4.0, 7.0)
        # Arm A: lift shoulder first, then swing base
        lift_p  = phase_progress(sim_time, 4.0, 5.5)   # lift sub-phase
        swing_p = phase_progress(sim_time, 5.0, 7.0)   # swing sub-phase
        data.ctrl[A_BASE]  = lerp(A_REACH_BASE,  A_LIFT_BASE,  swing_p)
        data.ctrl[A_SHLDR] = lerp(A_REACH_SHLDR, A_LIFT_SHLDR, lift_p)
        data.ctrl[A_FL]    = FINGER_CLOSED   # MUST maintain grip
        data.ctrl[A_FR]    = FINGER_CLOSED
        # Arm B: swing toward centre with fingers open
        data.ctrl[B_BASE]  = lerp(B_IDLE_BASE,  B_REACH_BASE,  p)
        data.ctrl[B_SHLDR] = lerp(B_IDLE_SHLDR, B_REACH_SHLDR, p)
        data.ctrl[B_FL]    = FINGER_OPEN
        data.ctrl[B_FR]    = FINGER_OPEN

    # ── Phase 4 : Dual custody – Arm B clamps (7 – 9 s) ─────────────────────
    elif sim_time < 9.0:
        p = phase_progress(sim_time, 7.0, 9.0)
        # Arm A holds position and keeps gripping
        data.ctrl[A_BASE]  = A_LIFT_BASE
        data.ctrl[A_SHLDR] = A_LIFT_SHLDR
        data.ctrl[A_FL]    = FINGER_CLOSED
        data.ctrl[A_FR]    = FINGER_CLOSED
        # Arm B clamps
        data.ctrl[B_BASE]  = B_REACH_BASE
        data.ctrl[B_SHLDR] = B_REACH_SHLDR
        data.ctrl[B_FL]    = lerp(FINGER_OPEN, FINGER_CLOSED, p)
        data.ctrl[B_FR]    = lerp(FINGER_OPEN, FINGER_CLOSED, p)

    # ── Phase 5 : Arm A releases (9 – 11 s) ──────────────────────────────────
    elif sim_time < 11.0:
        p = phase_progress(sim_time, 9.0, 11.0)
        # Arm A opens fingers
        data.ctrl[A_BASE]  = A_LIFT_BASE
        data.ctrl[A_SHLDR] = A_LIFT_SHLDR
        data.ctrl[A_FL]    = lerp(FINGER_CLOSED, FINGER_OPEN, p)
        data.ctrl[A_FR]    = lerp(FINGER_CLOSED, FINGER_OPEN, p)
        # Arm B maintains full grip
        data.ctrl[B_BASE]  = B_REACH_BASE
        data.ctrl[B_SHLDR] = B_REACH_SHLDR
        data.ctrl[B_FL]    = FINGER_CLOSED
        data.ctrl[B_FR]    = FINGER_CLOSED

    # ── Phase 6 : Arm B places cube in bin; Arm A homes (11 s+) ──────────────
    else:
        # Arm A returns home (11 – 13 s)
        home_p = phase_progress(sim_time, 11.0, 13.0)
        data.ctrl[A_BASE]  = lerp(A_LIFT_BASE,  A_HOME_BASE,  home_p)
        data.ctrl[A_SHLDR] = lerp(A_LIFT_SHLDR, A_HOME_SHLDR, home_p)
        data.ctrl[A_FL]    = FINGER_OPEN
        data.ctrl[A_FR]    = FINGER_OPEN

        # Arm B swings to bin position (11 – 13 s)
        bin_p = phase_progress(sim_time, 11.0, 13.0)
        data.ctrl[B_BASE]  = lerp(B_REACH_BASE,  B_BIN_BASE,  bin_p)
        data.ctrl[B_SHLDR] = lerp(B_REACH_SHLDR, B_BIN_SHLDR, bin_p)

        # Arm B releases at 13 s
        if sim_time < 13.0:
            data.ctrl[B_FL] = FINGER_CLOSED
            data.ctrl[B_FR] = FINGER_CLOSED
        else:
            release_p = phase_progress(sim_time, 13.0, 14.0)
            data.ctrl[B_FL] = lerp(FINGER_CLOSED, FINGER_OPEN, release_p)
            data.ctrl[B_FR] = lerp(FINGER_CLOSED, FINGER_OPEN, release_p)


def current_phase(t: float) -> str:
    if   t <  2.0: return "1 – Arm A Descending"
    elif t <  4.0: return "2 – Arm A Clamping"
    elif t <  7.0: return "3 – Mid-Air Translation"
    elif t <  9.0: return "4 – Dual Custody Handover"
    elif t < 11.0: return "5 – Arm A Releasing"
    elif t < 13.0: return "6 – Arm B Swinging to Bin"
    else:          return "6 – Cube Dropped into Bin"


def main() -> None:
    print("=" * 60)
    print("  Dual-Arm Cooperative Factory Handover")
    print("  Participant: f4a13041-42cb-4665-9b37-3edfc86b65e8")
    print("=" * 60)
    print(f"  Loading model: {XML_PATH}")

    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data  = mujoco.MjData(model)

    # Verify actuator count
    n_act = model.nu
    print(f"  Actuators found: {n_act}  (expected 8)")
    assert n_act == 8, f"Actuator count mismatch: got {n_act}, expected 8"

    print("\n  Control index map:")
    for i in range(n_act):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        print(f"    ctrl[{i}] = {name}")

    # Simulation wall-clock speed: aim for real-time
    SIM_DT     = model.opt.timestep          # 0.002 s
    CTRL_EVERY = 1                           # apply control every step
    PHASE_LOOP = 16.0                        # total loop duration (s)

    print("\n  Launching MuJoCo viewer – use mouse to orbit/pan/zoom.")
    print("  Close the window to exit.\n")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Nice initial camera angle
        viewer.cam.azimuth   = 140
        viewer.cam.elevation = -22
        viewer.cam.distance  = 2.0
        viewer.cam.lookat[:] = [0.0, 0.0, 0.55]

        loop_start  = time.time()
        last_phase  = ""
        step_count  = 0

        while viewer.is_running():
            wall_now  = time.time()
            sim_time  = (wall_now - loop_start) % PHASE_LOOP

            # Restart physics every loop
            if step_count == 0 or sim_time < SIM_DT * 2:
                mujoco.mj_resetData(model, data)
                # Re-place cube at starting position
                cube_jnt_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
                qpos_adr = model.jnt_qposadr[cube_jnt_id]
                data.qpos[qpos_adr + 0] =  0.0
                data.qpos[qpos_adr + 1] = -0.4
                data.qpos[qpos_adr + 2] =  0.42
                # Identity quaternion (w x y z)
                data.qpos[qpos_adr + 3] = 1.0
                data.qpos[qpos_adr + 4] = 0.0
                data.qpos[qpos_adr + 5] = 0.0
                data.qpos[qpos_adr + 6] = 0.0
                mujoco.mj_forward(model, data)

            # Apply FSM control
            set_ctrl(data, sim_time)

            # Step physics
            mujoco.mj_step(model, data)
            step_count += 1

            # Console phase announcements
            ph = current_phase(sim_time)
            if ph != last_phase:
                print(f"  t={sim_time:5.2f}s  ▶  {ph}")
                last_phase = ph

            # Sync viewer
            viewer.sync()

            # Throttle to real-time
            elapsed_wall = time.time() - wall_now
            sleep_needed = SIM_DT - elapsed_wall
            if sleep_needed > 0:
                time.sleep(sleep_needed)

    print("\n  Simulation window closed. Goodbye!")


if __name__ == "__main__":
    main()
