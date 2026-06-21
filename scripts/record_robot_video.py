"""
record_robot_video.py
---------------------
Render the FF Master 5-finger knife-cut demo and save to output/robot_demo.mp4.

4 episodes × 5.0 s each.  Sensor-adaptive 4-phase arm controller:
  APPROACH → PRE_CONTACT → PENETRATE → RETRACT

Full-body posture regularisation:
  ctrl[0:5]  — right arm trajectory (RobotArmController)
  ctrl[5:15] — waist/head/left-arm held at home (0 rad) throughout

Per-episode stats: cut time, min blade–WM dist, max contact force, posture RMS.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import os, argparse
import numpy as np
import mujoco
import imageio
from PIL import Image, ImageDraw, ImageFont

from src.cut_trigger_robot    import CutTriggerRobot
from src.robot_arm_controller import RobotArmController, ArmConfig
from src.episode_logger       import EpisodeLogger, LogConfig, RunLogger

# ── Paths ─────────────────────────────────────────────────────────────
_ROOT  = pathlib.Path(__file__).parent.parent
_SCENE = _ROOT / "assets" / "scene_robot.xml"
_OUT   = _ROOT / "output"
_OUT.mkdir(exist_ok=True)
_VIDEO = _OUT / "robot_demo.mp4"

# ── Defaults ──────────────────────────────────────────────────────────
FPS         = 60
WIDTH       = 1280
HEIGHT      = 720
EPISODE_DUR = 5.5
N_EPISODES  = 4
WM_OFFSETS  = [0.0, 0.015, -0.018, 0.010]


# ── Title card ────────────────────────────────────────────────────────
def _title_card(w, h, duration_s, fps):
    frames = []
    try:
        font_lg = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 56)
        font_md = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 32)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    except Exception:
        font_lg = font_md = font_sm = ImageFont.load_default()
    n = int(round(duration_s * fps))
    for _ in range(n):
        img = Image.new("RGB", (w, h), (15, 20, 30))
        d   = ImageDraw.Draw(img)
        d.text((w // 2, h // 2 - 90), "Robothon 2026",
               fill=(255, 215, 0), font=font_lg, anchor="mm")
        d.text((w // 2, h // 2 - 20), "FF Master × PrecisionCutBench",
               fill=(200, 220, 255), font=font_md, anchor="mm")
        d.text((w // 2, h // 2 + 30),
               "5-Finger Grip · Sensor-Adaptive Cut · MuJoCo",
               fill=(150, 170, 200), font=font_sm, anchor="mm")
        frames.append(np.array(img))
    return frames


# ── HUD overlay ───────────────────────────────────────────────────────
def _draw_hud(frame_rgb, ep, phase, t, blade_dist_m, touch_N,
              posture_rms, cut_fired, failure):
    img = Image.fromarray(frame_rgb)
    d   = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        fsm  = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except Exception:
        font = fsm = ImageFont.load_default()

    x0, y0 = 18, 16
    d.text((x0, y0),      f"Ep {ep + 1}/{N_EPISODES}",       fill=(220, 220, 220), font=font)
    d.text((x0, y0 + 32), f"t = {t:5.2f} s",                 fill=(180, 200, 255), font=font)
    d.text((x0, y0 + 64), f"Phase: {phase}",                  fill=(255, 220,  80), font=fsm)
    d.text((x0, y0 + 90), f"Blade-WM: {blade_dist_m*100:5.1f} cm",
           fill=(160, 230, 160), font=fsm)
    d.text((x0, y0 + 114), f"Touch: {touch_N:5.1f} N",
           fill=(200, 180, 230) if touch_N < 1.0 else (255, 120, 60), font=fsm)
    d.text((x0, y0 + 138), f"Posture: {posture_rms:.3f} rad",
           fill=(160, 220, 200), font=fsm)

    cw, ch = img.width, img.height
    if cut_fired:
        d.text((cw // 2, ch - 60), "CUT EXECUTED",
               fill=(255, 80, 60), font=font, anchor="mm")
    if failure:
        d.text((cw // 2, ch - 30), f"FAIL: {failure}",
               fill=(255, 40, 40), font=fsm, anchor="mm")

    return np.array(img)


# ── Main ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps",    type=int, default=FPS)
    ap.add_argument("--width",  type=int, default=WIDTH)
    ap.add_argument("--height", type=int, default=HEIGHT)
    args = ap.parse_args()
    w, h, fps = args.width, args.height, args.fps

    print(f"Loading scene: {_SCENE}")
    model = mujoco.MjModel.from_xml_path(str(_SCENE))
    data  = mujoco.MjData(model)
    model.vis.global_.offwidth  = w
    model.vis.global_.offheight = h

    renderer = mujoco.Renderer(model, height=h, width=w)

    # Sensor addresses
    sn = mujoco.mjtObj.mjOBJ_SENSOR
    def _sadr(name): return model.sensor_adr[mujoco.mj_name2id(model, sn, name)]
    adr_touch = _sadr("blade_touch")   # scalar
    adr_bpos  = _sadr("blade_pos")     # 3-vector
    adr_wpos  = _sadr("wm_pos")        # 3-vector

    # Watermelon qpos address (for episode x-offset)
    wm_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "watermelon")
    qa_wm   = model.jnt_qposadr[model.body_jntadr[wm_body]]

    # Right wrist yaw joint qpos address (for active wrist compliance)
    jnt_rw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_wrist_yaw_joint")
    qa_rw  = model.jnt_qposadr[jnt_rw]

    # qpos slice for posture score: waist[19:22] + head[22:24] + left_arm[24:29]
    _POSTURE_SLICE = slice(19, 29)

    # Camera: robot at x=0, watermelon now at table centre x=0.44
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:]  = [0.42, -0.25, 0.78]
    cam.distance   = 1.95
    cam.azimuth    = 158.0
    cam.elevation  = -16.0

    cut     = CutTriggerRobot(model, data)
    arm     = RobotArmController(ArmConfig())
    run_log = RunLogger()

    dt        = model.opt.timestep
    step_skip = max(1, round(1.0 / (fps * dt)))
    n_steps   = round(EPISODE_DUR / dt)

    writer = imageio.get_writer(str(_VIDEO), fps=fps, codec="libx264", quality=8)

    # Title card (2 s)
    for f in _title_card(w, h, 2.0, fps):
        writer.append_data(f)

    for ep in range(N_EPISODES):
        print(f"\n─── Episode {ep + 1}/{N_EPISODES} ───")
        ep_log = EpisodeLogger(ep, LogConfig())

        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.ctrl[:] = 0.0
        cut.reset(model, data)
        arm.reset()

        # Apply watermelon x-offset
        dx = WM_OFFSETS[ep % len(WM_OFFSETS)]
        data.qpos[qa_wm] += dx
        mujoco.mj_forward(model, data)

        cut_frame   = False
        cut_t       = None
        current_failure = None

        # Torso lean state for this episode
        _LEAN_MAX  = 0.22    # rad (≈12.6°) forward lean during cut
        _LEAN_ADUR = 1.0     # ramp up over first 1 s of ALIGN
        _LEAN_RDUR = 1.5     # matches retract_dur  — return to neutral

        def _ss(t):
            t = float(np.clip(t, 0.0, 1.0))
            return t * t * (3.0 - 2.0 * t)

        _prev_phase      = "APPROACH"
        _align_start_t   = None
        _retract_start_t = None

        for s in range(n_steps):
            t_sim = s * dt
            sd    = data.sensordata

            blade_xyz = np.array(sd[adr_bpos:adr_bpos + 3])
            wm_xyz    = np.array(sd[adr_wpos:adr_wpos + 3])
            touch_N   = float(sd[adr_touch])
            blade_dist = float(np.linalg.norm(blade_xyz - wm_xyz))

            # Arm controller → ctrl[0:5]
            wrist_q = float(data.qpos[qa_rw])
            target = arm.ctrl_target(t_sim, blade_xyz=blade_xyz, wm_xyz=wm_xyz,
                                     wrist_q=wrist_q)
            data.ctrl[:5]  = target

            # Detect phase transitions for lean tracking
            if arm.phase != _prev_phase:
                if arm.phase == "ALIGN":
                    _align_start_t = t_sim
                elif arm.phase == "RETRACT":
                    _retract_start_t = t_sim
                _prev_phase = arm.phase

            # Waist pitch lean: negative = forward lean (gravity direction confirmed)
            # No lean during APPROACH — blade must clear WM during the initial sweep.
            # Lean builds smoothly during ALIGN, continuing through CONTACT so there's
            # no snap when the proximity trigger fires.
            if arm.phase == "APPROACH":
                _lean = 0.0
            elif arm.phase in ("ALIGN", "CONTACT", "SLICE") and _align_start_t is not None:
                _elapsed_a = t_sim - _align_start_t
                _lean = -_LEAN_MAX * _ss(min(_elapsed_a / _LEAN_ADUR, 1.0))
            elif arm.phase == "RETRACT" and _retract_start_t is not None:
                _elapsed_r = t_sim - _retract_start_t
                _lean = -_LEAN_MAX * (1.0 - _ss(_elapsed_r / _LEAN_RDUR))
            else:
                _lean = 0.0

            data.ctrl[5:]  = 0.0          # waist/head/left-arm at home
            data.ctrl[6]   = _lean        # override waist pitch with lean

            mujoco.mj_step(model, data)

            # Cut trigger
            if not cut.cut_fired and cut.step(model, data):
                cut_frame = True
                cut_t     = t_sim
                print(f"  CUT at t={t_sim:.3f}s  phase={arm.phase}  "
                      f"blade-WM={blade_dist*100:.1f}cm")
                arm.notify_cut(t_sim)
                ep_log.mark_success(t_sim)

            # Posture score: RMS of waist+head+left-arm joint angles (home = 0 rad)
            posture_rms = float(np.sqrt(np.mean(data.qpos[_POSTURE_SLICE] ** 2)))

            # Logging + failure detection
            fail = ep_log.step(t_sim, arm.phase, blade_dist, touch_N, posture_rms)
            if fail and current_failure is None:
                current_failure = fail
                print(f"  FAIL [{fail}] at t={t_sim:.3f}s")

            # Render frame
            if s % step_skip == 0:
                renderer.update_scene(data, camera=cam)
                pixels = renderer.render()
                pixels = _draw_hud(pixels, ep, arm.phase, t_sim,
                                   blade_dist, touch_N, posture_rms,
                                   cut_frame, current_failure)
                writer.append_data(pixels)
                cut_frame = False

        ep_log.finalize(success=cut.cut_fired, cut_time=cut_t)
        run_log.add(ep_log)

        # 0.5 s freeze
        renderer.update_scene(data, camera=cam)
        pixels = renderer.render()
        for _ in range(round(0.5 * fps)):
            writer.append_data(pixels)

    writer.close()
    renderer.close()

    run_log.print_summary()
    print(f"Saved → {_VIDEO}")


if __name__ == "__main__":
    main()
