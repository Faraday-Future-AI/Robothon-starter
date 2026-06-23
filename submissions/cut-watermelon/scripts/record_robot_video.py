"""
record_robot_video.py
---------------------
Render the FF Master 5-finger knife-cut demo and save to output/robot_demo.mp4.

4 episodes × 5.5 s each.  Sensor-adaptive 5-phase arm controller:
  APPROACH → ALIGN → CONTACT → SLICE → RETRACT

Full-body posture control (nu=30):
  ctrl[0:5]  — right arm trajectory (RobotArmController)
  ctrl[5:8]  — waist (yaw, pitch/lean, roll) held near home
  ctrl[8:10] — head: pitch gaze tracks watermelon across phases
  ctrl[10:15]— left arm held in natural relaxed pose
  ctrl[15:30]— 15 finger joints (3 DOF × 5 fingers: MCP+PIP+DIP)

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
EPISODE_DUR = 12.5    # extended for second-cut sequence
FREEZE_DUR  = 1.5
N_EPISODES  = 4
# (dx, dy) offsets applied to watermelon weld-reference position each episode.
# Range constrained so the blade can still reach: |dx|≤4.5cm, |dy|≤2.5cm, positive dy only.
WM_OFFSETS  = [(0.0, 0.0), (-0.030, 0.025), (-0.020, 0.020), (-0.025, 0.015)]

# Finger ctrl: open = away from handle; closed = 0 for all joints.
# Layout: [mcp_idx, pip_idx, dip_idx,  mcp_mid, pip_mid, dip_mid,
#           mcp_ring, pip_ring, dip_ring,  mcp_pinky, pip_pinky, dip_pinky,
#           mcp_thumb, ip_thumb, dip_thumb]  — 15 values, ctrl[15:30]
_GRIP_OPEN  = np.array([0.9, 0.5, 0.3,  0.9, 0.5, 0.3,  0.9, 0.5, 0.3,
                         0.9, 0.4, 0.2,  -0.9, -0.5, -0.3], dtype=float)
_GRIP_CLOSE = np.zeros(15, dtype=float)
_GRIP_DUR       = 1.3    # seconds to close grip (during APPROACH phase, ends before contact)
_GRIP_OPEN_ABS  = np.abs(_GRIP_OPEN)   # for grip-closure percentage computation

# Left arm relaxed pose: arm hangs forward-bent (natural standing posture for right-arm task).
# Layout: [lsp, lsr, lsy, le, lw] — ctrl[10:15]
_LEFT_ARM_NATURAL = np.array([-0.30, 0.30, 0.00, -0.80, 0.00], dtype=float)


def _load_fonts():
    try:
        return (
            ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 56),
            ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 36),
            ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24),
            ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20),
            ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17),
        )
    except Exception:
        fb = ImageFont.load_default()
        return fb, fb, fb, fb, fb


_FONTS = None   # (font_xl, font_lg, font_md, font_sm, font_xs) — lazy init


def _get_fonts():
    global _FONTS
    if _FONTS is None:
        _FONTS = _load_fonts()
    return _FONTS


# ── Title card ────────────────────────────────────────────────────────
def _title_card(w, h, duration_s, fps):
    font_xl, font_lg, font_md, font_sm, font_xs = _get_fonts()
    frames = []
    n = int(round(duration_s * fps))
    for _ in range(n):
        img = Image.new("RGB", (w, h), (15, 20, 30))
        d   = ImageDraw.Draw(img)
        d.text((w // 2, h // 2 - 90), "Robothon 2026",
               fill=(255, 215, 0), font=font_xl, anchor="mm")
        d.text((w // 2, h // 2 - 20), "FF Master × PrecisionCutBench",
               fill=(200, 220, 255), font=font_lg, anchor="mm")
        d.text((w // 2, h // 2 + 40),
               "15-DOF 5-Finger Grip  ·  Sensor-Adaptive Cut  ·  MuJoCo 3.x",
               fill=(150, 170, 200), font=font_sm, anchor="mm")
        d.text((w // 2, h // 2 + 80),
               "MCP + PIP + DIP per finger  ·  Force feedback  ·  Head gaze tracking",
               fill=(110, 140, 170), font=font_xs, anchor="mm")
        frames.append(np.array(img))
    return frames


# ── Episode intro card ────────────────────────────────────────────────
def _episode_card(w, h, ep, n_ep, dx, dy, fps, duration_s=0.6):
    font_xl, font_lg, font_md, font_sm, font_xs = _get_fonts()
    frames = []
    n = int(round(duration_s * fps))
    for _ in range(n):
        img = Image.new("RGB", (w, h), (10, 14, 22))
        d   = ImageDraw.Draw(img)
        d.text((w // 2, h // 2 - 40), f"Episode {ep + 1} / {n_ep}",
               fill=(255, 215, 0), font=font_lg, anchor="mm")
        off_txt = f"WM offset  Δx = {dx*100:+.1f} cm   Δy = {dy*100:+.1f} cm"
        d.text((w // 2, h // 2 + 20), off_txt,
               fill=(150, 180, 220), font=font_sm, anchor="mm")
        frames.append(np.array(img))
    return frames


# ── Summary card ──────────────────────────────────────────────────────
def _summary_card(w, h, episodes, fps, duration_s=4.0):
    font_xl, font_lg, font_md, font_sm, font_xs = _get_fonts()
    frames = []
    n = int(round(duration_s * fps))

    img = Image.new("RGB", (w, h), (10, 14, 22))
    d   = ImageDraw.Draw(img)
    d.text((w // 2, 60), "Run Summary", fill=(255, 215, 0), font=font_lg, anchor="mm")

    cols = ["Ep", "Result", "Cut Time", "Min Dist", "Max Force", "WM Offset"]
    col_x = [80, 220, 390, 540, 680, 850]
    row_y = 130
    for ci, col in enumerate(cols):
        d.text((col_x[ci], row_y), col, fill=(160, 180, 220), font=font_sm)
    d.line([(60, row_y + 28), (w - 60, row_y + 28)], fill=(60, 70, 100), width=1)

    for ei, ep in enumerate(episodes):
        ed = ep.to_dict()
        row_y += 48
        ok = ep.success
        row_col = (140, 220, 140) if ok else (220, 100, 100)
        vals = [
            ed["ep"],
            "SUCCESS" if ok else "FAIL",
            ed["cut_time_s"] + " s",
            ed["min_blade_mm"] + " mm",
            ed["max_force_N"] + " N",
            f"{WM_OFFSETS[ei][0]*100:+.0f}/{WM_OFFSETS[ei][1]*100:+.0f} cm",
        ]
        for ci, val in enumerate(vals):
            d.text((col_x[ci], row_y), str(val), fill=row_col if ci == 1 else (200, 210, 230),
                   font=font_sm)

    ok_n = sum(1 for ep in episodes if ep.success)
    d.text((w // 2, h - 80),
           f"{ok_n}/{len(episodes)} episodes successful  ·  15 DOF 5-finger grip  ·  MuJoCo 3.x",
           fill=(180, 200, 255), font=font_sm, anchor="mm")

    arr = np.array(img)
    for _ in range(n):
        frames.append(arr)
    return frames


# Phase colour map for HUD
_PHASE_COLORS = {
    "APPROACH":    (255, 220,  80),
    "ALIGN":       ( 80, 200, 255),
    "CONTACT":     (255, 160,  40),
    "SLICE":       (255,  60,  60),
    "RETRACT":     (120, 220, 140),
    "DONE":        (100, 140, 100),
    "REPOSITION2": (200, 150, 255),
    "APPROACH2":   (255, 210,  60),
    "ALIGN2":      ( 60, 190, 255),
    "CONTACT2":    (255, 140,  30),
    "SLICE2":      (255,  40,  40),
    "RETRACT2":    (100, 210, 130),
    "DONE2":       ( 80, 120,  80),
}

_BAR_BG  = (30, 25, 50)
_BAR_BRD = (80, 70, 110)


def _hbar(d, x, y, w, h, frac, fill, label="", font=None, fxs=None):
    """Draw a labelled horizontal fill bar."""
    if label and fxs:
        d.text((x, y), label, fill=(190, 190, 220), font=fxs)
    bx = x + (72 if label else 0)
    d.rectangle([bx, y + 2, bx + w, y + 2 + h], outline=_BAR_BRD, fill=_BAR_BG)
    fw = max(0, int(w * float(np.clip(frac, 0.0, 1.0))))
    if fw:
        d.rectangle([bx, y + 2, bx + fw, y + 2 + h], fill=fill)


# ── HUD overlay ───────────────────────────────────────────────────────
def _draw_hud(frame_rgb, ep, phase, t, blade_dist_m, touch_N,
              posture_rms, cut_fired, failure,
              grip_pct=0.0, blade_speed_ms=0.0, touch_sensor=0.0,
              cut2_fired=False):
    img = Image.fromarray(frame_rgb)
    d   = ImageDraw.Draw(img)
    _, _, font, fsm, fxs = _get_fonts()

    cw, ch = img.width, img.height
    phase_col = _PHASE_COLORS.get(phase, (220, 220, 220))

    # ── Left panel ────────────────────────────────────────────────────
    x0, y0 = 18, 14
    d.text((x0, y0),       f"Ep {ep + 1}/{N_EPISODES}",  fill=(220, 220, 220), font=font)
    d.text((x0, y0 + 30),  f"t = {t:5.2f} s",            fill=(180, 200, 255), font=font)
    d.text((x0, y0 + 58),  f"Phase: {phase}",             fill=phase_col,       font=fsm)

    # Distance bar (0 = very close, 100 cm = far)
    _DIST_MAX = 1.20   # metres
    dist_frac = 1.0 - float(np.clip(blade_dist_m / _DIST_MAX, 0.0, 1.0))
    dist_col = (int(80 + 170 * dist_frac), int(220 - 120 * dist_frac), 80)
    _hbar(d, x0, y0 + 82, 130, 10, dist_frac, dist_col,
          f"Dist {blade_dist_m*100:5.1f}cm", fxs=fxs)

    # Blade speed bar (0–80 cm/s max display)
    _SPEED_MAX = 0.80
    spd_frac = float(np.clip(blade_speed_ms / _SPEED_MAX, 0.0, 1.0))
    _hbar(d, x0, y0 + 104, 130, 10, spd_frac, (100, 180, 255),
          f"Spd  {blade_speed_ms*100:5.1f}cm/s", fxs=fxs)

    # Touch force display
    force_col = (200, 180, 230) if touch_N < 5.0 else (255, int(180 - 100 * min(touch_N/300, 1.0)), 60)
    d.text((x0, y0 + 124), f"Force: {touch_N:6.1f} N",   fill=force_col, font=fsm)

    # Touch sensor (capacitive-style reading)
    ts_frac = float(np.clip(touch_sensor / 300.0, 0.0, 1.0))
    _hbar(d, x0, y0 + 146, 130, 8, ts_frac, (255, 200, 80),
          "Sensor", fxs=fxs)

    # Grip bar
    _hbar(d, x0, y0 + 162, 130, 10, grip_pct, (160, 110, 255),
          f"Grip {grip_pct*100:4.0f}%", fxs=fxs)

    # Posture
    d.text((x0, y0 + 178), f"Posture: {posture_rms:.3f} rad", fill=(140, 210, 190), font=fxs)

    # ── Top-right badge ───────────────────────────────────────────────
    d.text((cw - 16, 16), "15 DOF · 5-Finger · MCP+PIP+DIP",
           fill=(190, 210, 255), font=fxs, anchor="rt")

    # ── Bottom: phase timeline ────────────────────────────────────────
    tl_x0, tl_y0 = 20, ch - 28
    tl_w, tl_h   = cw - 40, 14
    d.rectangle([tl_x0, tl_y0, tl_x0 + tl_w, tl_y0 + tl_h], fill=(20, 20, 35))
    fill_w = int(tl_w * min(t / EPISODE_DUR, 1.0))
    if fill_w:
        d.rectangle([tl_x0, tl_y0, tl_x0 + fill_w, tl_y0 + tl_h], fill=phase_col)
    for mark_t in [1, 2, 3, 4, 5]:
        mx = tl_x0 + int(tl_w * mark_t / EPISODE_DUR)
        d.line([(mx, tl_y0), (mx, tl_y0 + tl_h)], fill=(80, 80, 110), width=1)
        d.text((mx, tl_y0 - 2), f"{mark_t}s", fill=(100, 110, 140), font=fxs, anchor="mb")

    # ── Centre overlays ───────────────────────────────────────────────
    if cut2_fired:
        d.text((cw // 2, ch - 55), "✦ QUARTER CUT ✦",
               fill=(255, 60, 200), font=font, anchor="mm")
    elif cut_fired:
        d.text((cw // 2, ch - 55), "✦ CUT EXECUTED ✦",
               fill=(255, 90, 50), font=font, anchor="mm")
    if failure:
        d.text((cw // 2, ch - 55), f"FAIL: {failure}",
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
    adr_bpos    = _sadr("blade_pos")
    adr_wpos    = _sadr("wm_pos")
    adr_bvel    = _sadr("blade_vel")
    adr_btouch  = _sadr("blade_touch")
    adr_left    = _sadr("left_pos")     # wm_half_L centre (for second-cut approach)

    # Blade geom IDs for direct contact-force sampling
    _blade_edge_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "blade_edge_trigger")
    _blade_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "blade_geom")
    _fbuf = np.zeros(6)   # reusable buffer for mj_contactForce

    eq_wm_id     = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "wm_weld")
    eq_wm_L_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "wm_L_weld")
    _wm_base_pos  = model.eq_data[eq_wm_id,   3:6].copy()
    _wm_L_base_ref = model.eq_data[eq_wm_L_id, 3:6].copy()  # parking ref (0.01,-0.30,100)

    # Right wrist yaw joint qpos address (for active wrist compliance)
    jnt_rw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_wrist_yaw_joint")
    qa_rw  = model.jnt_qposadr[jnt_rw]

    # qpos slice for posture score: waist[19:22] + head[22:24]
    # (left arm is intentionally held in a natural bent pose, not home)
    _POSTURE_SLICE = slice(19, 24)

    # Main camera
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
        dx, dy = WM_OFFSETS[ep % len(WM_OFFSETS)]
        print(f"\n─── Episode {ep + 1}/{N_EPISODES} ───")
        ep_log = EpisodeLogger(ep, LogConfig())

        # Episode intro card (0.6 s)
        for f in _episode_card(w, h, ep, N_EPISODES, dx, dy, fps):
            writer.append_data(f)

        # Per-episode WM offset + restore half-L parking reference
        model.eq_data[eq_wm_id,   3] = _wm_base_pos[0] + dx
        model.eq_data[eq_wm_id,   4] = _wm_base_pos[1] + dy
        model.eq_data[eq_wm_L_id, 3:6] = _wm_L_base_ref      # restore parking position
        model.eq_data[eq_wm_L_id, 6:10] = [1, 0, 0, 0]       # identity quat reference

        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.ctrl[:] = 0.0
        cut.reset(model, data)
        arm.reset()
        mujoco.mj_forward(model, data)

        # Fingers start open; ctrl target also open so there's no initial snap
        data.ctrl[15:30] = _GRIP_OPEN
        # Left arm relaxed pose active from first step
        data.ctrl[10:15] = _LEFT_ARM_NATURAL

        cut_frame       = False
        cut_t           = None
        current_failure = None
        blade_speed_ms  = 0.0
        touch_sensor    = 0.0
        # Second-cut tracking
        _done_reached_t  = None
        cut2_frame       = False
        cut2_t           = None
        _align2_start_t  = None
        _retract2_start_t = None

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

            blade_xyz    = np.array(sd[adr_bpos:adr_bpos + 3])
            wm_xyz       = np.array(sd[adr_wpos:adr_wpos + 3])
            half_xyz     = np.array(sd[adr_left:adr_left + 3])
            blade_dist   = float(np.linalg.norm(blade_xyz - wm_xyz))
            blade_dist2  = float(np.linalg.norm(blade_xyz - half_xyz))
            blade_speed_ms = float(np.linalg.norm(sd[adr_bvel:adr_bvel + 3]))
            touch_sensor   = float(sd[adr_btouch])

            # During second-cut phases, arm uses the half position as the target
            _second_phase = arm.phase in (
                "REPOSITION2", "APPROACH2", "ALIGN2", "CONTACT2", "SLICE2", "RETRACT2", "DONE2"
            )
            _arm_target_xyz = half_xyz if _second_phase else wm_xyz
            _hud_dist       = blade_dist2 if _second_phase else blade_dist

            # Arm controller → ctrl[0:5]
            wrist_q = float(data.qpos[qa_rw])
            target = arm.ctrl_target(t_sim, blade_xyz=blade_xyz, wm_xyz=_arm_target_xyz,
                                     wrist_q=wrist_q)
            data.ctrl[:5] = target

            # Finger grip animation: open → close during APPROACH, hold closed thereafter
            if arm.phase == "APPROACH":
                grip_alpha = float(np.clip(t_sim / _GRIP_DUR, 0.0, 1.0))
                grip_alpha = grip_alpha * grip_alpha * (3.0 - 2.0 * grip_alpha)  # smoothstep
                data.ctrl[15:30] = _GRIP_OPEN + grip_alpha * (_GRIP_CLOSE - _GRIP_OPEN)
            else:
                data.ctrl[15:30] = _GRIP_CLOSE

            # Detect phase transitions
            if arm.phase != _prev_phase:
                if arm.phase == "ALIGN":
                    _align_start_t = t_sim
                elif arm.phase == "RETRACT":
                    _retract_start_t = t_sim
                elif arm.phase == "ALIGN2":
                    _align2_start_t = t_sim
                elif arm.phase == "RETRACT2":
                    _retract2_start_t = t_sim
                elif arm.phase == "DONE" and _done_reached_t is None and cut.cut_fired:
                    # First time DONE reached — left half is already weld-pinned at WM
                    # position by _fire_cut(); robot lifts to HOME and cuts it in place.
                    _done_reached_t = t_sim
                    cut.prepare_second_cut(model)
                    arm.notify_reposition(t_sim)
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
            elif arm.phase in ("DONE", "REPOSITION2", "APPROACH2"):
                _lean = 0.0
            elif arm.phase in ("ALIGN2", "CONTACT2", "SLICE2") and _align2_start_t is not None:
                _elapsed_a2 = t_sim - _align2_start_t
                _lean = -_LEAN_MAX * _ss(min(_elapsed_a2 / _LEAN_ADUR, 1.0))
            elif arm.phase == "RETRACT2" and _retract2_start_t is not None:
                _elapsed_r2 = t_sim - _retract2_start_t
                _lean = -_LEAN_MAX * (1.0 - _ss(_elapsed_r2 / _LEAN_RDUR))
            else:
                _lean = 0.0

            # Waist: hold yaw/roll at 0, apply lean on pitch (ctrl[6])
            data.ctrl[5]  = 0.0    # waist yaw
            data.ctrl[6]  = _lean  # waist pitch (lean)
            data.ctrl[7]  = 0.0    # waist roll

            # Head pitch gaze: robot looks down toward watermelon as cut approaches.
            # Negative pitch = look down (FF Master convention confirmed by joint limits).
            if arm.phase in ("APPROACH", "REPOSITION2", "APPROACH2"):
                _head_pitch = -0.10
            elif arm.phase in ("ALIGN", "CONTACT", "SLICE", "ALIGN2", "CONTACT2", "SLICE2"):
                _head_pitch = -0.28
            elif arm.phase == "RETRACT" and _retract_start_t is not None:
                _elapsed_r = t_sim - _retract_start_t
                _head_pitch = -0.28 * (1.0 - _ss(_elapsed_r / _LEAN_RDUR))
            elif arm.phase == "RETRACT2" and _retract2_start_t is not None:
                _elapsed_r2 = t_sim - _retract2_start_t
                _head_pitch = -0.28 * (1.0 - _ss(_elapsed_r2 / _LEAN_RDUR))
            else:
                _head_pitch = 0.0
            data.ctrl[8]  = 0.0          # head yaw (neutral)
            data.ctrl[9]  = _head_pitch  # head pitch gaze

            # Left arm: relaxed bent pose throughout (looks natural during one-handed cut)
            data.ctrl[10:15] = _LEFT_ARM_NATURAL

            mujoco.mj_step(model, data)

            # Sum blade contact forces
            touch_N = 0.0
            for _ci in range(data.ncon):
                _c = data.contact[_ci]
                if _c.geom1 in (_blade_edge_id, _blade_geom_id) or \
                   _c.geom2 in (_blade_edge_id, _blade_geom_id):
                    mujoco.mj_contactForce(model, data, _ci, _fbuf)
                    touch_N += abs(float(_fbuf[0]))

            # First cut trigger
            if not cut.cut_fired and cut.step(model, data):
                cut_frame = True
                cut_t     = t_sim
                print(f"  CUT  at t={t_sim:.3f}s  phase={arm.phase}  "
                      f"blade-WM={blade_dist*100:.1f}cm")
                arm.notify_cut(t_sim)
                ep_log.mark_success(t_sim)

            # Second cut trigger (only once first cut is done and blade is re-enabled)
            if cut.cut_fired and not cut.cut2_fired and _done_reached_t is not None:
                if cut.step2(model, data):
                    cut2_frame = True
                    cut2_t     = t_sim
                    print(f"  CUT2 at t={t_sim:.3f}s  phase={arm.phase}  "
                          f"blade-half={blade_dist2*100:.1f}cm")
                    arm.notify_cut2(t_sim)

            # Posture score
            posture_rms = float(np.sqrt(np.mean(data.qpos[_POSTURE_SLICE] ** 2)))

            # Grip closure
            grip_pct = float(1.0 - np.mean(
                np.abs(data.ctrl[15:30]) / (_GRIP_OPEN_ABS + 1e-6)))
            grip_pct = float(np.clip(grip_pct, 0.0, 1.0))

            # Logging (only track failures for the first 6 s; second cut is bonus)
            fail = ep_log.step(t_sim, arm.phase, blade_dist, touch_N, posture_rms)
            if fail and current_failure is None:
                current_failure = fail
                print(f"  FAIL [{fail}] at t={t_sim:.3f}s")

            # Render frame
            if s % step_skip == 0:
                renderer.update_scene(data, camera=cam)
                pixels = renderer.render()
                pixels = _draw_hud(pixels, ep, arm.phase, t_sim,
                                   _hud_dist, touch_N, posture_rms,
                                   cut_frame, current_failure,
                                   grip_pct, blade_speed_ms, touch_sensor,
                                   cut2_frame)
                writer.append_data(pixels)
                cut_frame  = False
                cut2_frame = False

        ep_log.finalize(success=cut.cut_fired, cut_time=cut_t)
        run_log.add(ep_log)

        # Freeze on final HUD frame
        renderer.update_scene(data, camera=cam)
        freeze_frame = renderer.render()
        freeze_hud = _draw_hud(freeze_frame, ep, arm.phase, EPISODE_DUR,
                               _hud_dist, touch_N, posture_rms,
                               cut.cut_fired, current_failure,
                               grip_pct, blade_speed_ms, touch_sensor,
                               cut.cut2_fired)
        for _ in range(round(FREEZE_DUR * fps)):
            writer.append_data(freeze_hud)

    # Summary card (4 s)
    for f in _summary_card(w, h, run_log._episodes, fps):
        writer.append_data(f)

    writer.close()
    renderer.close()

    run_log.print_summary()
    print(f"Saved → {_VIDEO}")


if __name__ == "__main__":
    main()
