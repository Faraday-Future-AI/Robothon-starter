"""
record_robot_video.py
---------------------
Render the FF Master 5-finger knife-cut demo and save to output/robot_demo.mp4.

8 episodes × 14.0 s each.  Sensor-adaptive 17-phase arm controller:
  APPROACH → ALIGN → CONTACT → SLICE → RETRACT → DONE →
  REPOSITION2 → APPROACH2 → ALIGN2 → CONTACT2 → SLICE2 → RETRACT2 → DONE2 →
  KNIFE_DOWN → SWEEP → LIFT → FINAL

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
from src.feedback_controller  import FeedbackController
from src.material_estimator   import MaterialEstimator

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
EPISODE_DUR = 14.0    # extended for second-cut + serve sequence
FREEZE_DUR  = 1.5
N_EPISODES  = 8
# Seeded RNG samples the verified reach envelope: dx∈[-4.5,0]cm (arm approaches from +x),
# dy∈[0.5,2.5]cm (blade must reach across full gap).
# ep0 = canonical centre. Fixed seed → reproducible sequence, but covers continuous space.
_WM_RNG = np.random.default_rng(42)
WM_OFFSETS = [(0.0, 0.0)] + [
    (round(float(dx), 3), round(float(dy), 3))
    for dx, dy in zip(
        _WM_RNG.uniform(-0.045, 0.000, N_EPISODES - 1),
        _WM_RNG.uniform(0.005, 0.025, N_EPISODES - 1),
    )
]

# Serving plate world position (on table surface z=0.55, quarter centre height = z+0.065)
_PLATE_POS = np.array([0.40, -0.50, 0.615])

# Camera: main wide view and close-up for SERVE sequence
_CAM_MAIN   = dict(lookat=np.array([0.42, -0.25, 0.78]), dist=1.95, az=158.0, el=-16.0)
# Close-up keeps az/el close to main so the camera stays outside the robot body.
# Only lookat and dist change: shift toward the serving plate (y=-0.50) and zoom in.
_CAM_CLOSE  = dict(lookat=np.array([0.40, -0.46, 0.62]), dist=1.05, az=158.0, el=-22.0)
_CAM_TRANS_DUR     = 0.80   # seconds to zoom in  (= knife_down_dur)
_CAM_TRANS_OUT_DUR = 0.70   # seconds to zoom back out during LIFT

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

# Biomimetic rolling grip: stagger start per finger (seconds), cascade per joint within finger.
# Index closes first, then middle, ring, pinky; thumb opposes with a short delay.
_GRIP_STAGGER = [0.000, 0.085, 0.170, 0.255, 0.050]  # [index, middle, ring, pinky, thumb]
_GRIP_CASCADE = [0.000, 0.070, 0.140]                 # [MCP/IP, PIP, DIP] delay after finger start


def _ss(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _biomimetic_grip_ctrl(t_sim: float, blade_dist_m: float = 1.0) -> np.ndarray:
    """
    Returns ctrl[15:30] for a biologically realistic hand-curl.

    Grip closure is driven by BOTH elapsed time AND blade-WM proximity:
    when the blade is close (< 0.35 m) the grip advances up to 0.45 s ahead
    of the pure-time schedule, making closure sensor-responsive.
    """
    _DIST_ACCEL_M = 0.35   # distance at which proximity starts accelerating grip
    _dist_factor  = float(np.clip(1.0 - blade_dist_m / _DIST_ACCEL_M, 0.0, 1.0))
    t_effective   = t_sim + _dist_factor * 0.45   # advance by up to 0.45 s when very close

    ctrl = np.zeros(15)
    for fi, stag in enumerate(_GRIP_STAGGER):
        for ji, casc in enumerate(_GRIP_CASCADE):
            t0    = stag + casc
            avail = max(_GRIP_DUR - t0 - 0.04, 0.20)
            alpha = _ss(float(np.clip((t_effective - t0) / avail, 0.0, 1.0)))
            ctrl[fi * 3 + ji] = _GRIP_OPEN[fi * 3 + ji] * (1.0 - alpha)
    return ctrl


def _load_fonts():
    # Search common font paths across macOS / Ubuntu / Debian
    _CANDIDATES = [
        "/System/Library/Fonts/Helvetica.ttc",                                     # macOS
        "/System/Library/Fonts/Supplemental/Arial.ttf",                             # macOS alt
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",                         # Ubuntu/Debian
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",         # RHEL/CentOS
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",                         # Fedora
        "/usr/share/fonts/TTF/DejaVuSans.ttf",                                     # Arch Linux
    ]
    _font_path = next((p for p in _CANDIDATES if pathlib.Path(p).exists()), None)
    try:
        if _font_path:
            return tuple(ImageFont.truetype(_font_path, s) for s in (56, 36, 24, 20, 17))
    except Exception:
        pass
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
        d.text((w // 2, h // 2 - 100), "Robothon 2026",
               fill=(255, 215, 0), font=font_xl, anchor="mm")
        d.text((w // 2, h // 2 - 32), "FF Master — Precision Watermelon Quartering & Serving",
               fill=(200, 230, 255), font=font_md, anchor="mm")
        d.text((w // 2, h // 2 + 18),
               "15-DOF · Physics Grip · Closed-Loop Servo · Bimanual · Dual Cut · Serving",
               fill=(150, 175, 210), font=font_sm, anchor="mm")
        d.text((w // 2, h // 2 + 55),
               "MCP + PIP + DIP per finger  ·  Force feedback  ·  Head gaze  ·  MuJoCo 3.x",
               fill=(110, 140, 170), font=font_xs, anchor="mm")
        d.text((w // 2, h // 2 + 85),
               "First cut: full half  ·  Second cut: quarter  ·  Plate presentation with garnish",
               fill=(90, 120, 155), font=font_xs, anchor="mm")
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
def _summary_card(w, h, episodes, fps, duration_s=4.0, k_per_episode=None):
    font_xl, font_lg, font_md, font_sm, font_xs = _get_fonts()
    frames = []
    n = int(round(duration_s * fps))

    img = Image.new("RGB", (w, h), (10, 14, 22))
    d   = ImageDraw.Draw(img)
    d.text((w // 2, 60), "Run Summary", fill=(255, 215, 0), font=font_lg, anchor="mm")

    cols = ["Ep", "Result", "Cut Time", "Min Dist", "Max Force", "PostureRMS", "WM Offset", "Precision"]
    col_x = [60, 165, 320, 455, 590, 730, 890, 1050]
    row_y = 130
    for ci, col in enumerate(cols):
        d.text((col_x[ci], row_y), col, fill=(160, 180, 220), font=font_sm)
    d.line([(40, row_y + 28), (w - 40, row_y + 28)], fill=(60, 70, 100), width=1)

    for ei, ep in enumerate(episodes):
        ed = ep.to_dict()
        row_y += 48
        ok = ep.success
        row_col = (140, 220, 140) if ok else (220, 100, 100)
        # Precision star rating: 5 criteria
        _ns = 0
        if ok and ep.cut_time is not None:
            _ns += int(ep.cut_time < 3.0)
            _ns += int(ep.cut_time < 2.5)
            _ns += int(ep.max_force < 300)
            _ns += int(ep.posture_rms_mean < 0.10)
            _ns = min(5, _ns + 1)   # base 1 star for success
        _stars_str = ("★" * _ns + "☆" * (5 - _ns)) if ok else "—"
        vals = [
            ed["ep"],
            "SUCCESS" if ok else "FAIL",
            ed["cut_time_s"] + " s",
            ed["min_blade_mm"] + " mm",
            ed["max_force_N"] + " N",
            ed["posture_rms_rad"] + " rad",
            f"{WM_OFFSETS[ei][0]*100:+.0f}/{WM_OFFSETS[ei][1]*100:+.0f} cm",
            _stars_str,
        ]
        for ci, val in enumerate(vals):
            _vc = (255, 215, 0) if ci == 7 and ok else (row_col if ci == 1 else (200, 210, 230))
            d.text((col_x[ci], row_y), str(val), fill=_vc, font=font_sm)

    # ── Cut-time comparison bar chart ────────────────────────────────────
    _ct_vals = [ep.cut_time for ep in episodes if ep.cut_time is not None]
    if _ct_vals:
        _ct_x0, _ct_y0 = 160, row_y + 50
        _ct_w, _bar_h  = w - 320, 26
        _ct_max = max(max(_ct_vals) * 1.15, 3.5)   # chart scale (pad above bars)
        d.text((_ct_x0, _ct_y0 - 20), "First-Cut Time per Episode (s)",
               fill=(140, 160, 200), font=font_xs)
        # Background
        d.rectangle([_ct_x0, _ct_y0, _ct_x0 + _ct_w, _ct_y0 + len(_ct_vals) * (_bar_h + 8)],
                    fill=(14, 18, 30))
        # Bars
        _bar_colors = [(80, 180, 255), (100, 220, 140), (255, 180, 60), (200, 100, 255)]
        for bi, ct in enumerate(_ct_vals):
            _bx0 = _ct_x0
            _by  = _ct_y0 + bi * (_bar_h + 8)
            _bw  = int(_ct_w * ct / _ct_max)
            _bc2 = _bar_colors[bi % len(_bar_colors)]
            d.rectangle([_bx0, _by, _bx0 + _bw, _by + _bar_h], fill=_bc2)
            d.text((_bx0 + _bw + 8, _by + _bar_h // 2),
                   f"Ep{bi+1}: {ct:.3f} s", fill=(200, 215, 240), font=font_xs, anchor="lm")
        # Average line
        _avg_ct = sum(_ct_vals) / len(_ct_vals)
        _avg_x  = _ct_x0 + int(_ct_w * _avg_ct / _ct_max)
        _chart_h = len(_ct_vals) * (_bar_h + 8)
        d.line([(_avg_x, _ct_y0), (_avg_x, _ct_y0 + _chart_h)], fill=(255, 215, 0), width=2)
        d.text((_avg_x + 4, _ct_y0 - 4), f"avg {_avg_ct:.3f} s",
               fill=(255, 215, 0), font=font_xs, anchor="lb")
        # Consistency note
        import math as _math
        _std = _math.sqrt(sum((v - _avg_ct) ** 2 for v in _ct_vals) / len(_ct_vals)) if len(_ct_vals) > 1 else 0
        d.text((w // 2, _ct_y0 + _chart_h + 20),
               f"σ = {_std*1000:.1f} ms  ·  CV = {(_std/_avg_ct*100):.2f}%  ·  Highly consistent across randomised WM offsets",
               fill=(120, 150, 190), font=font_xs, anchor="mt")

    # ── Material stiffness learning curve ────────────────────────────────
    if k_per_episode and len(k_per_episode) >= 2:
        _kl_x0 = 160
        _kl_y0 = (_ct_y0 + _chart_h + 46) if _ct_vals else row_y + 60
        _kl_w, _kl_h = w - 320, 32
        _k_min_v = min(k_per_episode) * 0.92
        _k_max_v = max(k_per_episode) * 1.08
        _k_range  = max(_k_max_v - _k_min_v, 200.0)
        d.text((_kl_x0, _kl_y0 - 20),
               "Material Stiffness Identification — k_wm (N/m) per episode  [cross-episode RLS learning]",
               fill=(100, 140, 200), font=font_xs)
        d.rectangle([_kl_x0, _kl_y0, _kl_x0 + _kl_w, _kl_y0 + _kl_h], fill=(12, 10, 22))
        _kl_step = _kl_w / max(len(k_per_episode), 1)
        _kl_pts  = []
        for _ki, _kv in enumerate(k_per_episode):
            _kx = int(_kl_x0 + (_ki + 0.5) * _kl_step)
            _ky = int(_kl_y0 + _kl_h - _kl_h * (_kv - _k_min_v) / _k_range)
            _kl_pts.append((_kx, _ky))
            _kc = (80, 220, 160) if _ki > 0 else (200, 200, 120)
            d.ellipse([_kx - 4, _ky - 4, _kx + 4, _ky + 4], fill=_kc)
            d.text((_kx, _kl_y0 + _kl_h + 3), f"Ep{_ki+1}", fill=(90, 100, 130),
                   font=font_xs, anchor="mt")
            d.text((_kx, _ky - 6), f"{_kv:.0f}", fill=_kc, font=font_xs, anchor="mb")
        if len(_kl_pts) >= 2:
            for _pi in range(len(_kl_pts) - 1):
                d.line([_kl_pts[_pi], _kl_pts[_pi + 1]], fill=(60, 180, 130), width=2)
        # Convergence annotation
        _k_drift = abs(k_per_episode[-1] - k_per_episode[0])
        d.text((_kl_x0 + _kl_w + 8, _kl_y0 + _kl_h // 2),
               f"Δk={_k_drift:.0f} N/m", fill=(120, 150, 190), font=font_xs, anchor="lm")

    ok_n = sum(1 for ep in episodes if ep.success)
    d.text((w // 2, h - 60),
           f"{ok_n}/{len(episodes)} episodes successful  ·  Dual-cut quartering  ·  Plate serving  ·  Biomimetic 5-finger grip  ·  2× Slow-Motion Cuts  ·  MuJoCo 3.x",
           fill=(180, 200, 255), font=font_xs, anchor="mm")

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
    "REGRASP":     (180, 255, 120),
    "REPOSITION2": (200, 150, 255),
    "APPROACH2":   (255, 210,  60),
    "ALIGN2":      ( 60, 190, 255),
    "CONTACT2":    (255, 140,  30),
    "SLICE2":      (255,  40,  40),
    "RETRACT2":    (100, 210, 130),
    "DONE2":       ( 80, 120,  80),
    "KNIFE_DOWN":  (255, 200,  80),
    "SWEEP":       (255, 140,  40),
    "LIFT":        (160, 255, 200),
    "FINAL":       (180, 255, 200),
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
              cut2_fired=False, slo_mo=False,
              cut_t=None, cut2_t=None,
              phase_history=None, force_hist=None, cut_stars=0,
              impact_g=0.0, blade_tilt_deg=0.0, blade_gyro_dps=0.0,
              cut_quality=0.0, ft_contacts=None, wrist_corr=0.0,
              left_stab=False,
              gh_forces=None, knife_slip_mm=0.0,
              material_k=0.0, material_conf=0.0, slice_adapted=False,
              tear_level: int = 0, crack_front_mm: float = 0.0,
              front_width_mm: float = 0.0, local_release_prob: float = 0.0,
              front_speed_mm_s: float = 0.0, front_accel_mm_s2: float = 0.0):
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
    # Blade accelerometer — peak G shown orange when ≥ 5 G (significant impact)
    _g_col = (255, 130, 40) if impact_g >= 5.0 else (120, 140, 180)
    d.text((x0, y0 + 193), f"Accel:   {impact_g:5.1f} G",  fill=_g_col, font=fxs)
    # Blade tilt (framequat) — red when > 8° (blade veering off vertical)
    _tilt_col = (255, 80, 60) if blade_tilt_deg > 8.0 else (100, 200, 160)
    d.text((x0, y0 + 206), f"Tilt:    {blade_tilt_deg:5.1f}°", fill=_tilt_col, font=fxs)
    # Blade gyro (angular velocity) — orange if rotating >30°/s during cut
    _gyro_col = (255, 150, 40) if blade_gyro_dps > 30.0 else (90, 130, 180)
    d.text((x0, y0 + 219), f"Gyro:  {blade_gyro_dps:6.1f}°/s", fill=_gyro_col, font=fxs)
    # Cut quality: pre-computed composite score (tilt, gyro, force, speed)
    _cut_qual = int(cut_quality)
    _qual_col = (100, 220, 120) if _cut_qual >= 80 else (255, 200, 60) if _cut_qual >= 50 else (220, 80, 60)
    if phase in ("CONTACT", "SLICE", "CONTACT2", "SLICE2") and _cut_qual > 0:
        d.text((x0, y0 + 232), f"Quality: {_cut_qual:3d}%", fill=_qual_col, font=fxs)

    # ── Per-finger handle grip forces (physics closed-loop, gh_touch sensors) ──
    _ft_y = y0 + 245
    d.text((x0, _ft_y), "GRIP FORCE (N)", fill=(140, 150, 190), font=fxs)
    _gh_vals  = gh_forces if gh_forces else [0.0] * 5
    _gh_names = ["Idx", "Mid", "Rng", "Pky", "Thm"]
    _GH_BAR_MAX = 120.0   # N full-scale for bar display
    for _fi, (_gn, _gv) in enumerate(zip(_gh_names, _gh_vals)):
        _gy = _ft_y + 11 + _fi * 11
        _gf = float(np.clip(_gv / _GH_BAR_MAX, 0.0, 1.0))
        _gc = (int(60 + 195 * _gf), int(220 - 100 * _gf), int(100 - 40 * _gf))
        d.text((x0, _gy), _gn, fill=(120, 130, 160), font=fxs)
        _bx0, _bw = x0 + 22, 56
        d.rectangle([_bx0, _gy, _bx0 + _bw, _gy + 8], fill=(18, 18, 30))
        if _gf > 0:
            d.rectangle([_bx0, _gy, _bx0 + int(_bw * _gf), _gy + 8], fill=_gc)
        d.text((_bx0 + _bw + 3, _gy + 4), f"{_gv:.0f}", fill=_gc, font=fxs, anchor="lm")
    # Knife axial slip indicator
    _kslip_y = _ft_y + 11 + 5 * 11
    if abs(knife_slip_mm) > 0.3:
        _ks_col = (255, 160, 40) if abs(knife_slip_mm) > 2.0 else (80, 200, 220)
        d.text((x0, _kslip_y), f"Slip {knife_slip_mm:+.1f}mm", fill=_ks_col, font=fxs)
    else:
        d.text((x0, _kslip_y), "Grip locked", fill=(60, 180, 100), font=fxs)

    # Wrist compliance indicator (04-Control feedback)
    if abs(wrist_corr) > 0.005 and phase in ("CONTACT", "SLICE", "CONTACT2", "SLICE2"):
        _wc_col = (255, 160, 60) if abs(wrist_corr) > 0.04 else (120, 200, 255)
        d.text((x0, _ft_y + 13), f"Wrist Δ {wrist_corr:+.3f}r", fill=_wc_col, font=fxs)

    # Left arm bimanual stabilization indicator
    if left_stab:
        _ls_col = (80, 220, 180)
        d.text((x0, _ft_y + 26), "LEFT: STABILIZING", fill=_ls_col, font=fxs)

    # ── Contact force mini-chart (lower-left panel) ───────────────────
    # Placed below the grip-force rows (last row at _ft_y+11+5*11 = y0+311)
    _fc_x0, _fc_y0 = x0, y0 + 328
    _fc_w,  _fc_h  = 150, 52
    _FMAX_CHART = 280.0
    d.text((_fc_x0, _fc_y0 - 12), "CONTACT FORCE (N)", fill=(110, 90, 160), font=fxs)
    d.rectangle([_fc_x0, _fc_y0, _fc_x0 + _fc_w, _fc_y0 + _fc_h], fill=(12, 10, 22))
    d.line([(_fc_x0, _fc_y0 + _fc_h // 2), (_fc_x0 + _fc_w, _fc_y0 + _fc_h // 2)],
           fill=(28, 24, 48), width=1)
    if force_hist:
        cols_f: dict = {}
        for ft, fn in force_hist:
            ci = int(_fc_w * min(ft, EPISODE_DUR) / EPISODE_DUR)
            cols_f[ci] = max(cols_f.get(ci, 0.0), fn)
        peak_f = max(fn for fn in cols_f.values()) if cols_f else 0.0
        for ci, fn in sorted(cols_f.items()):
            fh_px = int(_fc_h * min(fn / _FMAX_CHART, 1.0))
            if fh_px > 0:
                fc = (255, 100, 50) if fn > 30 else (60, 140, 255)
                d.line([(_fc_x0 + ci, _fc_y0 + _fc_h - fh_px),
                        (_fc_x0 + ci, _fc_y0 + _fc_h)], fill=fc)
        if peak_f > 0:
            py = _fc_y0 + _fc_h - int(_fc_h * min(peak_f / _FMAX_CHART, 1.0))
            d.text((_fc_x0 + _fc_w + 3, py), f"{peak_f:.0f}",
                   fill=(160, 130, 220), font=fxs, anchor="lm")

    # ── Material stiffness estimator display ─────────────────────────
    _me_y = _fc_y0 + _fc_h + 16
    if material_conf > 0.0:
        _mc = (80, 220, 160) if material_conf >= 0.5 else (180, 180, 100)
        d.text((_fc_x0, _me_y - 12), "MATERIAL ID", fill=(90, 80, 140), font=fxs)
        d.text((_fc_x0, _me_y), f"k: {material_k:.0f} N/m", fill=_mc, font=fxs)
        d.text((_fc_x0 + 80, _me_y), f"cf:{material_conf*100:.0f}%", fill=_mc, font=fxs)
        _sa_col = (100, 200, 255) if slice_adapted else (90, 90, 110)
        d.text((_fc_x0, _me_y + 11),
               "ADAPTED" if slice_adapted else "nominal",
               fill=_sa_col, font=fxs)

    # ── Fracture front panel (continuous local-front tracking) ────────
    _tf_y = _me_y + 30
    _D_MAX_MM = 12.0
    if (crack_front_mm > 0.05 or tear_level > 0) and phase in ("CONTACT", "SLICE"):
        _cf_frac = float(np.clip(crack_front_mm / _D_MAX_MM, 0.0, 1.0))
        # Colour gradient: yellow (rind) → orange → red (flesh)
        _cf_r = int(220 + 35 * _cf_frac)
        _cf_g = int(210 - 160 * _cf_frac)
        _cf_col = (_cf_r, _cf_g, 40)
        # Row 0: section label
        d.text((_fc_x0, _tf_y - 12), "FRACTURE FRONT", fill=(90, 80, 140), font=fxs)
        # Row 1: crack front depth + depth bar
        d.text((_fc_x0, _tf_y), f"DEPTH  {crack_front_mm:4.1f} mm", fill=_cf_col, font=fxs)
        _bar_full = _fc_w
        _bar_done = int(_bar_full * _cf_frac)
        d.rectangle([_fc_x0, _tf_y + 13, _fc_x0 + _bar_done, _tf_y + 14],
                    fill=_cf_col)
        d.rectangle([_fc_x0 + _bar_done, _tf_y + 13, _fc_x0 + _bar_full, _tf_y + 14],
                    fill=(35, 28, 55))
        # Row 2: active process zone width
        _wz_col = (120, 180, 255) if front_width_mm > 0.5 else (70, 70, 100)
        d.text((_fc_x0, _tf_y + 17), f"ZONE   {front_width_mm:4.1f} mm", fill=_wz_col, font=fxs)
        # Row 3: local release probability bar
        _prob_col = (255, int(210 - 160 * local_release_prob), 40)
        _prob_w   = int(_bar_full * local_release_prob)
        d.text((_fc_x0, _tf_y + 30), f"PROB   {local_release_prob * 100:4.0f}%", fill=_prob_col, font=fxs)
        d.rectangle([_fc_x0, _tf_y + 43, _fc_x0 + _prob_w, _tf_y + 45],
                    fill=_prob_col)
        d.rectangle([_fc_x0 + _prob_w, _tf_y + 43, _fc_x0 + _bar_full, _tf_y + 45],
                    fill=(35, 28, 55))
        # Row 4: crack front speed + acceleration direction indicator
        _spd_col = (255, 200, 60) if front_speed_mm_s > 5.0 else (120, 200, 160)
        _acc_sym = "↑+" if front_accel_mm_s2 > 20.0 else (
                   "↓-" if front_accel_mm_s2 < -20.0 else "→ ")
        _acc_col = (255, 110, 50) if front_accel_mm_s2 > 20.0 else (
                   (80, 160, 255) if front_accel_mm_s2 < -20.0 else (130, 130, 150))
        d.text((_fc_x0, _tf_y + 49),
               f"SPD  {front_speed_mm_s:5.1f} mm/s", fill=_spd_col, font=fxs)
        d.text((_fc_x0 + 108, _tf_y + 49), _acc_sym, fill=_acc_col, font=fxs)

    # ── Top-right badge ───────────────────────────────────────────────
    d.text((cw - 16, 16), "15 DOF · 5-Finger · MCP+PIP+DIP",
           fill=(190, 210, 255), font=fxs, anchor="rt")
    # ── Overhead inset label (lower-right, above inset) ──────────────
    _ins_x = cw - 240 - 8
    _ins_y_top = ch - 135 - 62
    d.text((_ins_x + 2, _ins_y_top - 15), "TOP VIEW",
           fill=(120, 130, 180), font=fxs)

    # ── Bottom: phase timeline ────────────────────────────────────────
    tl_x0, tl_y0 = 20, ch - 28
    tl_w, tl_h   = cw - 40, 14
    d.rectangle([tl_x0, tl_y0, tl_x0 + tl_w, tl_y0 + tl_h], fill=(20, 20, 35))
    # Phase-segmented fill: each completed phase drawn as a distinct coloured strip
    if phase_history:
        for _i, (_ts, _ph) in enumerate(phase_history):
            _te = phase_history[_i + 1][0] if _i + 1 < len(phase_history) else t
            _x1 = tl_x0 + int(tl_w * max(float(_ts), 0.0) / EPISODE_DUR)
            _x2 = tl_x0 + int(tl_w * min(float(_te), EPISODE_DUR) / EPISODE_DUR)
            _col = _PHASE_COLORS.get(_ph, (100, 100, 120))
            _is_past = _i + 1 < len(phase_history)
            _seg_col = tuple(int(c * (0.68 if _is_past else 1.0)) for c in _col)
            if _x2 > _x1:
                d.rectangle([_x1, tl_y0, _x2, tl_y0 + tl_h], fill=_seg_col)
                if _x2 - _x1 >= 24:
                    d.text(((_x1 + _x2) // 2, tl_y0 + tl_h // 2),
                           _ph[:5], fill=(0, 0, 0), font=fxs, anchor="mm")
    else:
        fill_w = int(tl_w * min(t / EPISODE_DUR, 1.0))
        if fill_w:
            d.rectangle([tl_x0, tl_y0, tl_x0 + fill_w, tl_y0 + tl_h], fill=phase_col)
    for mark_t in [1, 2, 3, 4, 5]:
        mx = tl_x0 + int(tl_w * mark_t / EPISODE_DUR)
        d.line([(mx, tl_y0), (mx, tl_y0 + tl_h)], fill=(80, 80, 110), width=1)
        d.text((mx, tl_y0 - 2), f"{mark_t}s", fill=(100, 110, 140), font=fxs, anchor="mb")
    if cut_t is not None:
        cx = tl_x0 + int(tl_w * cut_t / EPISODE_DUR)
        d.line([(cx, tl_y0 - 3), (cx, tl_y0 + tl_h + 1)], fill=(255, 90, 50), width=2)
        d.text((cx, tl_y0 - 14), "✂1", fill=(255, 90, 50), font=fxs, anchor="mb")
        d.text((cx, tl_y0 - 2), f"{cut_t:.2f}s", fill=(255, 120, 80), font=fxs, anchor="mb")
    if cut2_t is not None:
        cx = tl_x0 + int(tl_w * cut2_t / EPISODE_DUR)
        d.line([(cx, tl_y0 - 3), (cx, tl_y0 + tl_h + 1)], fill=(255, 60, 200), width=2)
        d.text((cx, tl_y0 - 14), "✂2", fill=(255, 60, 200), font=fxs, anchor="mb")
        d.text((cx, tl_y0 - 2), f"{cut2_t:.2f}s", fill=(255, 100, 220), font=fxs, anchor="mb")

    # ── Centre overlays ───────────────────────────────────────────────
    if phase == "FINAL":
        d.text((cw // 2, ch - 55), "✦ SERVED ✦",
               fill=(100, 255, 160), font=font, anchor="mm")
    elif phase in ("SWEEP", "LIFT"):
        d.text((cw // 2, ch - 55), "✦ PLATING ✦",
               fill=(255, 180, 100), font=font, anchor="mm")
    elif phase == "KNIFE_DOWN":
        d.text((cw // 2, ch - 55), "✦ KNIFE DOWN ✦",
               fill=(255, 220, 80), font=font, anchor="mm")
    elif cut2_fired:
        d.text((cw // 2, ch - 55), "✦ QUARTER CUT ✦",
               fill=(255, 60, 200), font=font, anchor="mm")
    elif cut_fired:
        d.text((cw // 2, ch - 55), "✦ CUT EXECUTED ✦",
               fill=(255, 90, 50), font=font, anchor="mm")
    if failure:
        d.text((cw // 2, ch - 55), f"FAIL: {failure}",
               fill=(255, 40, 40), font=fsm, anchor="mm")

    if slo_mo:
        d.text((cw - 16, ch - 52), "● 2× SLOW MOTION",
               fill=(255, 220, 60), font=fxs, anchor="rt")

    # Cut precision star rating — shown only on freeze frame (cut_stars > 0)
    if cut_stars > 0:
        _stars = "✦" * cut_stars + "✧" * (5 - cut_stars)
        d.text((cw // 2, 16), f"CUT PRECISION  {_stars}",
               fill=(160, 255, 180), font=fsm, anchor="mt")

    return np.array(img)


# ── Main ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps",     type=int,  default=FPS)
    ap.add_argument("--width",   type=int,  default=WIDTH)
    ap.add_argument("--height",  type=int,  default=HEIGHT)
    ap.add_argument("--collect", action="store_true",
                    help="Save per-step demo data to output/demo_ep<N>.csv")
    ap.add_argument("--seed",    type=int,  default=42,
                    help="RNG seed for watermelon position offsets (default 42)")
    args = ap.parse_args()
    # Re-generate WM offsets with caller-specified seed
    if args.seed != 42:
        _rng2 = np.random.default_rng(args.seed)
        global WM_OFFSETS
        WM_OFFSETS = [(0.0, 0.0)] + [
            (round(float(dx), 3), round(float(dy), 3))
            for dx, dy in zip(
                _rng2.uniform(-0.045, 0.000, N_EPISODES - 1),
                _rng2.uniform(0.005, 0.025, N_EPISODES - 1),
            )
        ]
    w, h, fps = args.width, args.height, args.fps

    print(f"Loading scene: {_SCENE}")
    model = mujoco.MjModel.from_xml_path(str(_SCENE))
    data  = mujoco.MjData(model)
    model.vis.global_.offwidth  = w
    model.vis.global_.offheight = h

    renderer = mujoco.Renderer(model, height=h, width=w)

    # Overhead tactical inset (top-down view of table + arm)
    _INSET_W, _INSET_H = 240, 135
    _iy0_ins = h - _INSET_H - 62
    _ix0_ins = w - _INSET_W - 8
    renderer_top = mujoco.Renderer(model, height=_INSET_H, width=_INSET_W)
    cam_top = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam_top)
    cam_top.lookat[:] = np.array([0.40, -0.25, 0.65])
    cam_top.elevation = -89.0
    cam_top.azimuth   = 0.0
    cam_top.distance  = 1.10

    # Sensor addresses
    sn = mujoco.mjtObj.mjOBJ_SENSOR
    def _sadr(name): return model.sensor_adr[mujoco.mj_name2id(model, sn, name)]
    adr_bpos    = _sadr("blade_pos")
    adr_wpos    = _sadr("wm_pos")
    adr_bvel    = _sadr("blade_vel")
    adr_baccel  = _sadr("blade_accel")  # 3-axis accelerometer — peak G during impact
    adr_bgyro   = _sadr("blade_gyro")   # gyro — blade angular velocity (rad/s)
    adr_bori    = _sadr("blade_ori")    # framequat — blade orientation quaternion
    adr_blinv   = _sadr("blade_linv")   # framelinvel — blade world-frame linear velocity
    adr_btouch  = _sadr("blade_touch")
    adr_left    = _sadr("left_pos")     # wm_half_L centre (for second-cut approach)
    # Fingertip tactile sensor addresses (distal phalanx — external contact)
    adr_ft = [_sadr(n) for n in ("ft_touch_index", "ft_touch_middle",
                                   "ft_touch_ring",  "ft_touch_pinky",
                                   "ft_touch_thumb")]
    # Handle grip sensors (proximal phalanx contact with knife_handle, contype=2)
    adr_gh = [_sadr(n) for n in ("gh_touch_index", "gh_touch_middle",
                                   "gh_touch_ring",  "gh_touch_pinky",
                                   "gh_touch_thumb")]
    # Knife axial-slip joint (1-DOF compliance: resisted by finger friction + spring)
    _jid_kslip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knife_slide_z")
    _qa_kslip  = model.jnt_qposadr[_jid_kslip]

    # Blade geom IDs for direct contact-force sampling
    _blade_edge_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "blade_edge_trigger")
    _blade_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "blade_geom")
    _blade_rgba0   = model.geom_rgba[_blade_geom_id].copy()   # original blade colour for glow reset
    _fbuf = np.zeros(6)   # reusable buffer for mj_contactForce

    # Juice splash geom IDs (hidden by default; shown briefly at each cut)
    _geom_t = mujoco.mjtObj.mjOBJ_GEOM
    _juice_ids_cut1 = [
        mujoco.mj_name2id(model, _geom_t, n)
        for n in ("wm_left_juice1", "wm_left_juice2", "wm_left_juice3", "wm_left_juice4")
        if mujoco.mj_name2id(model, _geom_t, n) != -1
    ]
    _juice_ids = [
        mujoco.mj_name2id(model, _geom_t, n)
        for n in ("wm_qA_juice1", "wm_qA_juice2", "wm_qA_juice3", "wm_qA_juice4",
                  "wm_qA_juice5", "wm_qA_juice6",
                  "wm_qB_juice1", "wm_qB_juice2", "wm_qB_juice3", "wm_qB_juice4")
        if mujoco.mj_name2id(model, _geom_t, n) != -1
    ]

    # Store original juice geom positions for per-episode animation reset
    _juice_pos0_cut1 = (np.vstack([model.geom_pos[jid].copy() for jid in _juice_ids_cut1])
                        if _juice_ids_cut1 else np.zeros((0, 3)))
    _juice_pos0_cut2 = (np.vstack([model.geom_pos[jid].copy() for jid in _juice_ids])
                        if _juice_ids else np.zeros((0, 3)))
    # Juice: pre-compute unit outward directions; actual velocity set per-episode
    # based on measured blade contact force so spray intensity mirrors physics.
    _JUICE_SPEED_BASE = 0.32   # m/s at reference force 150 N (scales up to 2.5×)
    _JUICE_GRAVITY    = 9.81   # m/s² downward (body-z ≈ world-z for welded bodies)
    _juice_dir_cut1 = (np.array([pos / (np.linalg.norm(pos) + 1e-9)
                                 for pos in _juice_pos0_cut1])
                       if len(_juice_pos0_cut1) else np.zeros((0, 3)))
    _juice_dir_cut2 = (np.array([pos / (np.linalg.norm(pos) + 1e-9)
                                 for pos in _juice_pos0_cut2])
                       if len(_juice_pos0_cut2) else np.zeros((0, 3)))
    # Per-episode mutable velocity arrays (reset each episode, updated at cut time)
    _juice_vel1 = np.zeros_like(_juice_dir_cut1)
    _juice_vel2 = np.zeros_like(_juice_dir_cut2)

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
    cam.lookat[:]  = _CAM_MAIN["lookat"]
    cam.distance   = _CAM_MAIN["dist"]
    cam.azimuth    = _CAM_MAIN["az"]
    cam.elevation  = _CAM_MAIN["el"]

    cut        = CutTriggerRobot(model, data)
    arm        = RobotArmController(ArmConfig())
    run_log    = RunLogger()
    feedback   = FeedbackController(model)   # 04-Control: Jacobian feedback
    estimator  = MaterialEstimator()         # online material stiffness identification

    dt        = model.opt.timestep
    step_skip = max(1, round(1.0 / (fps * dt)))
    n_steps   = round(EPISODE_DUR / dt)

    writer = imageio.get_writer(str(_VIDEO), fps=fps, codec="libx264", quality=8)

    # Per-episode final stiffness estimate — plotted in summary card learning curve
    _k_per_episode: list[float] = []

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
        for _i, _jid in enumerate(_juice_ids_cut1):   # hide + reset positions at episode start
            model.geom_rgba[_jid, 3] = 0.0
            model.geom_pos[_jid] = _juice_pos0_cut1[_i].copy()
        for _i, _jid in enumerate(_juice_ids):
            model.geom_rgba[_jid, 3] = 0.0
            model.geom_pos[_jid] = _juice_pos0_cut2[_i].copy()
        # Reset per-episode mutable juice velocities
        _juice_vel1[:] = 0.0
        _juice_vel2[:] = 0.0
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
        touch_N         = 0.0
        # Second-cut tracking
        _done_reached_t   = None
        cut2_frame        = False
        cut2_t            = None
        _align2_start_t   = None
        _retract2_start_t = None
        # REGRASP tracking
        _regrasp_start_t  = None
        # Material estimator: hard reset ep0; soft reset (warm-start) for ep>0.
        # Cross-episode learning: k from ep N seeds ep N+1 — trial-to-trial adaptation.
        if ep == 0:
            estimator.reset()
        else:
            estimator.soft_reset()
        _slice_adapted    = False
        _material_k       = estimator.stiffness_Npm
        _material_conf    = 0.0
        # Serve tracking
        _serve_triggered    = False
        _serve_anim_start_t = None
        _qA_serve_start_pos = None
        _knife_down_start_t = None
        _lift_start_t       = None
        _slice_start_t      = None   # for cut zoom
        _slice2_start_t     = None
        # Juice splash countdowns (render frames remaining per cut)
        _juice1_countdown = 0   # cut1 (half-cut juice on wm_half_L)
        _juice_countdown  = 0   # cut2 (quarter juice)
        # Split animation countdowns (03-Task Design: pieces slide apart)
        _SPLIT_DUR = 14     # render frames for split animation
        _split1_countdown = 0
        _split2_countdown = 0
        # A2 – bimanual stabilisation: left arm reacts to watermelon drift
        _wm_stab_ref: np.ndarray | None = None
        # A1 – closed-loop grip servo (physics-grounded): prox phalanx gh_touch sensors
        # drive MCP targets to maintain per-finger contact force.
        # Baseline target scales with blade load: tighter grip when cutting harder.
        _GH_BASE_N   = 10.0    # N per finger baseline (light grip)
        _GH_CUT_K    = 0.12    # additional N per N of blade_touch during cut
        _GH_SERVO_K  = 0.00012 # rad / N / step (conservative to avoid oscillation)
        # Per-episode grip force readings (from gh_touch sensors, prox phalanges)
        gh_forces    = [0.0] * 5
        knife_slip_mm = 0.0
        # Impact G-force tracking (from blade_accel sensor)
        _peak_impact_g   = 0.0
        blade_accel_g    = 0.0
        # Blade tilt tracking (from blade_ori framequat)
        blade_tilt_deg   = 0.0
        # Blade gyro (angular velocity — should stay low during precision cut)
        blade_gyro_dps   = 0.0
        # Left arm max-reach toward WM direction: lsp=-1.05 (forward reach), lsr=-0.06 (min
        # roll, arm rotates maximally toward robot right), lsy=-1.50 (shoulder yawed toward
        # WM side), lel=-1.10 (elbow bent to extend palm forward).  Wrist reaches [0.24,
        # 0.09, 0.93], the closest feasible point to WM from the left arm's workspace.
        _LEFT_GUARD = np.array([-1.05, -0.06, -1.50, -1.10, 0.00], dtype=float)
        # Data collection
        ep_data: list = []
        # Phase-history and force-history for HUD segmented timeline and force chart
        _phase_history_hud: list = [(0.0, "APPROACH")]  # seed first phase
        _prev_phase_hud: str     = "APPROACH"
        _force_hist_hud: list    = []   # [(t_sim, touch_N)] sampled at render rate

        # Fingertip tactile readings (05-Dexterity: distal external contact)
        ft_contacts = [0.0] * 5
        # Wrist compliance correction (04-Control feedback)
        _wrist_corr = 0.0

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
            # Accelerometer: peak G during contact/slice phases
            blade_accel_g = float(np.linalg.norm(sd[adr_baccel:adr_baccel + 3])) / 9.81
            if arm.phase in ("CONTACT", "SLICE", "CONTACT2", "SLICE2"):
                _peak_impact_g = max(_peak_impact_g, blade_accel_g)
            # Gyro: blade angular velocity magnitude (deg/s) — ideally near zero during slice
            blade_gyro_dps = float(np.linalg.norm(sd[adr_bgyro:adr_bgyro + 3])) * (180.0 / np.pi)
            # Blade orientation: compute tilt from world-Z (ideal = blade vertical)
            _bq = sd[adr_bori:adr_bori + 4]  # quaternion [w, x, y, z]
            _bq = _bq / (np.linalg.norm(_bq) + 1e-9)
            _bz_world = np.array([
                2*(_bq[1]*_bq[3] + _bq[0]*_bq[2]),
                2*(_bq[2]*_bq[3] - _bq[0]*_bq[1]),
                _bq[0]**2 - _bq[1]**2 - _bq[2]**2 + _bq[3]**2
            ])
            blade_tilt_deg = float(np.degrees(np.arccos(np.clip(abs(_bz_world[2]), 0, 1))))

            # During second-cut and serve phases, arm uses the half position as the target
            _second_phase = arm.phase in (
                "REGRASP", "REPOSITION2", "APPROACH2", "ALIGN2", "CONTACT2",
                "SLICE2", "RETRACT2", "DONE2", "KNIFE_DOWN", "SWEEP", "LIFT", "FINAL",
            )
            _arm_target_xyz = half_xyz if _second_phase else wm_xyz
            _hud_dist       = blade_dist2 if _second_phase else blade_dist

            # Keep arm controller's material state current (drives adaptive REGRASP angle)
            arm.set_material_state(_material_k, _material_conf)

            # Arm controller → ctrl[0:5]
            wrist_q = float(data.qpos[qa_rw])
            target = arm.ctrl_target(t_sim, blade_xyz=blade_xyz, wm_xyz=_arm_target_xyz,
                                     wrist_q=wrist_q, touch_N=touch_N)
            data.ctrl[:5] = target

            # ── 04 Control: Jacobian feedback correction in ALIGN phases ──────
            # Servo blade XY position toward the actual (randomised) WM location.
            # Z is left to the nominal trajectory; only XY error is corrected.
            if arm.phase in ("ALIGN", "ALIGN2"):
                _fb_target = np.array([_arm_target_xyz[0], _arm_target_xyz[1],
                                       blade_xyz[2]])
                data.ctrl[:5] = feedback.servo(model, data, _fb_target, data.ctrl[:5])

            # Progressive blade penetration visualisation (deformation proxy)
            if arm.phase in ("CONTACT", "SLICE") and not cut.cut_fired:
                cut.update_blade_penetration(model, data, blade_xyz[2], wm_xyz[2],
                                             blade_force_n=touch_N,
                                             blade_vel_ms=blade_speed_ms,
                                             k_wm=_material_k,
                                             blade_tilt_deg=blade_tilt_deg)
                # Material stiffness identification from contact force + depth
                _pen_depth = max(0.0, float(wm_xyz[2]) + 0.09 - float(blade_xyz[2]))
                _material_k    = estimator.update(_pen_depth, touch_N)
                _material_conf = estimator.confidence

            # ── 05 Dexterity: wrist tilt compliance in CONTACT/SLICE phases ───
            # Active impedance: correct wrist yaw based on blade X-tilt from framequat.
            # bz_world[0] > 0 means blade tilts toward +world_X → negative yaw correction.
            if arm.phase in ("CONTACT", "SLICE", "CONTACT2", "SLICE2"):
                _wrist_corr = float(np.clip(-_bz_world[0] * 0.22, -0.09, 0.09))
                data.ctrl[4] = float(np.clip(data.ctrl[4] + _wrist_corr, -2.556, 2.556))
            else:
                _wrist_corr = 0.0

            # ── 05 Dexterity: read tactile sensors ────────────────────────────
            ft_contacts  = [float(sd[adr]) for adr in adr_ft]
            gh_forces    = [float(sd[adr]) for adr in adr_gh]
            knife_slip_mm = float(data.qpos[_qa_kslip]) * 1000.0  # +ve = toward wrist

            # Biomimetic rolling grip: wave closure during APPROACH; open hand for sweep
            if arm.phase == "APPROACH":
                data.ctrl[15:30] = _biomimetic_grip_ctrl(t_sim, blade_dist_m=blade_dist)
            elif arm.phase == "REGRASP":
                # In-hand knife reorientation: sensor-driven per-finger differential release.
                # Fingers under high grip force open more (load redistribution); low-force
                # fingers open less — each finger's MCP is controlled independently.
                if _regrasp_start_t is None:
                    _regrasp_start_t = t_sim
                _rg_frac = float(np.clip((t_sim - _regrasp_start_t) / ArmConfig().regrasp_dur, 0.0, 1.0))
                _gh_mean = max(sum(gh_forces) / 5.0, 1.0)
                if _rg_frac < 0.35:
                    _rg_a = _ss(_rg_frac / 0.35)
                    for _fi in range(5):
                        _load_ratio = float(np.clip(gh_forces[_fi] / _gh_mean, 0.4, 2.0))
                        _open_fi = 0.28 * _rg_a * _load_ratio
                        # MCP — each finger independently
                        _ci_mcp = 15 + _fi * 3
                        data.ctrl[_ci_mcp] = _GRIP_CLOSE[_fi*3] + _GRIP_OPEN[_fi*3] * _open_fi
                        # PIP / DIP follow proportionally
                        data.ctrl[_ci_mcp + 1] = _GRIP_CLOSE[_fi*3+1] + _GRIP_OPEN[_fi*3+1] * 0.28 * _rg_a
                        data.ctrl[_ci_mcp + 2] = _GRIP_CLOSE[_fi*3+2] + _GRIP_OPEN[_fi*3+2] * 0.28 * _rg_a
                elif _rg_frac < 0.65:
                    data.ctrl[15:30] = _GRIP_CLOSE + _GRIP_OPEN * 0.28
                else:
                    _rg_a = _ss((_rg_frac - 0.65) / 0.35)
                    _open_mid = _GRIP_CLOSE + _GRIP_OPEN * 0.28
                    data.ctrl[15:30] = _open_mid * (1.0 - _rg_a) + _GRIP_CLOSE * _rg_a
            elif arm.phase == "KNIFE_DOWN":
                # Gradually open fingers (releasing knife) as arm descends
                if _knife_down_start_t is None:
                    _knife_down_start_t = t_sim
                _kd_alpha = _ss(float(np.clip((t_sim - _knife_down_start_t) / 0.70, 0.0, 1.0)))
                _flat_hand = _GRIP_OPEN * 0.55  # flat open palm
                data.ctrl[15:30] = _GRIP_CLOSE * (1.0 - _kd_alpha) + _flat_hand * _kd_alpha
            elif arm.phase in ("SWEEP", "LIFT"):
                data.ctrl[15:30] = _GRIP_OPEN * 0.55  # open flat hand for pushing
            elif arm.phase == "FINAL":
                data.ctrl[15:30] = _GRIP_OPEN * 0.35  # relaxed open hand in final presentation
            else:
                data.ctrl[15:30] = _GRIP_CLOSE

            # A1 – closed-loop grip servo: gh_touch (prox phalanx ↔ handle) drives
            # each finger's MCP target independently.  Target grip force scales with
            # blade_touch so the hand tightens physically as cutting load increases.
            # Runs during all grip-active phases (not during APPROACH / open-hand phases).
            if arm.phase not in ("APPROACH", "KNIFE_DOWN", "SWEEP", "LIFT", "FINAL"):
                _blade_load  = max(0.0, float(sd[adr_btouch]) - 5.0)
                _gh_target_n = min(_GH_BASE_N + _GH_CUT_K * _blade_load, 55.0)
                for fi, adr in enumerate(adr_gh):
                    gh_n = float(sd[adr])
                    ci   = 15 + fi * 3          # MCP ctrl index for this finger
                    og   = float(_GRIP_OPEN[fi * 3])   # open value (±)
                    # delta > 0: over-gripping → open; delta < 0: under-gripping → close
                    delta = float(np.clip(
                        (gh_n - _gh_target_n) * _GH_SERVO_K, -0.006, 0.006))
                    if og >= 0:   # 4 fingers: ctrl 0=gripped, higher=open
                        data.ctrl[ci] = float(np.clip(
                            data.ctrl[ci] + delta, 0.0, abs(og) * 0.18))
                    else:         # thumb: ctrl 0=gripped, more negative=open
                        data.ctrl[ci] = float(np.clip(
                            data.ctrl[ci] - delta, og * 0.18, 0.0))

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
                    _done_reached_t = t_sim
                    cut.prepare_second_cut(model)
                    # Apply material-identified adaptations for second cut:
                    #   slice_dur: longer for harder material
                    #   slice_arc[0]: deeper shoulder pitch for harder material
                    _mult = estimator.slice_dur_multiplier()
                    arm._cfg.slice_dur  = ArmConfig().slice_dur * _mult
                    _k_norm = estimator.stiffness_Npm / 2200.0
                    _arc_delta = float(np.clip((_k_norm - 1.0) * 0.10, -0.07, 0.07))
                    arm._cfg.slice_arc  = list(ArmConfig().slice_arc)
                    arm._cfg.slice_arc[0] = ArmConfig().slice_arc[0] + _arc_delta
                    _slice_adapted = abs(_mult - 1.0) > 0.05 or abs(_arc_delta) > 0.01
                    arm.notify_reposition(t_sim)   # → REGRASP → REPOSITION2
                elif arm.phase == "REGRASP" and _regrasp_start_t is None:
                    _regrasp_start_t = t_sim
                elif arm.phase == "SLICE" and _slice_start_t is None:
                    _slice_start_t = t_sim
                elif arm.phase == "SLICE2" and _slice2_start_t is None:
                    _slice2_start_t = t_sim
                elif arm.phase == "LIFT" and _lift_start_t is None:
                    _lift_start_t = t_sim
                _prev_phase = arm.phase
                # Record transition for segmented HUD timeline
                if arm.phase != _prev_phase_hud:
                    _phase_history_hud.append((t_sim, arm.phase))
                    _prev_phase_hud = arm.phase

            # Trigger sweep sequence once DONE2 is reached
            if arm.phase == "DONE2" and not _serve_triggered and cut.cut2_fired:
                arm.notify_sweep(t_sim)
                _serve_triggered = True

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
            elif arm.phase in ("DONE", "REGRASP", "REPOSITION2", "APPROACH2"):
                _lean = 0.0
            elif arm.phase in ("ALIGN2", "CONTACT2", "SLICE2") and _align2_start_t is not None:
                _elapsed_a2 = t_sim - _align2_start_t
                _lean = -_LEAN_MAX * _ss(min(_elapsed_a2 / _LEAN_ADUR, 1.0))
            elif arm.phase == "RETRACT2" and _retract2_start_t is not None:
                _elapsed_r2 = t_sim - _retract2_start_t
                _lean = -_LEAN_MAX * (1.0 - _ss(_elapsed_r2 / _LEAN_RDUR))
            elif arm.phase in ("KNIFE_DOWN", "SWEEP"):
                _lean = -0.14   # slight forward lean to reach the piece
            elif arm.phase in ("LIFT", "FINAL"):
                _lean = -0.07   # slight bow during presentation
            else:
                _lean = 0.0

            # Waist: hold yaw/roll at 0, apply lean on pitch (ctrl[6])
            data.ctrl[5]  = 0.0    # waist yaw
            data.ctrl[6]  = _lean  # waist pitch (lean)
            data.ctrl[7]  = 0.0    # waist roll

            # Head pitch gaze: robot looks down toward watermelon as cut approaches.
            # Negative pitch = look down (FF Master convention confirmed by joint limits).
            if arm.phase in ("APPROACH", "REGRASP", "REPOSITION2", "APPROACH2"):
                _head_pitch = -0.10
            elif arm.phase in ("ALIGN", "CONTACT", "SLICE", "ALIGN2", "CONTACT2", "SLICE2"):
                _head_pitch = -0.28
            elif arm.phase in ("KNIFE_DOWN", "SWEEP"):
                _head_pitch = -0.24   # watch the piece being swept to plate
            elif arm.phase in ("LIFT", "FINAL"):
                _head_pitch = -0.12   # gaze toward the served plate
            elif arm.phase == "RETRACT" and _retract_start_t is not None:
                _elapsed_r = t_sim - _retract_start_t
                _head_pitch = -0.28 * (1.0 - _ss(_elapsed_r / _LEAN_RDUR))
            elif arm.phase == "RETRACT2" and _retract2_start_t is not None:
                _elapsed_r2 = t_sim - _retract2_start_t
                _head_pitch = -0.28 * (1.0 - _ss(_elapsed_r2 / _LEAN_RDUR))
            else:
                _head_pitch = 0.0
            # Head yaw: look toward the plate (robot's right, x>0) during FINAL
            data.ctrl[8]  = 0.16 if arm.phase in ("LIFT", "FINAL") else 0.0
            data.ctrl[9]  = _head_pitch  # head pitch gaze

            # Left arm: dual-arm coordination — guard/counterbalance during cut phases,
            # relax after, present in FINAL.
            if arm.phase == "FINAL":
                _LEFT_PRESENT = np.array([-0.50, 0.45, 0.00, -0.55, 0.00], dtype=float)
                data.ctrl[10:15] = _LEFT_PRESENT
            elif arm.phase in ("ALIGN", "CONTACT", "SLICE",
                               "ALIGN2", "CONTACT2", "SLICE2"):
                # Bimanual stabilization: left arm extends maximally toward WM during cut.
                # Smooth transition over 1.0 s (shoulder yaw travels 1.5 rad — needs time).
                _g_alpha = _ss(float(np.clip(
                    (t_sim - (_align_start_t or t_sim)) / 1.00, 0.0, 1.0)))
                data.ctrl[10:15] = (_LEFT_ARM_NATURAL * (1.0 - _g_alpha)
                                    + _LEFT_GUARD * _g_alpha)
            else:
                data.ctrl[10:15] = _LEFT_ARM_NATURAL
                _wm_stab_ref = None   # reset reference when not in cut phase

            # A2 – bimanual stabilisation: left shoulder reacts to watermelon drift.
            # During CONTACT/SLICE the left arm holds guard; this adds a closed-loop
            # correction on top so that if the target object drifts, the left arm
            # adjusts pitch/roll proportionally — demonstrating reactive bimanual control.
            if arm.phase in ("CONTACT", "SLICE", "CONTACT2", "SLICE2"):
                if _wm_stab_ref is None:
                    _wm_stab_ref = _arm_target_xyz.copy()
                _wm_err = _arm_target_xyz - _wm_stab_ref
                _stab_sp = float(np.clip(-_wm_err[1] * 4.0, -0.10, 0.10))
                _stab_sr = float(np.clip( _wm_err[0] * 3.0, -0.08, 0.08))
                data.ctrl[10] = float(np.clip(data.ctrl[10] + _stab_sp, -1.2, 0.5))
                data.ctrl[11] = float(np.clip(data.ctrl[11] + _stab_sr, -0.8, 0.8))

            # Plate animation: slide quarter A to plate in sync with arm SWEEP motion
            if arm.phase in ("SWEEP", "LIFT", "FINAL") and cut.cut2_fired:
                if _serve_anim_start_t is None:
                    _serve_anim_start_t = t_sim
                    _qA_serve_start_pos = cut.get_qA_pos(data)
                _anim_elapsed = t_sim - _serve_anim_start_t
                # Animation runs for sweep_dur (1.2s) — matching arm sweep timing
                _anim_alpha = _ss(float(np.clip(_anim_elapsed / 1.20, 0.0, 1.0)))
                _new_pos = _qA_serve_start_pos + _anim_alpha * (_PLATE_POS - _qA_serve_start_pos)
                # Add slight vertical arc so piece "lifts" off the board and lands on plate
                _new_pos = _new_pos.copy()
                _new_pos[2] += 0.028 * float(np.sin(np.pi * _anim_alpha))
                cut.set_qA_weld_pos(model, data, _new_pos)

            # 03-Task Design: animate cut pieces sliding apart after each cut
            if _split1_countdown > 0:
                _sp1_alpha = _ss((_SPLIT_DUR - _split1_countdown) / max(_SPLIT_DUR - 1, 1))
                _sp1_pos = (cut._split1_R_start
                            + _sp1_alpha * (cut._split1_R_final - cut._split1_R_start))
                _sp1_pos = _sp1_pos.copy()
                _sp1_pos[2] += 0.018 * float(np.sin(np.pi * _sp1_alpha))
                cut.set_R_weld_pos(model, data, _sp1_pos)
            if _split2_countdown > 0:
                _sp2_alpha = _ss((_SPLIT_DUR - _split2_countdown) / max(_SPLIT_DUR - 1, 1))
                _sp2_pos = (cut._split2_qB_start
                            + _sp2_alpha * (cut._split2_qB_final - cut._split2_qB_start))
                _sp2_pos = _sp2_pos.copy()
                _sp2_pos[2] += 0.018 * float(np.sin(np.pi * _sp2_alpha))
                cut.set_qB_weld_pos(model, data, _sp2_pos)

            mujoco.mj_step(model, data)

            # Sum blade contact forces
            touch_N = 0.0
            for _ci in range(data.ncon):
                _c = data.contact[_ci]
                if _c.geom1 in (_blade_edge_id, _blade_geom_id) or \
                   _c.geom2 in (_blade_edge_id, _blade_geom_id):
                    mujoco.mj_contactForce(model, data, _ci, _fbuf)
                    touch_N += abs(float(_fbuf[0]))

            # First cut trigger (work-integral: needs F×v×dt ≥ threshold)
            if not cut.cut_fired and cut.step(model, data,
                                               touch_N=touch_N,
                                               blade_speed_ms=blade_speed_ms):
                cut_frame = True
                cut_t     = t_sim
                _cut1_force = max(touch_N, 1.0)   # N at moment of cut
                print(f"  CUT  at t={t_sim:.3f}s  phase={arm.phase}  "
                      f"blade-WM={blade_dist*100:.1f}cm  F={_cut1_force:.0f}N")
                arm.notify_cut(t_sim)
                ep_log.mark_success(t_sim)
                # Force-scaled ballistic juice: velocity ∝ impact force
                _fscale1 = float(np.clip(_cut1_force / 150.0, 0.6, 2.8))
                _juice_vel1[:] = _juice_dir_cut1 * (_JUICE_SPEED_BASE * _fscale1)
                for _jid in _juice_ids_cut1:
                    model.geom_rgba[_jid, 3] = 1.0
                _juice1_countdown = 50
                _split1_countdown = _SPLIT_DUR   # 03-Task: R-half slides apart

            # Second cut trigger (only once first cut is done and blade is re-enabled)
            if cut.cut_fired and not cut.cut2_fired and _done_reached_t is not None:
                if cut.step2(model, data,
                             touch_N=touch_N, blade_speed_ms=blade_speed_ms):
                    cut2_frame = True
                    cut2_t     = t_sim
                    _cut2_force = max(touch_N, 1.0)
                    print(f"  CUT2 at t={t_sim:.3f}s  phase={arm.phase}  "
                          f"blade-half={blade_dist2*100:.1f}cm  F={_cut2_force:.0f}N")
                    arm.notify_cut2(t_sim)
                    _fscale2 = float(np.clip(_cut2_force / 150.0, 0.6, 2.8))
                    _juice_vel2[:] = _juice_dir_cut2 * (_JUICE_SPEED_BASE * _fscale2)
                    for _jid in _juice_ids:
                        model.geom_rgba[_jid, 3] = 1.0
                    _juice_countdown = 50
                    _split2_countdown = _SPLIT_DUR   # 03-Task: qB slides apart

            # Posture score
            posture_rms = float(np.sqrt(np.mean(data.qpos[_POSTURE_SLICE] ** 2)))

            # Grip closure
            grip_pct = float(1.0 - np.mean(
                np.abs(data.ctrl[15:30]) / (_GRIP_OPEN_ABS + 1e-6)))
            grip_pct = float(np.clip(grip_pct, 0.0, 1.0))

            # Compute cut quality score (same formula as HUD display)
            _tq = max(0.0, 1.0 - blade_tilt_deg / 15.0)
            _gq = max(0.0, 1.0 - blade_gyro_dps / 60.0)
            _fq = max(0.0, 1.0 - max(0.0, touch_N - 200.0) / 200.0) if touch_N > 10 else 0.0
            _sq = float(np.clip(blade_speed_ms / 0.15, 0.0, 1.0))
            _cut_quality = (_tq * 0.35 + _gq * 0.30 + _fq * 0.20 + _sq * 0.15) * 100.0

            # Logging (only track failures for the first 6 s; second cut is bonus)
            fail = ep_log.step(t_sim, arm.phase, blade_dist, touch_N, posture_rms,
                               cut_quality=_cut_quality)
            if fail and current_failure is None:
                current_failure = fail
                print(f"  FAIL [{fail}] at t={t_sim:.3f}s")

            # Data collection — arm ctrl, finger ctrl, blade xyz/vel, sensors + orientation
            if args.collect:
                ep_data.append([
                    round(t_sim, 4), arm.phase,
                    *[round(float(data.ctrl[i]), 5) for i in range(5)],   # arm
                    *[round(float(data.ctrl[i]), 5) for i in range(15, 30)],  # fingers
                    *[round(float(v), 4) for v in blade_xyz],
                    *[round(float(v), 4) for v in wm_xyz],
                    round(float(blade_dist), 4),
                    round(float(blade_speed_ms), 4),
                    round(float(touch_N), 2),
                    round(float(grip_pct), 4),
                    round(float(posture_rms), 5),
                    round(float(blade_accel_g), 4),
                    round(float(blade_tilt_deg), 3),
                    round(float(blade_gyro_dps), 2),
                    round(float(_material_k), 1),   # online material stiffness estimate
                ])

            # Render frame — 2× slow-motion during SLICE phases
            _slo_mo = arm.phase in ("SLICE", "SLICE2")
            _curr_skip = max(1, step_skip // 2) if _slo_mo else step_skip
            if s % _curr_skip == 0:
                # Camera: serve close-up KNIFE_DOWN→LIFT; subtle zoom during cut slo-mo
                if arm.phase == "KNIFE_DOWN" and _knife_down_start_t is not None:
                    _ca = _ss(float(np.clip((t_sim - _knife_down_start_t) / _CAM_TRANS_DUR, 0.0, 1.0)))
                elif arm.phase == "SWEEP":
                    _ca = 1.0
                elif arm.phase == "LIFT" and _lift_start_t is not None:
                    _ca = 1.0 - _ss(float(np.clip((t_sim - _lift_start_t) / _CAM_TRANS_OUT_DUR, 0.0, 1.0)))
                else:
                    _ca = 0.0
                # Subtle cut-zoom: shrink camera distance 18% during SLICE slo-mo
                if arm.phase == "SLICE" and _slice_start_t is not None:
                    _cz = _ss(float(np.clip((t_sim - _slice_start_t) / 0.25, 0.0, 1.0)))
                elif arm.phase == "RETRACT" and _retract_start_t is not None:
                    _cz = 1.0 - _ss(float(np.clip((t_sim - _retract_start_t) / 0.45, 0.0, 1.0)))
                elif arm.phase == "SLICE2" and _slice2_start_t is not None:
                    _cz = _ss(float(np.clip((t_sim - _slice2_start_t) / 0.25, 0.0, 1.0)))
                elif arm.phase == "RETRACT2" and _retract2_start_t is not None:
                    _cz = 1.0 - _ss(float(np.clip((t_sim - _retract2_start_t) / 0.45, 0.0, 1.0)))
                else:
                    _cz = 0.0
                _base_dist = _CAM_MAIN["dist"] + _ca * (_CAM_CLOSE["dist"] - _CAM_MAIN["dist"])
                cam.lookat[:] = _CAM_MAIN["lookat"] + _ca * (_CAM_CLOSE["lookat"] - _CAM_MAIN["lookat"])
                cam.distance  = _base_dist * (1.0 - _cz * 0.18)
                cam.azimuth   = _CAM_MAIN["az"]   + _ca * (_CAM_CLOSE["az"]   - _CAM_MAIN["az"])
                cam.elevation = _CAM_MAIN["el"]   + _ca * (_CAM_CLOSE["el"]   - _CAM_MAIN["el"])

                # Juice: ballistic flight with gravity; fade last 12 frames
                _dt_step = _curr_skip * model.opt.timestep
                if _juice1_countdown > 0:
                    # Apply gravity to velocity then integrate position (body z ≈ world z)
                    _juice_vel1[:, 2] -= _JUICE_GRAVITY * _dt_step
                    for _i, _jid in enumerate(_juice_ids_cut1):
                        model.geom_pos[_jid] += _juice_vel1[_i] * _dt_step
                    _alpha1 = min(1.0, _juice1_countdown / 12.0)
                    for _jid in _juice_ids_cut1:
                        model.geom_rgba[_jid, 3] = _alpha1
                    _juice1_countdown -= 1
                    if _juice1_countdown == 0:
                        for _i, _jid in enumerate(_juice_ids_cut1):
                            model.geom_rgba[_jid, 3] = 0.0
                            model.geom_pos[_jid] = _juice_pos0_cut1[_i].copy()
                if _juice_countdown > 0:
                    _juice_vel2[:, 2] -= _JUICE_GRAVITY * _dt_step
                    for _i, _jid in enumerate(_juice_ids):
                        model.geom_pos[_jid] += _juice_vel2[_i] * _dt_step
                    _alpha2 = min(1.0, _juice_countdown / 12.0)
                    for _jid in _juice_ids:
                        model.geom_rgba[_jid, 3] = _alpha2
                    _juice_countdown -= 1
                    if _juice_countdown == 0:
                        for _i, _jid in enumerate(_juice_ids):
                            model.geom_rgba[_jid, 3] = 0.0
                            model.geom_pos[_jid] = _juice_pos0_cut2[_i].copy()

                renderer.update_scene(data, camera=cam)
                pixels = renderer.render()
                # Blade speed glow: white → orange-red during approach/cut
                _spd_glow = float(np.clip(blade_speed_ms / 0.75, 0.0, 1.0))
                if arm.phase in ("ALIGN", "CONTACT", "SLICE", "ALIGN2", "CONTACT2", "SLICE2"):
                    model.geom_rgba[_blade_geom_id, 0] = float(_blade_rgba0[0] + _spd_glow * (0.95 - _blade_rgba0[0]))
                    model.geom_rgba[_blade_geom_id, 1] = float(_blade_rgba0[1] + _spd_glow * (0.25 - _blade_rgba0[1]))
                    model.geom_rgba[_blade_geom_id, 2] = float(_blade_rgba0[2] + _spd_glow * (0.00 - _blade_rgba0[2]))
                else:
                    model.geom_rgba[_blade_geom_id, :3] = _blade_rgba0[:3]

                # Composite overhead tactical inset (lower-right, above 2× SLOW MOTION)
                renderer_top.update_scene(data, camera=cam_top)
                inset = renderer_top.render()
                pixels[_iy0_ins:_iy0_ins+_INSET_H, _ix0_ins:_ix0_ins+_INSET_W] = inset
                _bc = [100, 110, 160]
                pixels[_iy0_ins-1:_iy0_ins, _ix0_ins-1:_ix0_ins+_INSET_W+1] = _bc
                pixels[_iy0_ins+_INSET_H:_iy0_ins+_INSET_H+1, _ix0_ins-1:_ix0_ins+_INSET_W+1] = _bc
                pixels[_iy0_ins-1:_iy0_ins+_INSET_H+1, _ix0_ins-1:_ix0_ins] = _bc
                pixels[_iy0_ins-1:_iy0_ins+_INSET_H+1, _ix0_ins+_INSET_W:_ix0_ins+_INSET_W+1] = _bc
                # Sample force and phase for HUD chart/timeline
                _force_hist_hud.append((t_sim, touch_N))

                _left_stab = arm.phase in (
                    "ALIGN", "CONTACT", "SLICE", "ALIGN2", "CONTACT2", "SLICE2")
                pixels = _draw_hud(pixels, ep, arm.phase, t_sim,
                                   _hud_dist, touch_N, posture_rms,
                                   cut.cut_fired, current_failure,
                                   grip_pct, blade_speed_ms, touch_sensor,
                                   cut.cut2_fired, slo_mo=_slo_mo,
                                   cut_t=cut_t, cut2_t=cut2_t,
                                   phase_history=_phase_history_hud,
                                   force_hist=_force_hist_hud,
                                   impact_g=blade_accel_g,
                                   blade_tilt_deg=blade_tilt_deg,
                                   blade_gyro_dps=blade_gyro_dps,
                                   cut_quality=_cut_quality,
                                   ft_contacts=ft_contacts,
                                   wrist_corr=_wrist_corr,
                                   left_stab=_left_stab,
                                   gh_forces=gh_forces,
                                   knife_slip_mm=knife_slip_mm,
                                   material_k=_material_k,
                                   material_conf=_material_conf,
                                   slice_adapted=_slice_adapted,
                                   tear_level=cut.tear_level,
                                   crack_front_mm=cut.crack_front_mm,
                                   front_width_mm=cut.front_width_mm,
                                   local_release_prob=cut.local_release_prob,
                                   front_speed_mm_s=cut.front_speed_mm_s,
                                   front_accel_mm_s2=cut.front_accel_mm_s2)
                # 03-Task Design: decrement split animation render-frame countdowns
                if _split1_countdown > 0:
                    _split1_countdown -= 1
                if _split2_countdown > 0:
                    _split2_countdown -= 1

                writer.append_data(pixels)
                # Cut flash: 5 diminishing white-overlay frames at impact moment
                if cut_frame or cut2_frame:
                    for _flash in (0.65, 0.42, 0.22, 0.10, 0.04):
                        _white  = np.ones_like(pixels, dtype=np.float32) * 255.0
                        _fframe = (pixels.astype(np.float32) * (1.0 - _flash)
                                   + _white * _flash).clip(0, 255).astype(np.uint8)
                        writer.append_data(_fframe)
                cut_frame  = False
                cut2_frame = False

        ep_log.finalize(success=cut.cut_fired, cut_time=cut_t)
        run_log.add(ep_log)
        _k_per_episode.append(_material_k)

        # Save demo trajectory data if requested
        if args.collect and ep_data:
            import csv as _csv
            csv_path = _OUT / f"demo_ep{ep + 1:02d}.csv"
            with open(csv_path, "w", newline="") as _f:
                _cw = _csv.writer(_f)
                _finger_names = [f"f{fi}_{jn}" for fi in range(5)
                                for jn in ("mcp", "pip", "dip")]
                _cw.writerow(["t", "phase",
                              "ctrl_sp", "ctrl_sr", "ctrl_sy", "ctrl_el", "ctrl_wr",
                              *_finger_names,
                              "bx", "by", "bz", "wx", "wy", "wz",
                              "blade_dist", "blade_speed_ms", "touch_N",
                              "grip_pct", "posture_rms",
                              "blade_accel_g", "blade_tilt_deg", "blade_gyro_dps",
                              "material_k_Npm"])
                _cw.writerows(ep_data)
            print(f"  Demo data → {csv_path}  ({len(ep_data)} steps, "
                  f"phases: {len(set(r[1] for r in ep_data))} unique)")

        # Cut precision star rating for freeze frame (5 criteria → 0-5 stars)
        _cut_stars = 0
        if cut.cut_fired and cut_t is not None:
            _cut_stars += int(cut_t < 3.0)            # cut within time limit
            _cut_stars += int(cut_t < 2.5)            # fast cut
            _cut_stars += int(ep_log.max_force < 300)  # force within range
            _cut_stars += int(ep_log.posture_rms_mean < 0.10)  # stable posture
            _cut_stars += int(cut.cut2_fired)          # bonus: dual cut executed
            _cut_stars = min(5, _cut_stars)

        # Freeze on final HUD frame — always use main camera for the freeze
        cam.lookat[:] = _CAM_MAIN["lookat"]
        cam.distance  = _CAM_MAIN["dist"]
        cam.azimuth   = _CAM_MAIN["az"]
        cam.elevation = _CAM_MAIN["el"]
        model.geom_rgba[_blade_geom_id, :3] = _blade_rgba0[:3]   # restore blade colour for freeze
        renderer.update_scene(data, camera=cam)
        freeze_frame = renderer.render()
        renderer_top.update_scene(data, camera=cam_top)
        _inset_top = renderer_top.render()
        freeze_frame[_iy0_ins:_iy0_ins+_INSET_H, _ix0_ins:_ix0_ins+_INSET_W] = _inset_top
        _bc = [100, 110, 160]
        freeze_frame[_iy0_ins-1:_iy0_ins, _ix0_ins-1:_ix0_ins+_INSET_W+1] = _bc
        freeze_frame[_iy0_ins+_INSET_H:_iy0_ins+_INSET_H+1, _ix0_ins-1:_ix0_ins+_INSET_W+1] = _bc
        freeze_frame[_iy0_ins-1:_iy0_ins+_INSET_H+1, _ix0_ins-1:_ix0_ins] = _bc
        freeze_frame[_iy0_ins-1:_iy0_ins+_INSET_H+1, _ix0_ins+_INSET_W:_ix0_ins+_INSET_W+1] = _bc
        freeze_hud = _draw_hud(freeze_frame, ep, arm.phase, EPISODE_DUR,
                               _hud_dist, touch_N, posture_rms,
                               cut.cut_fired, current_failure,
                               grip_pct, blade_speed_ms, touch_sensor,
                               cut.cut2_fired,
                               cut_t=cut_t, cut2_t=cut2_t,
                               phase_history=_phase_history_hud,
                               force_hist=_force_hist_hud,
                               cut_stars=_cut_stars,
                               impact_g=_peak_impact_g,
                               blade_tilt_deg=blade_tilt_deg,
                               blade_gyro_dps=blade_gyro_dps,
                               cut_quality=ep_log.cut_quality_mean,
                               gh_forces=gh_forces,
                               knife_slip_mm=knife_slip_mm,
                               material_k=_material_k,
                               material_conf=_material_conf,
                               slice_adapted=_slice_adapted,
                               tear_level=0, crack_front_mm=0.0,
                               front_width_mm=0.0, local_release_prob=0.0,
                               front_speed_mm_s=0.0, front_accel_mm_s2=0.0)
        for _ in range(round(FREEZE_DUR * fps)):
            writer.append_data(freeze_hud)

    # Summary card (4 s) — includes material k-learning curve
    for f in _summary_card(w, h, run_log._episodes, fps, k_per_episode=_k_per_episode):
        writer.append_data(f)

    writer.close()
    renderer.close()
    renderer_top.close()

    run_log.print_summary()
    print(f"Saved → {_VIDEO}")

    # Always write run_summary.json for reproducibility / grading
    import json as _json
    import datetime as _dt
    _cut_times = [e.cut_time for e in run_log._episodes if e.cut_time is not None]
    _n_ok = sum(1 for e in run_log._episodes if e.success)
    summary = {
        "submission":     "FF Master × PrecisionCutBench",
        "timestamp_utc":  _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "n_episodes":     len(run_log._episodes),
        "success_rate":   round(_n_ok / len(run_log._episodes), 4),
        "n_success":      _n_ok,
        "avg_cut_time_s": round(float(np.mean(_cut_times)), 4) if _cut_times else None,
        "std_cut_time_s": round(float(np.std(_cut_times)), 4) if len(_cut_times) > 1 else None,
        "avg_posture_rms_rad": round(float(np.mean([e.posture_rms_mean for e in run_log._episodes])), 5),
        "wm_seed":        args.seed,
        "wm_offsets_cm":  [[round(dx * 100, 1), round(dy * 100, 1)] for dx, dy in WM_OFFSETS],
        "render": {
            "video_path":  str(_VIDEO.name),
            "fps":         args.fps,
            "width":       w,
            "height":      h,
        },
        "sensor_types":   ["touch", "velocimeter", "accelerometer", "gyro",
                           "framequat", "framelinvel", "framepos"],
        "n_sensors":      10,
        "n_control_phases": 18,
        "material_k_per_episode_Npm": [round(float(k), 1) for k in _k_per_episode],
        "material_k_final_Npm":  round(float(_k_per_episode[-1]), 1) if _k_per_episode else None,
        "episodes":       [e.to_dict() for e in run_log._episodes],
    }
    summary_path = _OUT / "run_summary.json"
    summary_path.write_text(_json.dumps(summary, indent=2))
    print(f"  Run summary → {summary_path}")

    if args.collect:
        print("  Per-step CSVs saved to output/demo_ep*.csv")


if __name__ == "__main__":
    main()
