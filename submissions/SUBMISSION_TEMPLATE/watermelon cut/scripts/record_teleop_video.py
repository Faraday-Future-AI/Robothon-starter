#!/usr/bin/env python3
"""
Record a scripted teleop demo video.

Simulates an operator using arrow keys to align the blade carriage, then
triggering the swing cut.  Each episode starts with the watermelon at a
visible x-offset; the scripted key sequence drives lat_target to match,
demonstrating manual feedback control.

Episode 1  wm_x = +30 mm :  →→→→→→  pause  ↑
Episode 2  wm_x = -20 mm :  ←←←←←  → (overshoot correction)  pause  ↑

HUD shows real-time sensor readings + an animated arrow-key indicator.

Usage:
    python scripts/record_teleop_video.py
    python scripts/record_teleop_video.py --fps 60 --width 1280 --height 720
"""
import argparse
import os
import sys
import time

import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from src.cut_trigger import CutTrigger

SCENE_PATH  = os.path.join(ROOT, 'assets', 'scene.xml')
OUTPUT_PATH = os.path.join(ROOT, 'output', 'teleop.mp4')

TITLE_DURATION   = 1.5
EPISODE_DURATION = 5.5
END_DURATION     = 2.0

HOME_RAD   = np.radians(80.0)
STRIKE_RAD = np.radians(-45.0)
SWING_DUR  = 1.8
LAT_STEP   = 0.005      # 5 mm per key press
KEY_FLASH  = 0.28       # seconds to highlight a pressed key

# fmt: off
# Scripted episodes: (wm_x, [(event_sim_time, key), ...])
# Keys: 'R'=right, 'L'=left, 'U'=up(swing)
EPISODES = [
    # Ep1: watermelon at +30mm; press → 6× (30mm total), then ↑
    (0.030, [
        (0.30, 'R'), (0.55, 'R'), (0.80, 'R'),
        (1.05, 'R'), (1.30, 'R'), (1.55, 'R'),
        (2.05, 'U'),
    ]),
    # Ep2: watermelon at -20mm; press ← 5× (-25mm overshoot), → correct, then ↑
    (-0.020, [
        (0.30, 'L'), (0.55, 'L'),
        (0.85, 'L'), (1.10, 'L'), (1.35, 'L'),
        (1.72, 'R'),
        (2.20, 'U'),
    ]),
]
# fmt: on


# ── Font / card helpers ───────────────────────────────────────────────

def _load_font(size: int):
    try:
        from PIL import ImageFont
        for path in [
            '/System/Library/Fonts/Helvetica.ttc',
            '/Library/Fonts/Arial.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        ]:
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
        return ImageFont.load_default()
    except ImportError:
        return None


def make_card(H, W, lines, bg=(15, 20, 35), text_color=(230, 230, 230)):
    frame = np.full((H, W, 3), bg, dtype=np.uint8)
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame
    img  = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    base_px = max(H // 13, 22)
    gap_px  = max(H // 35, 10)
    rendered = []
    for text, scale in lines:
        font = _load_font(int(base_px * scale))
        if font is None:
            return frame
        if hasattr(font, 'getbbox'):
            bb = font.getbbox(text)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
        else:
            tw = int(draw.textlength(text, font=font))
            th = int(base_px * scale)
        rendered.append((text, font, tw, th))
    total_h = sum(th for _, _, _, th in rendered) + gap_px * (len(rendered) - 1)
    y = (H - total_h) // 2
    for text, font, tw, th in rendered:
        draw.text(((W - tw) // 2, y), text, fill=text_color, font=font)
        y += th + gap_px
    return np.array(img)


# ── HUD ──────────────────────────────────────────────────────────────

def draw_hud(frame_rgb, t, mode, lat_target,
             j_lat, wm_x, blade_speed, swing_frc,
             cut_done, cut_time,
             ep_idx, n_ep,
             active_key, key_t):
    """
    Two-part overlay:
      Left-bottom panel — live sensor readings in teleop-terminal style
      Top-right panel   — animated arrow-key indicator
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame_rgb

    img  = Image.fromarray(frame_rgb)
    H, W = frame_rgb.shape[:2]

    px     = max(H // 36, 9)
    lh     = px + 4
    margin = 8
    draw   = ImageDraw.Draw(img)
    fn     = _load_font(px)
    fn2    = _load_font(int(px * 1.3))
    if fn is None:
        return frame_rgb

    # ── Colours ──────────────────────────────────────────────────────
    GREEN  = (70,  210,  90)
    RED    = (235,  70,  70)
    YELLOW = (235, 195,  55)
    CYAN   = (70,  195, 215)
    WHITE  = (225, 225, 225)
    GRAY   = (130, 130, 140)
    ORANGE = (235, 140,  50)
    DIM    = ( 60,  65,  80)

    PHASE_COL = {'IDLE': GRAY, 'SWING': GREEN, 'DONE': CYAN}

    err    = j_lat - wm_x
    lat_ok = abs(err) < 0.012

    # ──────────────────────────────────────────────────────────────────
    # LEFT-BOTTOM: sensor panel
    # ──────────────────────────────────────────────────────────────────
    panel_h = lh * 10 + 14
    panel_w = min(W - 2 * margin, int(W * 0.52))
    x0 = margin
    y0 = H - panel_h - margin

    ov  = Image.new('RGBA', img.size, (0, 0, 0, 0))
    od  = ImageDraw.Draw(ov)
    od.rectangle([x0, y0, x0 + panel_w, y0 + panel_h], fill=(8, 10, 20, 205))
    img = img.convert('RGBA')
    img.paste(ov, mask=ov)
    img = img.convert('RGB')
    draw = ImageDraw.Draw(img)

    cx = x0 + 6
    y  = y0 + 5

    # Header row
    draw.text((cx, y),
              f"TELEOP  Ep {ep_idx+1}/{n_ep}",
              fill=YELLOW, font=fn2)
    draw.text((cx + panel_w - 52, y), f"t={t:.2f}s", fill=GRAY, font=fn)
    y += int(lh * 1.5)

    # Phase chip
    pc = PHASE_COL.get(mode, WHITE)
    draw.text((cx, y), f"[{mode:<5}]", fill=pc, font=fn2)
    y += int(lh * 1.4)

    draw.line([(cx, y), (cx + panel_w - 10, y)], fill=DIM, width=1)
    y += 4

    def val_row(label, val_str, color=WHITE, status=None):
        nonlocal y
        draw.text((cx, y), label, fill=GRAY, font=fn)
        draw.text((cx + panel_w * 42 // 100, y), val_str, fill=color, font=fn)
        if status is not None:
            draw.text((cx + panel_w - 24, y), status,
                      fill=GREEN if status == 'OK' else RED, font=fn)
        y += lh

    val_row('j_lateral', f"{j_lat*1000:+6.1f} mm  tgt:{lat_target*1000:+5.1f} mm", WHITE)
    val_row('wm_x', f"{wm_x*1000:+6.1f} mm", GRAY)
    val_row('lat_err', f"{err*1000:+6.1f} mm",
            GREEN if lat_ok else RED,
            status='OK' if lat_ok else '--')
    y += 2
    draw.line([(cx, y), (cx + panel_w - 10, y)], fill=DIM, width=1)
    y += 4

    val_row('blade_speed', f"{blade_speed:.3f} m/s", WHITE)
    val_row('swing_frc', f"{swing_frc:+7.2f} Nm", ORANGE)
    y += 2

    if cut_done:
        draw.text((cx, y), f"CUT EXECUTED  t={cut_time:.3f}s", fill=GREEN, font=fn2)
    else:
        draw.text((cx, y), "awaiting cut...", fill=GRAY, font=fn)

    # ──────────────────────────────────────────────────────────────────
    # TOP-RIGHT: arrow key indicator
    # ──────────────────────────────────────────────────────────────────
    ksz  = max(int(H * 0.060), 20)   # key square size
    kgap = max(int(ksz * 0.25), 4)   # gap between keys
    kpad = 8
    ki_w = ksz * 3 + kgap * 2 + kpad * 2
    ki_h = ksz * 2 + kgap + kpad * 2
    ki_x = W - ki_w - margin
    ki_y = margin

    ov2  = Image.new('RGBA', img.size, (0, 0, 0, 0))
    od2  = ImageDraw.Draw(ov2)
    od2.rectangle([ki_x, ki_y, ki_x + ki_w, ki_y + ki_h], fill=(8, 10, 20, 190))
    img  = img.convert('RGBA')
    img.paste(ov2, mask=ov2)
    img  = img.convert('RGB')
    draw = ImageDraw.Draw(img)

    fn_key = _load_font(max(ksz - 6, 10))

    def _key(sym, glyph, rx, ry):
        """Draw one key cell. rx,ry are grid coords (col, row)."""
        kx = ki_x + kpad + rx * (ksz + kgap)
        ky = ki_y + kpad + ry * (ksz + kgap)
        active = (active_key == sym) and (t - key_t < KEY_FLASH)
        bg   = (30, 190,  80) if active else (40, 45, 60)
        fg   = (0,   0,   0) if active else (160, 165, 175)
        draw.rectangle([kx, ky, kx + ksz, ky + ksz], fill=bg)
        if fn_key:
            if hasattr(fn_key, 'getbbox'):
                bb = fn_key.getbbox(glyph)
                gw, gh = bb[2] - bb[0], bb[3] - bb[1]
            else:
                gw, gh = ksz - 6, ksz - 6
            draw.text((kx + (ksz - gw) // 2, ky + (ksz - gh) // 2),
                      glyph, fill=fg, font=fn_key)

    # Cross layout: ↑ at (1,0), ← at (0,1), ↓ at (1,1), → at (2,1)
    _key('U', '↑', 1, 0)
    _key('L', '←', 0, 1)
    _key('D', '↓', 1, 1)
    _key('R', '→', 2, 1)

    # Label above key indicator
    draw.text((ki_x + kpad, ki_y - lh - 2), "operator input", fill=GRAY, font=fn)

    return np.array(img)


# ── Camera ────────────────────────────────────────────────────────────

def make_camera():
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.0, 0.25, 0.65]
    cam.distance  = 2.4
    cam.elevation = -18.0
    cam.azimuth   = 110.0
    return cam


# ── Episode helpers ───────────────────────────────────────────────────

def _geom_snapshot(model, ids):
    return {k: {'rgba':    model.geom_rgba[v].copy(),
                'contype': int(model.geom_contype[v]),
                'conaff':  int(model.geom_conaffinity[v])}
            for k, v in ids.items()}


def _geom_restore(model, ids, snap):
    for k, v in ids.items():
        s = snap[k]
        model.geom_rgba[v]        = s['rgba']
        model.geom_contype[v]     = s['contype']
        model.geom_conaffinity[v] = s['conaff']


def reset_episode(model, data, key_id, geom_ids, snap, wm_x):
    _geom_restore(model, geom_ids, snap)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    # Disable weld — its reference is x=0; randomised wm_x would be fought otherwise
    eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, 'wm_weld')
    if eq_id >= 0:
        data.eq_active[eq_id] = 0
    j_wm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'wm_free')
    qa   = model.jnt_qposadr[j_wm]
    data.qpos[qa]       = wm_x
    data.qpos[qa + 1]   = 0.28
    data.qpos[qa + 2]   = 0.64
    data.qpos[qa+3:qa+7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    return CutTrigger(model)


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fps',    type=int, default=60)
    parser.add_argument('--width',  type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    args = parser.parse_args()

    try:
        import imageio
    except ImportError:
        print("ERROR: pip install imageio imageio-ffmpeg")
        sys.exit(1)

    H, W = args.height, args.width
    out  = os.path.abspath(OUTPUT_PATH)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    scene = os.path.abspath(SCENE_PATH)
    print(f"Loading: {scene}")
    model = mujoco.MjModel.from_xml_path(scene)
    data  = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')

    # Sensor addresses
    def sid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    def gid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    def jid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

    adr_vel  = model.sensor_adr[sid('blade_vel')]
    adr_wm_p = model.sensor_adr[sid('wm_pos')]
    _sf      = sid('swing_frc')
    adr_sfrc = int(model.sensor_adr[_sf]) if _sf >= 0 else -1
    qa_lat   = model.jnt_qposadr[jid('j_lateral')]

    # Geom snapshot for reset
    geom_ids = {k: gid(k) for k in [
        'wm_whole', 'wm_left', 'wm_right', 'blade_geom',
        'wm_left_rind', 'wm_right_rind', 'wm_left_face', 'wm_right_face']}
    for i in range(1, 6):
        geom_ids[f'wm_left_seed{i}']  = gid(f'wm_left_seed{i}')
        geom_ids[f'wm_right_seed{i}'] = gid(f'wm_right_seed{i}')
    initial_snap = _geom_snapshot(model, geom_ids)

    cam       = make_camera()
    render_dt = 1.0 / args.fps
    n_ep      = len(EPISODES)

    # Video cards
    title_card = make_card(H, W, [
        ("PrecisionCutBench",             1.5),
        ("TELEOP MODE",                   0.85),
        ("Robothon 2025  ·  Claude Code", 0.48),
    ], bg=(8, 16, 30))

    end_card = make_card(H, W, [
        ("Teleop Features",                                     1.1),
        ("Arrow-key lateral control  ·  manual swing trigger", 0.52),
        ("Live sensor feedback  ·  equality constraint weld",  0.52),
        ("actuatorfrc  ·  2-DoF arm  ·  contact cut gate",    0.48),
    ], bg=(16, 10, 26))

    frame_count = 0
    wall_start  = time.time()

    print()
    print("PrecisionCutBench — TELEOP video")
    print("=" * 50)
    print(f"{'Ep':<4} {'wm_x':>7}  {'swing@':>8}  {'lat@cut':>8}  result")
    print("-" * 50)

    with mujoco.Renderer(model, H, W) as renderer, \
         imageio.get_writer(out, fps=args.fps) as writer:

        # Title
        for _ in range(int(TITLE_DURATION * args.fps)):
            writer.append_data(title_card)
            frame_count += 1

        # Episodes
        for ep, (wm_x, events) in enumerate(EPISODES):
            cut = reset_episode(model, data, key_id, geom_ids,
                                initial_snap, float(wm_x))

            lat_target  = 0.0
            mode        = 'IDLE'
            swing_start = None
            active_key  = None
            key_t       = -1.0
            event_idx   = 0
            cut_fired   = False
            swing_trig_t = None
            next_frame_t = 0.0

            while data.time <= EPISODE_DURATION:

                # Fire scripted key events
                while (event_idx < len(events) and
                       data.time >= events[event_idx][0]):
                    _, key = events[event_idx]
                    if key == 'R':
                        lat_target = min(0.12, lat_target + LAT_STEP)
                    elif key == 'L':
                        lat_target = max(-0.12, lat_target - LAT_STEP)
                    elif key == 'U' and mode == 'IDLE':
                        mode        = 'SWING'
                        swing_start = data.time
                        swing_trig_t = data.time
                    active_key = key
                    key_t      = data.time
                    event_idx += 1

                # Swing command
                if mode == 'SWING':
                    elapsed   = data.time - swing_start
                    frac      = min(1.0, elapsed / SWING_DUR)
                    frac      = frac * frac * (3.0 - 2.0 * frac)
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
                    cut_fired = True
                    mode      = 'DONE'

                if data.time >= next_frame_t:
                    j_lat    = float(data.qpos[qa_lat])
                    wm_x_now = float(data.sensordata[adr_wm_p])
                    spd      = float(np.linalg.norm(
                                   data.sensordata[adr_vel:adr_vel+3]))
                    sfrc     = (float(data.sensordata[adr_sfrc])
                                if adr_sfrc >= 0 else 0.0)

                    renderer.update_scene(data, camera=cam)
                    raw   = renderer.render()
                    frame = draw_hud(
                        raw, data.time, mode, lat_target,
                        j_lat, float(wm_x), spd, sfrc,
                        cut.cut_done, cut.cut_time or 0.0,
                        ep, n_ep, active_key, key_t)
                    writer.append_data(frame)
                    frame_count += 1
                    next_frame_t += render_dt

            # Console row
            trig = f"{swing_trig_t:.3f}s" if swing_trig_t else "  ---  "
            if cut_fired:
                g   = cut.cut_gate
                lat = f"{g['lateral_err']*1000:+.1f}mm"
                res = f"CUT t={cut.cut_time:.3f}s  lat_err={lat}"
            else:
                res = "NO CUT"
            print(f"{ep+1:<4} {wm_x:+.3f}m  {trig:>8}  {res}")

        print("=" * 50)

        # End card
        for _ in range(int(END_DURATION * args.fps)):
            writer.append_data(end_card)
            frame_count += 1

    wall_elapsed = time.time() - wall_start
    video_dur    = frame_count / args.fps
    file_size    = os.path.getsize(out)
    print(f"\nOutput : {out}")
    print(f"Length : {video_dur:.1f}s  |  Frames: {frame_count}  |  "
          f"Size: {file_size/1024**2:.1f}MB  |  Render: {wall_elapsed:.1f}s")


if __name__ == '__main__':
    main()
