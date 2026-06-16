#!/usr/bin/env python3
"""
Benchmark video with sensor overlay — demonstrates AI decision-making loop.

Shows the PhaseController's ALIGN→HOLD→SWING→DONE state machine explicitly:
  - Watermelon randomized to x ∈ [-0.05, +0.05] per episode
  - AI reads blade_pos and wm_pos sensors to compute lateral_err
  - Drives act_lateral to align blade over watermelon (ALIGN phase)
  - Once aligned, evaluates cut gate: lateral_err, blade_speed, touch_force
  - HUD overlay shows judgment → action → feedback in real time

Usage:
    python scripts/record_benchmark_video.py
    python scripts/record_benchmark_video.py --episodes 4 --fps 60 --width 1280 --height 720
"""
import argparse
import os
import sys
import time

import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from src.phase_controller import PhaseController
from src.cut_trigger      import CutTrigger

SCENE_PATH  = os.path.join(ROOT, 'assets', 'scene.xml')
OUTPUT_PATH = os.path.join(ROOT, 'output', 'benchmark.mp4')

TITLE_DURATION   = 1.5    # s
EPISODE_DURATION = 5.0    # s per episode (alignment adds ~0.4-0.8s)
END_DURATION     = 2.0    # s

# Randomization range for watermelon x position
WM_X_RANGE = (-0.05, 0.05)

# Cut gate display thresholds (must match phase_controller.py)
GATE_LAT_TOL   = 0.012
GATE_SPEED_MIN = 0.40
GATE_SPEED_MAX = 3.50
GATE_FORCE_MIN = 1.0


# ── Font helpers ──────────────────────────────────────────────────────

def _load_font(size: int):
    try:
        from PIL import ImageFont
        for path in [
            '/System/Library/Fonts/Helvetica.ttc',
            '/Library/Fonts/Arial.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
            '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
        ]:
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
        return ImageFont.load_default()
    except ImportError:
        return None


def make_card(H: int, W: int, lines: list,
              bg=(15, 20, 35), text_color=(230, 230, 230)) -> np.ndarray:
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


# ── Sensor HUD overlay ────────────────────────────────────────────────

def draw_hud(frame_rgb: np.ndarray, gate: dict, t: float,
             cut_fired: bool, ep_idx: int, n_ep: int,
             wm_x_offset: float) -> np.ndarray:
    """
    Overlay a sensor-state HUD onto the rendered frame.
    Returns a new np.ndarray (H, W, 3).
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame_rgb

    img  = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    H, W = frame_rgb.shape[:2]

    # Panel geometry
    px    = max(H // 32, 10)    # base font size
    panel_h = px * 14
    margin  = 8
    panel_w = min(W - 2 * margin, int(W * 0.55))
    x0, y0 = margin, H - panel_h - margin

    # Semi-transparent dark panel via paste with alpha
    overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
    od      = ImageDraw.Draw(overlay)
    od.rectangle([x0, y0, x0 + panel_w, y0 + panel_h],
                 fill=(10, 12, 22, 195))
    img = img.convert('RGBA')
    img.paste(overlay, mask=overlay)
    img = img.convert('RGB')
    draw = ImageDraw.Draw(img)

    fn_sm = _load_font(px)
    fn_md = _load_font(int(px * 1.3))
    fn_lg = _load_font(int(px * 1.6))
    if fn_sm is None:
        return frame_rgb

    phase      = gate.get('phase', '---')
    lat_err    = gate.get('lateral_err', 0.0)
    spd        = gate.get('blade_speed', 0.0)
    frc        = gate.get('touch_force', 0.0)
    lat_ok     = gate.get('lat_ok', False)
    speed_ok   = gate.get('speed_ok', False)
    force_ok   = gate.get('force_ok', False)
    gate_pass  = gate.get('gate_pass', False)

    GREEN  = (80, 220, 100)
    RED    = (240, 80,  80)
    YELLOW = (240, 200, 60)
    WHITE  = (230, 230, 230)
    GRAY   = (150, 150, 160)
    CYAN   = (80, 200, 220)

    lh = px + 3   # line height
    cx = x0 + 6
    y  = y0 + 6

    # Header: episode + phase
    phase_color = {'ALIGN': YELLOW, 'HOLD': CYAN,
                   'SWING': GREEN, 'DONE': GRAY}.get(phase, WHITE)
    draw.text((cx, y), f"Ep {ep_idx+1}/{n_ep}  wm_x={wm_x_offset:+.3f}m",
              fill=GRAY, font=fn_sm)
    draw.text((cx + panel_w // 2, y), f"t={t:.2f}s",
              fill=GRAY, font=fn_sm)
    y += lh + 2

    draw.text((cx, y), f"PHASE: {phase}", fill=phase_color, font=fn_md)
    y += int(lh * 1.5)

    # Divider
    draw.line([(cx, y), (cx + panel_w - 12, y)], fill=(60, 60, 80), width=1)
    y += 4

    # Sensor rows
    def row(label, val_str, ok, threshold_str):
        tick = "OK" if ok else "--"
        col  = GREEN if ok else RED
        draw.text((cx, y),          f"  {label}",     fill=WHITE, font=fn_sm)
        draw.text((cx + panel_w//3, y), val_str,      fill=col,   font=fn_sm)
        draw.text((cx + panel_w*2//3, y), threshold_str, fill=GRAY, font=fn_sm)
        draw.text((cx + panel_w - 32, y), tick,       fill=col,   font=fn_sm)

    row("carriage_err", f"{abs(lat_err)*1000:.1f} mm", lat_ok,
        f"< {GATE_LAT_TOL*1000:.0f} mm")
    y += lh + 2
    row("blade_speed ", f"{spd:.2f} m/s", speed_ok,
        f"{GATE_SPEED_MIN:.1f}-{GATE_SPEED_MAX:.1f} m/s")
    y += lh + 2
    row("touch_force ", f"{frc:.1f} N",   force_ok,
        f"> {GATE_FORCE_MIN:.0f} N")
    y += lh + 4

    # Divider
    draw.line([(cx, y), (cx + panel_w - 12, y)], fill=(60, 60, 80), width=1)
    y += 4

    # Gate status banner
    if cut_fired:
        draw.text((cx, y), "GATE PASS  >>  CUT EXECUTED", fill=GREEN, font=fn_md)
    elif gate_pass:
        draw.text((cx, y), "GATE: PASS (awaiting contact)", fill=GREEN, font=fn_sm)
    else:
        blocked = []
        if not lat_ok:    blocked.append("lateral")
        if not speed_ok:  blocked.append("speed")
        if not force_ok:  blocked.append("force")
        draw.text((cx, y),
                  f"GATE: BLOCKED ({', '.join(blocked) or 'contact'})",
                  fill=RED, font=fn_sm)

    return np.array(img)


# ── Camera ────────────────────────────────────────────────────────────

def make_camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:]  = [0.0, 0.25, 0.65]
    cam.distance   = 2.4
    cam.elevation  = -18.0
    cam.azimuth    = 110.0
    return cam


# ── Cycle reset ───────────────────────────────────────────────────────

def _geom_snapshot(model, ids):
    return {k: {'rgba': model.geom_rgba[v].copy(),
                'contype': int(model.geom_contype[v]),
                'conaff':  int(model.geom_conaffinity[v])}
            for k, v in ids.items()}


def _geom_restore(model, ids, snap):
    for k, v in ids.items():
        s = snap[k]
        model.geom_rgba[v]        = s['rgba']
        model.geom_contype[v]     = s['contype']
        model.geom_conaffinity[v] = s['conaff']


def reset_episode(model, data, key_id, geom_ids, snap, wm_x_offset: float):
    """Reset scene + apply watermelon x randomization."""
    _geom_restore(model, geom_ids, snap)
    mujoco.mj_resetDataKeyframe(model, data, key_id)

    # Randomize watermelon x position
    j_wm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'wm_free')
    qa   = model.jnt_qposadr[j_wm]
    data.qpos[qa]     = wm_x_offset   # x
    data.qpos[qa + 1] = 0.28          # y
    data.qpos[qa + 2] = 0.64          # z
    data.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]  # quaternion

    mujoco.mj_forward(model, data)
    return CutTrigger(model), PhaseController(model)


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--fps',      type=int, default=60)
    parser.add_argument('--width',    type=int, default=640)
    parser.add_argument('--height',   type=int, default=480)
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

    def gid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

    geom_ids = {
        'wm_whole'      : gid('wm_whole'),
        'wm_left'       : gid('wm_left'),
        'wm_right'      : gid('wm_right'),
        'blade_geom'    : gid('blade_geom'),
        'wm_left_rind'  : gid('wm_left_rind'),
        'wm_right_rind' : gid('wm_right_rind'),
        'wm_left_face'  : gid('wm_left_face'),
        'wm_right_face' : gid('wm_right_face'),
    }
    for i in range(1, 6):
        geom_ids[f'wm_left_seed{i}']  = gid(f'wm_left_seed{i}')
        geom_ids[f'wm_right_seed{i}'] = gid(f'wm_right_seed{i}')
    initial_snap = _geom_snapshot(model, geom_ids)

    cam       = make_camera()
    render_dt = 1.0 / args.fps

    # Generate episode wm offsets with fixed seed for reproducibility
    rng     = np.random.default_rng(42)
    offsets = rng.uniform(*WM_X_RANGE, size=args.episodes)

    total_dur = (TITLE_DURATION + args.episodes * EPISODE_DURATION + END_DURATION)
    print(f"Plan: {TITLE_DURATION:.1f}s title + "
          f"{args.episodes}×{EPISODE_DURATION:.1f}s episodes + "
          f"{END_DURATION:.1f}s end  ≈ {total_dur:.0f}s @ {args.fps} fps")
    print(f"wm_x offsets: {offsets.round(3).tolist()}")
    print(f"Output: {out}\n")

    title_card = make_card(H, W, [
        ("PrecisionCutBench",              1.5),
        ("AI-Driven Sensor-Gated Cutting", 0.65),
        ("Robothon 2025  |  Claude Code",  0.50),
    ], bg=(10, 15, 28))

    end_card = make_card(H, W, [
        ("AI Decision Loop",                                    1.2),
        ("Sensor → Judgment → Action → Feedback",              0.62),
        ("2-DoF: lateral alignment + pendulum swing",          0.52),
        ("Gate: lateral_err · blade_speed · touch_force",      0.52),
    ], bg=(18, 12, 28))

    frame_count = 0
    wall_start  = time.time()

    with mujoco.Renderer(model, H, W) as renderer, \
         imageio.get_writer(out, fps=args.fps) as writer:

        # ── Title card
        for _ in range(int(TITLE_DURATION * args.fps)):
            writer.append_data(title_card)
            frame_count += 1

        # ── Episodes
        for ep, wm_x in enumerate(offsets):
            cut, ctrl = reset_episode(model, data, key_id, geom_ids,
                                      initial_snap, float(wm_x))
            next_frame_t = 0.0
            cut_fired    = False
            last_gate: dict = {}

            print(f"  ep {ep+1}/{args.episodes}  wm_x={wm_x:+.3f}m", end='', flush=True)

            while data.time <= EPISODE_DURATION:
                # PhaseController reads sensors → drives both actuators
                c = ctrl.ctrl(data.time, data)
                data.ctrl[0] = c[0]   # act_swing
                data.ctrl[1] = c[1]   # act_lateral
                mujoco.mj_step(model, data)

                did_cut = cut.check_and_cut(model, data)
                if did_cut:
                    mujoco.mj_forward(model, data)
                    cut_fired = True
                    last_gate = cut.cut_gate
                    last_gate['gate_pass'] = True

                # Store sensor snapshot for HUD (even before cut)
                if not cut_fired:
                    last_gate = ctrl.last_gate

                if data.time >= next_frame_t:
                    renderer.update_scene(data, camera=cam)
                    raw = renderer.render()
                    frame = draw_hud(raw, last_gate, data.time,
                                     cut_fired, ep, args.episodes, float(wm_x))
                    writer.append_data(frame)
                    frame_count += 1
                    next_frame_t += render_dt

            if cut_fired:
                sep = abs(cut.cut_gate.get('lateral_err', 0))
                print(f"  CUT t={cut.cut_time:.3f}s  frame {frame_count}")
            else:
                print(f"  NO CUT (timeout)")

        # ── End card
        for _ in range(int(END_DURATION * args.fps)):
            writer.append_data(end_card)
            frame_count += 1

    wall_elapsed = time.time() - wall_start
    video_dur    = frame_count / args.fps
    file_size    = os.path.getsize(out)
    print(f"\nDone.")
    print(f"  Frames : {frame_count}")
    print(f"  Length : {video_dur:.1f}s")
    print(f"  Size   : {file_size/1024**2:.1f} MB")
    print(f"  Time   : {wall_elapsed:.1f}s")
    print(f"  Saved  : {out}")


if __name__ == '__main__':
    main()
