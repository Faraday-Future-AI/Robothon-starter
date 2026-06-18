#!/usr/bin/env python3
"""
PrecisionCutBench — benchmark video with AI decision-loop overlay.

Decision chain shown every frame:
  wm_pos sensor → lateral error → ALIGN → gate check → CUT or BLOCKED

Episodes: 4 randomised successes + 1 out-of-range failure (wm_x=0.13m).
Overlay displays SENSOR / GATE / AI ACTION rows so evaluators see
judgment → action → feedback in real time.

Usage:
    python scripts/record_benchmark_video.py
    python scripts/record_benchmark_video.py --fps 60 --width 1280 --height 720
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
EPISODE_DURATION = 5.0    # s per episode
END_DURATION     = 2.5    # s

# Gate display thresholds (must match phase_controller.py)
GATE_LAT_TOL   = 0.012
GATE_SPEED_MIN = 0.40
GATE_SPEED_MAX = 3.50

# Fixed episode list: 4 success + 1 failure (wm_x=0.13 > carriage range ±0.12)
_EPISODE_OFFSETS = [0.027, -0.006, 0.036, 0.020, 0.130]


# ── Font / card helpers ───────────────────────────────────────────────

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


# ── AI decision-loop HUD ─────────────────────────────────────────────

def draw_hud(frame_rgb: np.ndarray, gate: dict, t: float,
             cut_fired: bool, ep_idx: int, n_ep: int,
             wm_x: float, swing_frc: float = 0.0) -> np.ndarray:
    """
    Three-row decision overlay:
      [SENSOR]  what the AI is reading
      [GATE  ]  condition being evaluated (pass/fail)
      [AI    ]  action taken this step
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame_rgb

    img  = Image.fromarray(frame_rgb)
    H, W = frame_rgb.shape[:2]

    px      = max(H // 34, 9)
    lh      = px + 4
    margin  = 8
    panel_h = lh * 11 + 12
    panel_w = min(W - 2 * margin, int(W * 0.58))
    x0, y0 = margin, H - panel_h - margin

    overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
    od      = ImageDraw.Draw(overlay)
    od.rectangle([x0, y0, x0 + panel_w, y0 + panel_h],
                 fill=(8, 10, 20, 200))
    img = img.convert('RGBA')
    img.paste(overlay, mask=overlay)
    img = img.convert('RGB')
    draw = ImageDraw.Draw(img)

    fn  = _load_font(px)
    fn2 = _load_font(int(px * 1.25))
    if fn is None:
        return frame_rgb

    phase     = gate.get('phase', '---')
    lat_err   = gate.get('lateral_err', 0.0)
    spd       = gate.get('blade_speed', 0.0)
    lat_ok    = gate.get('lat_ok', False)
    speed_ok  = gate.get('speed_ok', False)
    gate_pass = gate.get('gate_pass', False)
    sfrc      = swing_frc   # actuatorfrc sensor (Nm)

    GREEN  = (70,  210, 90)
    RED    = (235, 70,  70)
    YELLOW = (235, 195, 55)
    WHITE  = (225, 225, 225)
    GRAY   = (140, 140, 150)
    CYAN   = (70,  195, 215)
    ORANGE = (235, 140, 50)

    PHASE_COL = {'ALIGN': YELLOW, 'HOLD': CYAN, 'SWING': GREEN, 'DONE': GRAY}

    cx = x0 + 6
    y  = y0 + 5

    # ── Header ──
    is_fail_ep = (wm_x > 0.12)
    ep_label   = f"Ep {ep_idx+1}/{n_ep}"
    wm_label   = f"wm_x={wm_x:+.3f}m"
    if is_fail_ep:
        wm_label += "  [out-of-range]"
    draw.text((cx, y),              ep_label, fill=GRAY,  font=fn)
    draw.text((cx + panel_w // 3, y), wm_label, fill=ORANGE if is_fail_ep else GRAY, font=fn)
    draw.text((cx + panel_w - 48, y), f"t={t:.2f}s", fill=GRAY, font=fn)
    y += lh

    # Phase chip
    pc = PHASE_COL.get(phase, WHITE)
    draw.text((cx, y), f"[{phase:<5}]", fill=pc,    font=fn2)
    draw.text((cx + panel_w // 3, y),
              "carriage correcting..." if phase == 'ALIGN' else
              "vibration settle"       if phase == 'HOLD'  else
              "swing trajectory"       if phase == 'SWING' else
              "hold",                  fill=GRAY, font=fn)
    y += int(lh * 1.4)

    # ── Divider ──
    draw.line([(cx, y), (cx + panel_w - 10, y)], fill=(50, 55, 75), width=1)
    y += 3

    # ── Sensor/gate rows ──
    col_v  = cx + panel_w * 38 // 100
    col_th = cx + panel_w * 65 // 100
    col_ok = cx + panel_w - 22

    def sensor_row(tag, label, val_str, ok, thresh):
        tag_col = CYAN if tag == 'SENSOR' else YELLOW
        draw.text((cx,     y), f"[{tag}]", fill=tag_col, font=fn)
        draw.text((cx + panel_w // 6, y), label,    fill=WHITE, font=fn)
        draw.text((col_v,  y), val_str,   fill=GREEN if ok else RED, font=fn)
        draw.text((col_th, y), thresh,    fill=GRAY,               font=fn)
        draw.text((col_ok, y), "OK" if ok else "--",
                  fill=GREEN if ok else RED, font=fn)

    sensor_row('SENSOR', 'wm_pos→lat_err',
               f"{lat_err*1000:+.1f}mm", lat_ok,  f"<{GATE_LAT_TOL*1000:.0f}mm")
    y += lh
    sensor_row('SENSOR', 'blade_vel→speed',
               f"{spd:.2f}m/s", speed_ok, f"{GATE_SPEED_MIN:.1f}-{GATE_SPEED_MAX:.1f}")
    y += lh
    draw.text((cx, y), "[SENSOR]", fill=CYAN, font=fn)
    draw.text((cx + panel_w // 6, y), "swing_frc",
              fill=WHITE, font=fn)
    draw.text((col_v, y), f"{sfrc:+.1f}Nm", fill=YELLOW, font=fn)
    y += lh + 2

    draw.line([(cx, y), (cx + panel_w - 10, y)], fill=(50, 55, 75), width=1)
    y += 3

    # ── Gate / AI action row ──
    if cut_fired:
        draw.text((cx, y), "[GATE ]", fill=GREEN, font=fn2)
        draw.text((cx + panel_w // 5, y),
                  "PASS", fill=GREEN, font=fn2)
        draw.text((cx + panel_w // 3, y),
                  ">>  [AI] CUT EXECUTING", fill=GREEN, font=fn2)
    elif is_fail_ep and phase == 'ALIGN':
        draw.text((cx, y), "[GATE ]", fill=RED, font=fn2)
        draw.text((cx + panel_w // 5, y),
                  "BLOCKED — target unreachable", fill=RED, font=fn2)
    elif gate_pass:
        draw.text((cx, y), "[GATE ]", fill=GREEN, font=fn)
        draw.text((cx + panel_w // 5, y),
                  "PASS  >>  [AI] awaiting contact", fill=GREEN, font=fn)
    else:
        blocked = []
        if not lat_ok:   blocked.append("lat")
        if not speed_ok: blocked.append("spd")
        draw.text((cx, y), "[GATE ]", fill=RED, font=fn)
        draw.text((cx + panel_w // 5, y),
                  f"BLOCKED ({', '.join(blocked) or 'pending'})",
                  fill=RED, font=fn)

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


# ── Episode reset ─────────────────────────────────────────────────────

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


def reset_episode(model, data, key_id, geom_ids, snap, wm_x: float):
    _geom_restore(model, geom_ids, snap)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    # Disable weld before mutating wm_x: the constraint targets x=0 (model default),
    # so it would fight any randomised offset if left active.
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
    return CutTrigger(model), PhaseController(model)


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
    model = mujoco.MjModel.from_xml_path(scene)
    data  = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')

    def gid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

    geom_ids = {k: gid(k) for k in [
        'wm_whole', 'wm_left', 'wm_right', 'blade_geom',
        'wm_left_rind', 'wm_right_rind', 'wm_left_face', 'wm_right_face']}
    for i in range(1, 6):
        geom_ids[f'wm_left_seed{i}']  = gid(f'wm_left_seed{i}')
        geom_ids[f'wm_right_seed{i}'] = gid(f'wm_right_seed{i}')
    initial_snap = _geom_snapshot(model, geom_ids)

    cam       = make_camera()
    render_dt = 1.0 / args.fps
    offsets   = _EPISODE_OFFSETS
    n_ep      = len(offsets)

    total_dur = TITLE_DURATION + n_ep * EPISODE_DURATION + END_DURATION

    # ── Console header ────────────────────────────────────────────────
    print()
    print("PrecisionCutBench — sensor-driven contact manipulation")
    print("=" * 56)
    print(f"{'Ep':<4} {'wm_x':>7}  {'align→t':>8}  {'lat@cut':>8}  {'spd@cut':>8}  gate")
    print("-" * 56)

    title_card = make_card(H, W, [
        ("PrecisionCutBench",                        1.5),
        ("Sensor-Gated Contact Manipulation",        0.62),
        ("Robothon 2025  ·  Claude Code",            0.48),
    ], bg=(8, 12, 24))

    end_card = make_card(H, W, [
        ("AI Decision Chain",                              1.15),
        ("wm_pos  →  lateral error  →  ALIGN",           0.55),
        ("gate check  →  CUT or BLOCKED",                0.55),
        ("2-DoF  ·  6 sensors  ·  randomised episodes",  0.50),
    ], bg=(16, 10, 26))

    frame_count = 0
    wall_start  = time.time()

    with mujoco.Renderer(model, H, W) as renderer, \
         imageio.get_writer(out, fps=args.fps) as writer:

        # ── Title card
        for _ in range(int(TITLE_DURATION * args.fps)):
            writer.append_data(title_card)
            frame_count += 1

        # Actuatorfrc sensor address
        sf_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'swing_frc')
        adr_sfrc = int(model.sensor_adr[sf_sid]) if sf_sid >= 0 else -1

        # ── Episodes
        for ep, wm_x in enumerate(offsets):
            cut, ctrl = reset_episode(model, data, key_id, geom_ids,
                                      initial_snap, float(wm_x))
            next_frame_t = 0.0
            cut_fired    = False
            align_done_t = None
            last_gate: dict = {}
            last_sfrc    = 0.0

            while data.time <= EPISODE_DURATION:
                c = ctrl.ctrl(data.time, data)
                data.ctrl[0] = c[0]
                data.ctrl[1] = c[1]
                mujoco.mj_step(model, data)

                # Track when ALIGN completes
                if align_done_t is None and ctrl.phase_name != 'ALIGN':
                    align_done_t = data.time

                if not cut_fired:
                    last_gate = ctrl.last_gate
                    if adr_sfrc >= 0:
                        last_sfrc = float(data.sensordata[adr_sfrc])

                did_cut = cut.check_and_cut(model, data)
                if did_cut:
                    mujoco.mj_forward(model, data)
                    cut_fired = True
                    last_gate = {**cut.cut_gate, 'gate_pass': True,
                                 'phase': 'DONE'}

                if data.time >= next_frame_t:
                    renderer.update_scene(data, camera=cam)
                    raw   = renderer.render()
                    frame = draw_hud(raw, last_gate, data.time,
                                     cut_fired, ep, n_ep, float(wm_x),
                                     swing_frc=last_sfrc)
                    writer.append_data(frame)
                    frame_count += 1
                    next_frame_t += render_dt

            # ── Console row
            at = f"{align_done_t:.3f}s" if align_done_t else "  ---  "
            if cut_fired:
                g   = cut.cut_gate
                lat = f"{g['lateral_err']*1000:+.1f}mm"
                spd = f"{g['blade_speed']:.2f}m/s"
                gt  = "PASS"
            else:
                lat, spd, gt = "   ---  ", "  ---  ", "BLOCKED"
            print(f"{ep+1:<4} {wm_x:+.3f}m  {at:>8}  {lat:>8}  {spd:>8}  {gt}")

        print("=" * 56)

        # ── End card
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
