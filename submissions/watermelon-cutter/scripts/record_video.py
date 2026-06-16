#!/usr/bin/env python3
"""
Phase 3 – long demo video with title card, cut cycles, and end card.

Video structure (default ~52 s):
  [title card 1.5 s]  +  [N_CYCLES × 4.0 s cut cycle]  +  [end card 2.5 s]

Usage:
    python scripts/record_video.py
    python scripts/record_video.py --cycles 8 --fps 60 --width 1280 --height 720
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

SCENE_PATH  = os.path.join(ROOT, 'assets', 'scene.xml')
OUTPUT_PATH = os.path.join(ROOT, 'output', 'demo.mp4')

TITLE_DURATION = 1.5   # seconds
END_DURATION   = 2.5   # seconds
CYCLE_DURATION = 4.0   # seconds per cut cycle (cut fires at ~1.9 s)


# ── Text cards ────────────────────────────────────────────────────────

def _load_font(size: int):
    """Try to load a truetype font; return None if PIL unavailable."""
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


def make_card(H: int, W: int,
              lines: list,              # list of (text, font_scale)
              bg: tuple = (15, 20, 35),
              text_color: tuple = (230, 230, 230)) -> np.ndarray:
    """
    Render a static card frame.
    Requires Pillow for text; falls back to a plain coloured rectangle.
    """
    frame = np.full((H, W, 3), bg, dtype=np.uint8)
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frame   # no PIL – plain colour card

    img  = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)

    base_px = max(H // 13, 22)
    gap_px  = max(H // 35, 10)

    # Pre-render: measure each line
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

def _geom_snapshot(model: mujoco.MjModel, ids: dict) -> dict:
    """Capture rgba / contype / conaffinity for the affected geoms."""
    return {
        k: {
            'rgba'   : model.geom_rgba[v].copy(),
            'contype': int(model.geom_contype[v]),
            'conaff' : int(model.geom_conaffinity[v]),
        }
        for k, v in ids.items()
    }


def _geom_restore(model: mujoco.MjModel, ids: dict, snap: dict) -> None:
    for k, v in ids.items():
        s = snap[k]
        model.geom_rgba[v]       = s['rgba']
        model.geom_contype[v]    = s['contype']
        model.geom_conaffinity[v] = s['conaff']


def reset_cycle(model: mujoco.MjModel, data: mujoco.MjData,
                key_id: int, ids: dict, snap: dict) -> CutTrigger:
    """
    Restore the 4 geoms CutTrigger mutates, reset data to home keyframe
    (which also resets data.time → 0), return a fresh CutTrigger.
    No changes to controller.py or cut_trigger.py needed.
    """
    _geom_restore(model, ids, snap)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    return CutTrigger(model)


# ── Main ──────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cycles',  type=int, default=12,
                        help='Cut cycles (default 12 → ~62 s total)')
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

    def gid(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

    # All geom properties that CutTrigger.perform_cut() modifies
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

    total_dur = TITLE_DURATION + args.cycles * CYCLE_DURATION + END_DURATION
    print(f"Plan: {TITLE_DURATION:.1f}s title + "
          f"{args.cycles}×{CYCLE_DURATION}s cycles + "
          f"{END_DURATION:.1f}s end  =  ~{total_dur:.0f}s @ {args.fps} fps")
    print(f"Output: {out}\n")

    title_card = make_card(H, W, [
        ("PrecisionCutBench",             1.5),
        ("Open-Loop Baseline",            0.65),
        ("Robothon 2025  ·  Claude Code", 0.50),
    ], bg=(15, 20, 38))

    end_card = make_card(H, W, [
        ("Key MuJoCo features",                                   1.1),
        ("Pendulum arm  ·  Hinge joint  ·  Position actuator",    0.55),
        ("Contact detection  ·  One-shot cut trigger",            0.55),
        ("Freejoint physics  ·  Offscreen renderer",              0.55),
    ], bg=(20, 15, 30))

    frame_count = 0
    wall_start  = time.time()

    with mujoco.Renderer(model, H, W) as renderer, \
         imageio.get_writer(out, fps=args.fps) as writer:

        # ── Title card ────────────────────────────────────────────────
        for _ in range(int(TITLE_DURATION * args.fps)):
            writer.append_data(title_card)
            frame_count += 1

        # ── Cut cycles ────────────────────────────────────────────────
        for cycle in range(args.cycles):
            # Reset: restores model geom state + data.time → 0
            cut  = reset_cycle(model, data, key_id, geom_ids, initial_snap)
            ctrl = SwingController()

            next_frame_t = 0.0
            cut_reported = False

            while data.time <= CYCLE_DURATION:
                data.ctrl[0] = ctrl.ctrl_target(data.time)
                mujoco.mj_step(model, data)

                if cut.check_and_cut(model, data):
                    mujoco.mj_forward(model, data)
                    if not cut_reported:
                        print(f"  cycle {cycle+1:2d}/{args.cycles}  "
                              f"CUT t={cut.cut_time:.3f}s  "
                              f"frame {frame_count}")
                        cut_reported = True

                if data.time >= next_frame_t:
                    renderer.update_scene(data, camera=cam)
                    writer.append_data(renderer.render())
                    frame_count += 1
                    next_frame_t += render_dt

            if not cut_reported:
                print(f"  cycle {cycle+1:2d}/{args.cycles}  WARNING: no cut detected")

        # ── End card ──────────────────────────────────────────────────
        for _ in range(int(END_DURATION * args.fps)):
            writer.append_data(end_card)
            frame_count += 1

    wall_elapsed = time.time() - wall_start
    video_dur    = frame_count / args.fps
    file_size    = os.path.getsize(out)

    print(f"\nDone.")
    print(f"  Total frames : {frame_count}")
    print(f"  Video length : {video_dur:.1f} s")
    print(f"  File size    : {file_size/1024:.0f} KB  ({file_size/1024**2:.1f} MB)")
    print(f"  Render time  : {wall_elapsed:.1f} s  "
          f"({wall_elapsed/video_dur:.1f}× real-time)")
    print(f"  Saved to     : {out}")


if __name__ == '__main__':
    main()
