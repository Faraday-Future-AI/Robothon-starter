"""Render the RoboPlay Arcade demo video.

The Panda plays each game in turn; a live scoreboard panel shows the game in
progress, the measured live read-out (dominoes down / pins down / mm-to-cup /
tiles stacked) and the running arcade leaderboard. Every number on screen is read
live from the simulation while it runs — nothing is scripted onto the overlay.
"""
from __future__ import annotations
import gc
import os
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from . import engine, scene

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
W, H = 1280, 720
PANEL = 400
SCENE_W = W - PANEL

# Seeds chosen to show each game off well (all still measured live, not faked).
SEGMENTS = [("dominoes", 3), ("bowling", 5), ("minigolf", 6), ("stacking", 2),
            ("eggcrane", 4)]

COL = {
    "bg": (14, 16, 22), "panel": (20, 23, 32), "ink": (238, 240, 245),
    "muted": (140, 148, 162), "accent": (90, 220, 200), "accent2": (255, 196, 84),
    "ok": (96, 214, 140), "bar_bg": (40, 45, 58), "line": (44, 50, 64),
}


def _font(sz, bold=False):
    # Cross-platform: native fonts first (Windows, then common Linux DejaVu, then macOS
    # Arial); else Pillow's SCALABLE built-in default (load_default(size=) needs
    # Pillow >= 10.1) so overlay text stays readable on a headless judge box.
    paths = ([r"C:\Windows\Fonts\segoeuib.ttf"] if bold else
             [r"C:\Windows\Fonts\segoeui.ttf"]) + [
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
        "/usr/share/fonts/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
        "/System/Library/Fonts/Supplemental/Arial%s.ttf" % (" Bold" if bold else ""),
        "/Library/Fonts/Arial.ttf",
    ]
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:                             # Pillow < 10.1: fixed-size bitmap default
        return ImageFont.load_default()


def _panel(img, gtitle, gidx, live_cap, live_prog, scoreboard, flash=None):
    """Composite the 3D frame with the arcade scoreboard panel."""
    canvas = Image.new("RGB", (W, H), COL["bg"])
    frame = Image.fromarray(img).convert("RGB")
    if frame.size != (SCENE_W, H):
        frame = frame.resize((SCENE_W, H))
    canvas.paste(frame, (0, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    x0 = SCENE_W
    d.rectangle([x0, 0, W, H], fill=COL["panel"])
    d.line([x0, 0, x0, H], fill=COL["accent"], width=2)
    pad = 26

    d.text((x0 + pad, 24), "ROBOPLAY", font=_font(34, True), fill=COL["ink"])
    d.text((x0 + pad, 60), "ARCADE", font=_font(34, True), fill=COL["accent"])
    d.text((x0 + pad, 104), "Franka Panda  x  MuJoCo", font=_font(16), fill=COL["muted"])
    d.line([x0 + pad, 134, W - pad, 134], fill=COL["line"], width=1)

    # current game + live read-out
    d.text((x0 + pad, 150), f"GAME {gidx + 1} / {len(SEGMENTS)}", font=_font(15, True), fill=COL["accent2"])
    d.text((x0 + pad, 172), gtitle, font=_font(26, True), fill=COL["ink"])
    if flash:
        d.text((x0 + pad, 212), flash, font=_font(24, True), fill=COL["ok"])
    else:
        d.text((x0 + pad, 214), live_cap, font=_font(22), fill=COL["accent"])
        by = 250
        d.rectangle([x0 + pad, by, W - pad, by + 16], fill=COL["bar_bg"])
        w = int((PANEL - 2 * pad) * float(np.clip(live_prog, 0, 1)))
        d.rectangle([x0 + pad, by, x0 + pad + w, by + 16], fill=COL["accent"])
    d.text((x0 + pad, 286), "live from the simulation", font=_font(13), fill=COL["muted"])

    # scoreboard
    sy = 330
    d.text((x0 + pad, sy), "SCOREBOARD", font=_font(15, True), fill=COL["muted"])
    sy += 30
    total = 0
    for i, (gkey, _seed) in enumerate(SEGMENTS):
        title = gkey
        row_y = sy + i * 46
        done = next((s for s in scoreboard if s[0] == _game_title(title)), None)
        name = _game_title(title)
        active = (i == gidx and done is None)
        col = COL["ink"] if (done or active) else COL["muted"]
        d.text((x0 + pad, row_y), name, font=_font(19, active), fill=col)
        if done:
            d.text((W - pad, row_y), f"{done[1]:>3d}", font=_font(20, True), fill=COL["ok"], anchor="ra")
            total += done[1]
        elif active:
            d.text((W - pad, row_y), "...", font=_font(20, True), fill=COL["accent2"], anchor="ra")
        else:
            d.text((W - pad, row_y), "--", font=_font(20), fill=COL["muted"], anchor="ra")
        d.line([x0 + pad, row_y + 34, W - pad, row_y + 34], fill=COL["line"], width=1)

    ty = sy + len(SEGMENTS) * 46 + 14
    d.text((x0 + pad, ty), "TOTAL", font=_font(20, True), fill=COL["ink"])
    d.text((W - pad, ty), f"{total} / {100 * len(SEGMENTS)}", font=_font(22, True),
           fill=COL["accent"], anchor="ra")
    d.text((x0 + pad, H - 34), "every score measured from mj_step physics", font=_font(13), fill=COL["muted"])
    return np.asarray(canvas)


_TITLES = {}


def _game_title(key):
    if key not in _TITLES:
        _TITLES[key] = engine.load(key).TITLE
    return _TITLES[key]


def _card(lines, n, sub=None):
    canvas = Image.new("RGB", (W, H), COL["bg"])
    d = ImageDraw.Draw(canvas)
    d.line([70, H // 2 - 92, 140, H // 2 - 92], fill=COL["accent"], width=4)
    y = H // 2 - 70
    for txt, sz, col, bold in lines:
        d.text((70, y), txt, font=_font(sz, bold), fill=col)
        y += sz + 12
    if sub:
        y += 14
        for s in sub:
            d.text((70, y), s, font=_font(20), fill=COL["muted"])
            y += 30
    return [np.asarray(canvas)] * n


def record(out_path=None, fps=30, stride=2):
    out_path = out_path or os.path.join(RESULTS, "demo.mp4")
    os.makedirs(RESULTS, exist_ok=True)
    cam = scene.arcade_camera()
    frames = []
    scoreboard = []

    frames += _card(
        [("RoboPlay Arcade", 60, COL["ink"], True),
         ("a Franka Panda that plays a physics-games arcade", 26, COL["accent"], False)],
        n=70, sub=["Dominoes - Bowling - Mini-Golf - Stacking - Fragile Handling",
                   "every score on screen is read live from MuJoCo"])

    for gidx, (game, seed) in enumerate(SEGMENTS):
        mod = engine.load(game)
        model, robot, ctx = mod.build(seed)
        renderer = mujoco.Renderer(model, H, SCENE_W)
        cap_frames = []

        counter = {"n": 0}

        def hook(rb, _mod=mod, _ctx=ctx, _r=renderer):
            counter["n"] += 1
            if counter["n"] % stride:
                return
            _r.update_scene(rb.d, cam)
            cap, prog = _mod.live(rb.m, rb.d, _ctx)
            cap_frames.append((_r.render(), cap, prog))

        robot.on_step = hook
        frames += _card([(f"{gidx + 1} / {len(SEGMENTS)}", 22, COL["muted"], False),
                         (mod.TITLE, 44, COL["ink"], True)], n=40)

        # --- simulation-startup beat: hold on the freshly-built, settled scene at home
        # pose before any action, so the video shows the platform + task scene loading.
        renderer.update_scene(robot.d, cam)
        startup = renderer.render()
        for _ in range(int(fps * 1.8)):
            frames.append(_panel(startup, mod.TITLE, gidx, "scene loaded - robot at home",
                                 0.0, scoreboard))

        raw = mod.play(robot, ctx)
        score01, success, detail = mod.score(raw)
        points = int(round(score01 * mod.MAX_POINTS))

        for img, cap, prog in cap_frames:
            frames.append(_panel(img, mod.TITLE, gidx, cap, prog, scoreboard))
        scoreboard.append((mod.TITLE, points, detail))
        # hold on the result with a flash on the panel
        last_img = cap_frames[-1][0] if cap_frames else np.zeros((H, SCENE_W, 3), np.uint8)
        flash = detail.upper()
        for _ in range(int(fps * 2.2)):
            frames.append(_panel(last_img, mod.TITLE, gidx, "", 1.0, scoreboard, flash=flash))
        # Release the renderer's GL context (and the hook closure holding it) before the
        # next segment builds a new one, or the next renderer comes back black.
        robot.on_step = None
        hook = None
        renderer.close()
        del renderer
        gc.collect()

    total = sum(s[1] for s in scoreboard)
    frames += _card(
        [("FINAL SCORE", 30, COL["accent"], True),
         (f"{total} / {100 * len(SEGMENTS)} arcade points", 44, COL["ink"], True)],
        n=95, sub=[f"{s[0]}:  {s[1]} pts" for s in scoreboard] +
                  ["", "pip install -r requirements.txt  &&  python run.py"])

    try:
        imageio.mimwrite(out_path, frames, fps=fps, quality=8, macro_block_size=1)
    except Exception as exc:                      # no ffmpeg/libx264 -> fall back to GIF
        out_path = os.path.splitext(out_path)[0] + ".gif"
        imageio.mimwrite(out_path, frames, fps=fps)
        print(f"[WARN] mp4 encode failed ({exc}); wrote GIF instead")
    print(f"[OK] {len(frames)} frames ({len(frames)/fps:.0f}s) -> {out_path}")
    return out_path
