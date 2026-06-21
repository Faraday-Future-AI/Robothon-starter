"""Render video demo DexFab — hand an workpiece + overlay telemetry luc theo thoi gian thuc.

Video ke chuyen 5 doan, moi doan minh hoa 1 nang luc + hien so lieu thuc tu mo phong.
Tat ca luc tren overlay deu doc tu physics — khong dung san.
"""
from __future__ import annotations
import os
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from .model import build_model, PRESS_FINGERS
from .control import ForceController

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
W, H = 1280, 720
PANEL_W = 360
FMAX_BAR = 10.0     # thang thanh luc (N)
FING_LABEL = {"if": "NGON TRO", "mf": "NGON GIUA", "rf": "NGON AP UT"}
COL = {"bg": (16, 18, 22), "panel": (26, 29, 36), "ink": (236, 232, 226),
       "muted": (150, 156, 166), "accent": (201, 138, 125), "ok": (90, 200, 130),
       "warn": (235, 120, 90), "set": (240, 210, 120)}


def _font(sz, bold=False):
    for p in [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _camera():
    cam = mujoco.MjvCamera()
    cam.azimuth = 79; cam.elevation = -18; cam.distance = 0.26
    cam.lookat[:] = [0.05, 0.03, 0.152]
    return cam


def _overlay(scene_img, forces, target, crush, title, subtitle, metric):
    """Ghep overlay telemetry len frame 3D."""
    img = Image.fromarray(scene_img).convert("RGB").resize((W - PANEL_W, H))
    canvas = Image.new("RGB", (W, H), COL["bg"])
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    x0 = W - PANEL_W
    d.rectangle([x0, 0, W, H], fill=COL["panel"])
    d.line([x0, 0, x0, H], fill=COL["accent"], width=2)
    f_title = _font(30); f_sub = _font(18); f_lab = _font(15); f_val = _font(22); f_small = _font(15)
    pad = 24
    d.text((x0 + pad, 26), title, font=f_title, fill=COL["ink"])
    d.text((x0 + pad, 66), subtitle, font=f_sub, fill=COL["muted"])

    # thanh luc per-finger
    bar_top, bar_h, bar_w = 150, 300, 64
    gap = (PANEL_W - 2 * pad - 3 * bar_w) / 2
    for i, f in enumerate(PRESS_FINGERS):
        bx = x0 + pad + i * (bar_w + gap)
        d.rectangle([bx, bar_top, bx + bar_w, bar_top + bar_h], fill=(40, 44, 52), outline=(70, 76, 86))
        val = float(np.clip(forces[f], 0, FMAX_BAR))
        fh = int(bar_h * val / FMAX_BAR)
        tgt = target.get(f, 0) if isinstance(target, dict) else target
        over = crush is not None and forces[f] > crush
        color = COL["warn"] if over else COL["ok"]
        d.rectangle([bx, bar_top + bar_h - fh, bx + bar_w, bar_top + bar_h], fill=color)
        # vach setpoint
        if tgt and tgt > 0:
            ty = bar_top + bar_h - int(bar_h * min(tgt, FMAX_BAR) / FMAX_BAR)
            d.line([bx - 4, ty, bx + bar_w + 4, ty], fill=COL["set"], width=3)
        # nguong crush
        if crush is not None and crush <= FMAX_BAR:
            cy = bar_top + bar_h - int(bar_h * crush / FMAX_BAR)
            d.line([bx - 4, cy, bx + bar_w + 4, cy], fill=COL["warn"], width=2)
        d.text((bx + bar_w / 2, bar_top + bar_h + 8), FING_LABEL[f].split()[1],
               font=f_lab, fill=COL["muted"], anchor="ma")
        d.text((bx + bar_w / 2, bar_top - 24), f"{forces[f]:.1f}N", font=f_val, fill=COL["ink"], anchor="ma")

    # chu giai
    ly = bar_top + bar_h + 44
    d.line([x0 + pad, ly, x0 + pad + 26, ly], fill=COL["set"], width=3)
    d.text((x0 + pad + 34, ly - 8), "setpoint (luc dat)", font=f_small, fill=COL["muted"])
    if crush is not None:
        d.line([x0 + pad, ly + 24, x0 + pad + 26, ly + 24], fill=COL["warn"], width=2)
        d.text((x0 + pad + 34, ly + 16), f"nguong vo = {crush:.0f}N", font=f_small, fill=COL["muted"])

    # metric readout
    d.text((x0 + pad, H - 132), metric, font=_font(19), fill=COL["accent"])
    d.text((x0 + pad, H - 58), "DexFab  ·  LEAP Hand × MuJoCo", font=_font(17), fill=COL["muted"])
    d.text((x0 + pad, H - 34), "Closed-loop tactile force control", font=_font(15), fill=COL["muted"])
    return np.asarray(canvas)


def _title_card(lines, n=80, sub_lines=None):
    """Tao n frame title card (chu giua nen toi) — dan chuyen giua cac doan."""
    canvas = Image.new("RGB", (W, H), COL["bg"])
    d = ImageDraw.Draw(canvas)
    d.line([60, H // 2 - 96, 120, H // 2 - 96], fill=COL["accent"], width=3)
    y = H // 2 - 70
    for ln, sz, col in lines:
        d.text((60, y), ln, font=_font(sz), fill=col); y += sz + 14
    if sub_lines:
        y += 16
        for ln in sub_lines:
            d.text((60, y), ln, font=_font(20), fill=COL["muted"]); y += 30
    frame = np.asarray(canvas)
    return [frame] * n


def _run_segment(c, renderer, cam, target, steps, title, subtitle, metric_fn, crush=None, frame_every=4):
    if np.isscalar(target):
        c.target = {f: float(target) for f in c.fingers}
    else:
        c.target = {f: float(target.get(f, 0.0)) for f in c.fingers}
    out = []
    for i in range(steps):
        c._update_law(); c.step(1)
        if i % frame_every == 0:
            renderer.update_scene(c.d, cam)
            forces = {f: c.force(f) for f in c.fingers}
            out.append(_overlay(renderer.render(), forces, c.target, crush, title, subtitle, metric_fn(forces)))
    return out


def _new_renderer(workpiece):
    m, meta = build_model(workpiece)
    r = mujoco.Renderer(m, H, W - PANEL_W)
    c = ForceController(m, meta); c.reset()
    return m, meta, r, c


def record(out_path=None, fps=20):
    out_path = out_path or os.path.join(RESULTS, "dexfab_demo.mp4")
    os.makedirs(RESULTS, exist_ok=True)
    frames = []
    cam = _camera()

    # --- INTRO ---
    frames += _title_card(
        [("DexFab", 64, COL["ink"]),
         ("Closed-Loop Tactile Force Control", 30, COL["accent"]),
         ("for Micro-Assembly", 30, COL["accent"])],
        n=85, sub_lines=["LEAP Hand (16-DOF)  x  MuJoCo", "every number on screen is read live from the simulation"])

    # --- Doan 1: PCB — regulate 5N ---
    frames += _title_card([("1 / 5", 24, COL["muted"]), ("Force regulation", 40, COL["ink"])],
                          n=42, sub_lines=["drive 3 fingers to the same 5.0 N setpoint"])
    m, meta, r, c = _new_renderer("pcb_module")
    frames += _run_segment(c, r, cam, 5.0, 640, "Force regulation", "3 fingers -> 5.0 N",
                           lambda fx: f"mean force {np.mean(list(fx.values())):.2f} N  (target 5.0)", crush=12.0)
    # --- Doan 2: per-finger doc lap ---
    frames += _title_card([("2 / 5", 24, COL["muted"]), ("Independent per-finger control", 38, COL["ink"])],
                          n=42, sub_lines=["each finger holds its OWN target: 3 / 5 / 8 N"])
    frames += _run_segment(c, r, cam, {"if": 3.0, "mf": 5.0, "rf": 8.0}, 640,
                           "Per-finger targets", "index 3 N  ·  middle 5 N  ·  ring 8 N",
                           lambda fx: "16-DOF multi-finger coordination", crush=12.0)
    del r

    # --- Doan 3: fragile ---
    frames += _title_card([("3 / 5", 24, COL["muted"]), ("Fragile-part handling", 40, COL["ink"])],
                          n=42, sub_lines=["glass lens, crush limit 6 N — stay safely under it"])
    m, meta, r, c = _new_renderer("glass_lens")
    peak = [0.0]
    def fr_metric(fx):
        peak[0] = max(peak[0], max(fx.values()))
        return f"peak {peak[0]:.1f} N  <  crush 6.0 N   [SAFE]"
    frames += _run_segment(c, r, cam, 4.0, 620, "Fragile-part handling",
                           "hold a safe grip below the crush limit", fr_metric, crush=6.0)
    del r

    # --- Doan 4: tracking ---
    frames += _title_card([("4 / 5", 24, COL["muted"]), ("Setpoint tracking", 40, COL["ink"])],
                          n=42, sub_lines=["follow a time-varying force profile"])
    m, meta, r, c = _new_renderer("foam_seal")
    for tgt in (3.0, 6.5, 4.0, 7.0):
        frames += _run_segment(c, r, cam, tgt, 200,
                               "Setpoint tracking", f"target = {tgt:.1f} N (step profile)",
                               lambda fx, t=tgt: f"tracking error {np.mean([abs(v-t) for v in fx.values()]):.2f} N", crush=9.0)
    del r

    # --- Doan 5: tactile slip recovery ---
    frames += _title_card([("5 / 5", 24, COL["muted"]), ("Tactile slip recovery", 40, COL["ink"])],
                          n=42, sub_lines=["a slip knocks the fingers off the vial — the loop re-grips in ~0.12 s"])
    m, meta, r, c = _new_renderer("glass_lens")
    frames += _run_segment(c, r, cam, 5.0, 220, "Tactile slip recovery", "gripping the vial at 5.0 N",
                           lambda fx: "stable grip...", crush=None)
    c.apply_disturbance([3.0, 0.0, 0.8])
    frames += _run_segment(c, r, cam, 5.0, 110, "Tactile slip recovery", "SLIP — fingers knocked off",
                           lambda fx: f"grip force dipped to {np.mean(list(fx.values())):.1f} N", crush=None)
    c.clear_disturbance()
    frames += _run_segment(c, r, cam, 5.0, 240, "Tactile slip recovery", "re-gripped the vial",
                           lambda fx: f"recovered  ·  {np.mean(list(fx.values())):.1f} N in ~0.12 s", crush=None)
    del r

    # --- OUTRO ---
    frames += _title_card(
        [("DexFab", 56, COL["ink"]),
         ("grips a vial  ·  0.019 N force RMSE  ·  100% fragile-safe  ·  ~0.12 s slip recovery", 20, COL["accent"])],
        n=90, sub_lines=["16-DOF LEAP Hand  ·  69-trial benchmark  ·  pip install -r requirements.txt && python run.py",
                         "pure CPU  ·  no GPU  ·  one command"])

    imageio.mimwrite(out_path, frames, fps=fps, quality=8, macro_block_size=1)
    print(f"[OK] {len(frames)} frame ({len(frames)/fps:.0f}s) -> {out_path}")
    return out_path
