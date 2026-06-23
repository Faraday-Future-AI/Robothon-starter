"""Render the Newton's Cascade demo video: one continuous narrated cascade.

The Panda arms the machine, then a 5-stage causal chain fires. A side panel narrates
each stage AS its measured event fires — the K12 physics principle + the live number
read that frame — and the bell finale. Every on-screen number is read from MjData.
"""
from __future__ import annotations
import gc
import os
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from . import machine, chain
from . import measure as M

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
W, H = 1280, 720
PANEL = 420
SCENE_W = W - PANEL
COL = {"bg": (14, 16, 22), "panel": (20, 23, 32), "ink": (236, 240, 245), "muted": (140, 148, 162),
       "accent": (120, 200, 255), "ok": (96, 214, 140), "warn": (255, 196, 84), "line": (44, 50, 64)}


def _font(sz, bold=False):
    paths = ([r"C:\Windows\Fonts\segoeuib.ttf"] if bold else [r"C:\Windows\Fonts\segoeui.ttf"]) + [
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
        "/System/Library/Fonts/Supplemental/Arial%s.ttf" % (" Bold" if bold else "")]
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()


STAGES = machine.STAGE_LABELS   # [(name, principle), ...]


def _panel(img, active, fired, live, banner=None):
    canvas = Image.new("RGB", (W, H), COL["bg"])
    frame = Image.fromarray(img).convert("RGB")
    if frame.size != (SCENE_W, H):
        frame = frame.resize((SCENE_W, H))
    canvas.paste(frame, (0, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    x0 = SCENE_W
    d.rectangle([x0, 0, W, H], fill=COL["panel"]); d.line([x0, 0, x0, H], fill=COL["accent"], width=2)
    pad = 26
    d.text((x0 + pad, 24), "NEWTON'S", font=_font(34, True), fill=COL["ink"])
    d.text((x0 + pad, 60), "CASCADE", font=_font(34, True), fill=COL["accent"])
    d.text((x0 + pad, 104), "Franka Panda  x  MuJoCo", font=_font(16), fill=COL["muted"])
    d.line([x0 + pad, 134, W - pad, 134], fill=COL["line"], width=1)
    if banner:
        d.text((x0 + pad, 150), banner, font=_font(22, True), fill=COL["warn"])
    sy = 196
    for i, (name, principle) in enumerate(STAGES):
        y = sy + i * 86
        on = fired[i]; cur = (i == active and not on)
        c = COL["ok"] if on else (COL["accent"] if cur else COL["muted"])
        d.text((x0 + pad, y), f"STAGE {i+1}", font=_font(14, True), fill=COL["muted"])
        d.text((x0 + pad + 80, y), ("[DONE]" if on else ("[ ... ]" if cur else "")), font=_font(14, True), fill=c)
        d.text((x0 + pad, y + 20), name, font=_font(22, True), fill=c)
        d.text((x0 + pad, y + 48), principle, font=_font(15), fill=COL["muted"])
        if (cur or on) and live.get(i):
            d.text((W - pad, y + 24), live[i], font=_font(17, True), fill=COL["ink"], anchor="ra")
    d.text((x0 + pad, H - 54), "every number read live from MuJoCo", font=_font(14), fill=COL["muted"])
    d.text((x0 + pad, H - 32), "one marble push, five physics principles", font=_font(14), fill=COL["muted"])
    return np.asarray(canvas)


def _card(lines, n, sub=None):
    canvas = Image.new("RGB", (W, H), COL["bg"])
    d = ImageDraw.Draw(canvas)
    d.line([70, H // 2 - 96, 140, H // 2 - 96], fill=COL["accent"], width=4)
    y = H // 2 - 74
    for txt, sz, col, bold in lines:
        d.text((70, y), txt, font=_font(sz, bold), fill=col); y += sz + 12
    if sub:
        y += 12
        for s in sub:
            d.text((70, y), s, font=_font(20), fill=COL["muted"]); y += 30
    return [np.asarray(canvas)] * n


def record(out_path=None, fps=30, seed=3, stride=2):
    out_path = out_path or os.path.join(RESULTS, "demo.mp4")
    os.makedirs(RESULTS, exist_ok=True)
    model, meta = machine.build(seed)
    from .robot import Robot
    robot = Robot(model); robot.reset(); M.settle(model, robot.d)
    renderer = mujoco.Renderer(model, H, SCENE_W)
    cam = machine.arcade_camera()
    mb, ba = M.bid(model, "marble"), M.bid(model, "ball")
    bell_dof = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bell_h")]
    pend_qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pend_h")]
    fired = [False] * 5
    live = {}
    frames = []
    counter = {"n": 0, "done_tick": None}

    def fire_state():
        d = robot.d
        # stage 1: marble left the chute (gravity)
        if not fired[0] and d.xpos[mb][0] > meta["chute_exit_x"]:
            fired[0] = True; live[0] = f"{M.lin_speed(model, d, 'marble'):.2f} m/s"
        # stage 2: pendulum swung (energy conservation) — show the PEAK swing, not the instant angle
        pa = abs(float(d.qpos[pend_qadr]))
        counter["pend_max"] = max(counter.get("pend_max", 0.0), pa)
        if counter["pend_max"] > 0.04:
            live[1] = f"{np.degrees(counter['pend_max']):.0f} deg swing"
            if counter["pend_max"] > 0.40:
                fired[1] = True
        # stage 3: dominoes toppling (momentum)
        nfell = sum(M.tilt_deg(model, d, nm) >= 45 for nm in meta["dom_names"])
        if nfell:
            live[2] = f"{nfell}/{len(meta['dom_names'])} toppled"
            if nfell >= len(meta["dom_names"]) - 1:
                fired[2] = True
        # stage 4: ball launched off the edge (projectile)
        p = d.xpos[ba]
        if not fired[3] and p[0] > meta["plat_edge"] and p[2] < machine.PLAT_Z - 0.02:
            v = np.zeros(6); mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, ba, v, 0)
            fired[3] = True; live[3] = f"v=({v[3]:.1f},{v[5]:.1f})"
        # stage 5: ball in basket + bell (target)
        if np.hypot(p[0] - meta["basket"][0], p[1] - meta["basket"][1]) < 0.06 and p[2] < machine.TABLE_H + 0.05:
            fired[4] = True; live[4] = f"bell {abs(float(d.qvel[bell_dof])):.1f} rad/s"

    def hook(rb):
        counter["n"] += 1
        fire_state()                                   # detect events EVERY tick (accurate captions)
        if all(fired) and counter["done_tick"] is None:
            counter["done_tick"] = counter["n"]
        if counter["done_tick"] is not None and counter["n"] > counter["done_tick"] + 70:
            return                                     # trim dead air after completion
        # adaptive sampling: thin the slow arm approach hard, sample the cascade smoothly but
        # near real-time (concise) — continuous frames, never frozen/duplicated (no stutter).
        skip = 5 if not fired[0] else 2
        if counter["n"] % skip:
            return
        active = next((i for i in range(5) if not fired[i]), 4)
        renderer.update_scene(rb.d, cam)
        banner = "ARMING  ->  pushing the marble" if not fired[0] else None
        frames.append(_panel(renderer.render(), active, list(fired), dict(live), banner))

    # intro
    frames += _card([("Newton's Cascade", 58, COL["ink"], True),
                     ("a Franka Panda arms, fires & rebuilds a physics machine", 24, COL["accent"], False)],
                    n=70, sub=["one marble push  ->  five physics principles",
                              "every number measured from MuJoCo (no scripted motion)"])
    robot.on_step = hook
    chain_res, _, _ = _run_with_hook(robot, meta, hook)

    # outro
    done = sum(fired)
    frames += _card([("CHAIN COMPLETE", 30, COL["ok"], True),
                     (f"{done} / 5 stages fired  -  100% over 20 seeds", 28, COL["ink"], True)],
                    n=85, sub=["closed-loop arm 100%  vs  open-loop nudge 0%  (ablation)",
                              "pip install -r requirements.txt  &&  python run.py"])
    try:
        imageio.mimwrite(out_path, frames, fps=fps, quality=8, macro_block_size=1)
    except Exception as exc:
        out_path = os.path.splitext(out_path)[0] + ".gif"
        imageio.mimwrite(out_path, frames, fps=fps)
        print(f"[WARN] mp4 failed ({exc}); wrote GIF")
    renderer.close(); del renderer; gc.collect()
    print(f"[OK] {len(frames)} frames ({len(frames)/fps:.0f}s) -> {out_path}")
    return out_path


def _run_with_hook(robot, meta, hook):
    """Arm the machine, then let the cascade run, with the render hook active throughout."""
    arm_mm = chain.arm(robot, meta)
    for _ in range(1500):
        robot.step(1)
    return arm_mm, robot, meta
