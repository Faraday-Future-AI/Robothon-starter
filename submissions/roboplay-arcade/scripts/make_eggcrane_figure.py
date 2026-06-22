"""Render the egg-crane's headline figures straight from the simulation:

  results/crush_vs_save.png  - same block, two modes, side by side: the closed-loop grip
                               holds it INTACT, the open-loop slam CRACKS it. Peak grip
                               force annotated on each.
  results/fragile_plot.png   - grip force vs time for both modes with the fragile budget
                               line, so the force regulation is visible at a glance.
  results/crush_vs_save.gif  - the two grips animated side by side.

Dependency-free plotting (PIL only), so it runs on the same stack as the rest of the repo.
"""
from __future__ import annotations
import os
import sys
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results")

from roboplay import scene, measure as M     # noqa: E402
from roboplay.games import eggcrane as G      # noqa: E402

SEED = 4
RW, RH = 720, 720
COL = {"bg": (14, 16, 22), "ink": (238, 240, 245), "muted": (150, 158, 172),
       "ok": (96, 214, 140), "bad": (240, 96, 96), "budget": (255, 196, 84),
       "grid": (44, 50, 64)}


def _font(sz, bold=False):
    for p in ([r"C:\Windows\Fonts\segoeuib.ttf"] if bold else [r"C:\Windows\Fonts\segoeui.ttf"]) + [
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else "")]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()


def run_mode(open_loop):
    """Play the egg-crane once, capturing a force-vs-time trace and rendered frames."""
    model, robot, ctx = G.build(SEED)
    renderer = mujoco.Renderer(model, RH, RW)
    cam = scene.arcade_camera()
    cam.distance = 0.95
    cam.lookat[:] = [0.44, 0.0, scene.TABLE_H + 0.06]
    trace, frames = [], []
    cnt = {"n": 0}

    def logger(rb):
        f = M.grasp_force(rb.m, rb.d, "glass")
        trace.append(f)
        cnt["n"] += 1
        if cnt["n"] % 3 == 0:
            renderer.update_scene(rb.d, cam)
            frames.append((np.asarray(renderer.render()).copy(), f))

    robot.on_step = logger
    raw = G.play(robot, ctx, open_loop=open_loop)
    robot.on_step = None
    renderer.close()
    return raw, trace, frames


def _hero_frame(frames, raw):
    """Pick a frame where the block is in the air (mid-handling) to show the grip."""
    # frames late enough to be past the grasp; choose ~55% through.
    i = int(len(frames) * 0.55)
    return frames[min(i, len(frames) - 1)]


def make_side_by_side(closed, openl):
    (cr_raw, _ct, cf), (or_raw, _ot, of) = closed, openl
    cimg, cforce = _hero_frame(cf, cr_raw)
    oimg, oforce = _hero_frame(of, or_raw)
    cw = 520
    panels = []
    for img, raw, label, good in ((cimg, cr_raw, "CLOSED-LOOP", True),
                                  (oimg, or_raw, "OPEN-LOOP", False)):
        im = Image.fromarray(img).convert("RGB").resize((cw, cw))
        d = ImageDraw.Draw(im, "RGBA")
        verdict = "INTACT" if not raw["cracked"] else "CRACKED"
        col = COL["ok"] if not raw["cracked"] else COL["bad"]
        d.rectangle([0, 0, cw, 56], fill=(0, 0, 0, 150))
        d.text((16, 12), label, font=_font(26, True), fill=COL["ink"])
        d.rectangle([0, cw - 92, cw, cw], fill=(0, 0, 0, 150))
        d.text((16, cw - 86), f"peak grip  {raw['peak_grip_N']:.1f} N", font=_font(24, True), fill=COL["ink"])
        d.text((16, cw - 52), f"budget {raw['force_budget_N']:.1f} N  ->  {verdict}",
               font=_font(22, True), fill=col)
        d.rectangle([0, 0, cw - 1, cw - 1], outline=col, width=5)
        panels.append(im)
    gap = 20
    W = cw * 2 + gap
    canvas = Image.new("RGB", (W, cw + 70), COL["bg"])
    canvas.paste(panels[0], (0, 70))
    canvas.paste(panels[1], (cw + gap, 70))
    d = ImageDraw.Draw(canvas)
    d.text((16, 16), "Don't Crush It  -  same block, same arm, the only difference is the control loop",
           font=_font(24, True), fill=COL["ink"])
    canvas.save(os.path.join(RES, "crush_vs_save.png"))
    print("[OK] results/crush_vs_save.png", canvas.size)


def make_force_plot(closed, openl):
    (cr_raw, ct, _cf), (or_raw, ot, _of) = closed, openl
    W, H = 900, 460
    pad_l, pad_r, pad_t, pad_b = 78, 24, 56, 56
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    budget = cr_raw["force_budget_N"]
    n = max(len(ct), len(ot))
    ymax = max(budget * 1.25, max(ct + ot) * 1.1)
    img = Image.new("RGB", (W, H), COL["bg"])
    d = ImageDraw.Draw(img)
    d.text((pad_l, 16), "Grip force vs time  -  fragile-handling control", font=_font(22, True), fill=COL["ink"])

    def X(i):
        return pad_l + pw * (i / max(1, n - 1))

    def Y(f):
        return pad_t + ph * (1 - f / ymax)

    # gridlines + y labels (N)
    for fv in range(0, int(ymax) + 1):
        y = Y(fv)
        d.line([pad_l, y, W - pad_r, y], fill=COL["grid"], width=1)
        d.text((pad_l - 30, y - 9), f"{fv}", font=_font(15), fill=COL["muted"])
    d.text((20, pad_t - 4), "N", font=_font(15), fill=COL["muted"])
    d.text((W - pad_r - 70, H - 30), "time ->", font=_font(15), fill=COL["muted"])

    # budget line
    yb = Y(budget)
    d.line([pad_l, yb, W - pad_r, yb], fill=COL["budget"], width=2)
    d.text((W - pad_r - 150, yb - 22), f"fragile budget {budget:.1f} N",
           font=_font(16, True), fill=COL["budget"])

    for trace, col, label in ((ot, COL["bad"], "open-loop (slam)"),
                              (ct, COL["ok"], "closed-loop (regulated)")):
        pts = [(X(i), Y(f)) for i, f in enumerate(trace)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=3)

    # Zoomed inset on the first ~0.4 s, where the two controllers actually DIVERGE: open-loop
    # slams to its peak the instant it touches; closed-loop ramps gently to the hold. (The full
    # traces sit near each other at ~2 N afterwards, so this inset carries the real difference.)
    ix0, iy0, iw, ih = W - 348, 70, 300, 150
    d.rectangle([ix0, iy0, ix0 + iw, iy0 + ih], fill=(20, 23, 32), outline=COL["grid"])
    d.text((ix0 + 8, iy0 + 4), "first 0.4 s (contact transient)", font=_font(13), fill=COL["muted"])
    nz = min(len(ct), len(ot), 22)
    ixf = lambda i: ix0 + 12 + (iw - 24) * (i / max(1, nz - 1))
    iyf = lambda f: iy0 + ih - 10 - (ih - 36) * (f / ymax)
    d.line([ix0 + 12, iyf(budget), ix0 + iw - 12, iyf(budget)], fill=COL["budget"], width=1)
    for trace, col in ((ot, COL["bad"]), (ct, COL["ok"])):
        pts = [(ixf(i), iyf(trace[i])) for i in range(nz)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
    # legend
    ly = pad_t + 6
    for col, label in ((COL["ok"], f"closed-loop: peak {cr_raw['peak_grip_N']:.1f} N -> INTACT"),
                       (COL["bad"], f"open-loop: peak {or_raw['peak_grip_N']:.1f} N -> CRACKED")):
        d.line([W - pad_r - 250, ly + 8, W - pad_r - 220, ly + 8], fill=col, width=4)
        d.text((W - pad_r - 212, ly), label, font=_font(15), fill=COL["ink"])
        ly += 24
    img.save(os.path.join(RES, "fragile_plot.png"))
    print("[OK] results/fragile_plot.png", img.size)


def make_gif(closed, openl):
    (_cr, _ct, cf), (_or, _ot, of) = closed, openl
    nb = min(len(cf), len(of))
    if nb < 4:
        return
    step = max(1, nb // 80)
    gw = 300
    out = []
    for i in range(0, nb, step):
        a = Image.fromarray(cf[i][0]).convert("RGB").resize((gw, gw))
        b = Image.fromarray(of[i][0]).convert("RGB").resize((gw, gw))
        da, db = ImageDraw.Draw(a), ImageDraw.Draw(b)
        da.text((8, 6), "closed-loop", font=_font(18, True), fill=COL["ok"])
        db.text((8, 6), "open-loop", font=_font(18, True), fill=COL["bad"])
        canvas = Image.new("RGB", (gw * 2 + 8, gw), COL["bg"])
        canvas.paste(a, (0, 0))
        canvas.paste(b, (gw + 8, 0))
        out.append(np.asarray(canvas))
    imageio.mimwrite(os.path.join(RES, "crush_vs_save.gif"), out, fps=14, loop=0)
    print("[OK] results/crush_vs_save.gif", len(out), "frames")


def make_tracking_plot():
    """Stepped-setpoint force tracking: command the grip loop through a schedule and plot
    commanded (dashed) vs MEASURED (solid) contact force — the dexterous-hand entries' signature
    force-quality figure. Annotates the whole-schedule tracking RMSE."""
    tr = G.force_tracking_trial(0)
    t, cmd, meas, segs = tr["t"], tr["cmd"], tr["meas"], tr["segments"]
    W, H = 900, 440
    pad_l, pad_r, pad_t, pad_b = 78, 24, 56, 52
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    ymax = max(max(cmd), max(meas)) * 1.2
    n = len(t)
    img = Image.new("RGB", (W, H), COL["bg"])
    d = ImageDraw.Draw(img)
    d.text((pad_l, 16), "Stepped-setpoint grip-force tracking", font=_font(22, True), fill=COL["ink"])
    X = lambda i: pad_l + pw * (i / max(1, n - 1))
    Y = lambda f: pad_t + ph * (1 - f / ymax)
    for fv in range(0, int(ymax) + 1):
        d.line([pad_l, Y(fv), W - pad_r, Y(fv)], fill=COL["grid"], width=1)
        d.text((pad_l - 26, Y(fv) - 9), f"{fv}", font=_font(15), fill=COL["muted"])
    d.text((20, pad_t - 4), "N", font=_font(15), fill=COL["muted"])
    # commanded staircase (dashed) + measured (solid)
    cmd_pts = [(X(i), Y(cmd[i])) for i in range(n)]
    for i in range(0, n - 1, 6):
        d.line([cmd_pts[i], cmd_pts[min(i + 3, n - 1)]], fill=COL["budget"], width=2)
    meas_pts = [(X(i), Y(meas[i])) for i in range(n)]
    d.line(meas_pts, fill=COL["ok"], width=3)
    # per-segment RMSE labels
    seg_len = n // max(1, len(segs))
    for k, s in enumerate(segs):
        cx = X(k * seg_len + seg_len // 2)
        d.text((cx - 34, Y(s["target_N"]) - 40), f"{s['target_N']}N", font=_font(15, True), fill=COL["budget"])
        d.text((cx - 40, Y(s["target_N"]) - 22), f"RMSE {s['rmse_N']:.3f}", font=_font(13), fill=COL["muted"])
    d.text((pad_l, H - 30), f"commanded (orange) vs measured (green) - whole-schedule tracking RMSE "
                            f"{tr['overall_rmse_N']:.3f} N", font=_font(16), fill=COL["ink"])
    img.save(os.path.join(RES, "tracking_plot.png"))
    print("[OK] results/tracking_plot.png", img.size, "overall RMSE", tr["overall_rmse_N"], "N")


def main():
    os.makedirs(RES, exist_ok=True)
    closed = run_mode(False)
    openl = run_mode(True)
    print(f"closed peak {closed[0]['peak_grip_N']} N cracked={closed[0]['cracked']} | "
          f"open peak {openl[0]['peak_grip_N']} N cracked={openl[0]['cracked']}")
    make_side_by_side(closed, openl)
    make_force_plot(closed, openl)
    make_tracking_plot()
    make_gif(closed, openl)


if __name__ == "__main__":
    sys.exit(main())
