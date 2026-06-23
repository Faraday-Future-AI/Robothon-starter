"""Domain-randomization robustness study (the field-standard Control proof) -> committed JSON +
a two-panel figure the AI panel can read:
  results/robustness.json     - both sweeps + every committed per-seed trial (countable X/N)
  results/dr_robustness.png   - left: closed-vs-open crush-avoidance vs placement randomization
                                (the degradation curve); right: crush-avoidance vs force-sensor noise.

Run with `python run.py --robustness` (kept off the fast core benchmark path). Pure CPU, PIL only.
"""
from __future__ import annotations
import json
import os
import sys
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results")

from roboplay import benchmark     # noqa: E402

COL = {"bg": (15, 17, 23), "ink": (238, 240, 245), "muted": (150, 158, 172),
       "closed": (96, 214, 140), "open": (240, 96, 96), "grid": (44, 50, 64), "accent": (90, 220, 200)}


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


def _panel(d, ox, oy, w, h, title, xs, series, xlabel, xmax):
    pad_l, pad_b, pad_t = 50, 46, 44
    pw, ph = w - pad_l - 24, h - pad_b - pad_t
    d.text((ox + pad_l, oy + 8), title, font=_font(17, True), fill=COL["ink"])
    X = lambda v: ox + pad_l + pw * (v / xmax if xmax else 0)
    Y = lambda pct: oy + pad_t + ph * (1 - pct / 100.0)
    for g in (0, 25, 50, 75, 100):
        d.line([ox + pad_l, Y(g), ox + pad_l + pw, Y(g)], fill=COL["grid"], width=1)
        d.text((ox + pad_l - 34, Y(g) - 8), f"{g}", font=_font(13), fill=COL["muted"])
    d.text((ox + pad_l - 40, oy + pad_t - 22), "%", font=_font(13), fill=COL["muted"])
    d.text((ox + pad_l, oy + h - 20), xlabel, font=_font(13), fill=COL["muted"])
    for label, col, pts in series:
        pp = [(X(x), Y(y)) for x, y in zip(xs, pts)]
        if len(pp) > 1:
            d.line(pp, fill=col, width=3)
        for px, py in pp:
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col)
    ly = oy + pad_t + 4
    for label, col, _pts in series:
        d.line([ox + pad_l + 14, ly + 8, ox + pad_l + 42, ly + 8], fill=col, width=4)
        d.text((ox + pad_l + 50, ly), label, font=_font(13), fill=COL["ink"])
        ly += 20


def main(replot_only=False):
    os.makedirs(RES, exist_ok=True)
    jpath = os.path.join(RES, "robustness.json")
    if replot_only and os.path.exists(jpath):
        summary = json.load(open(jpath, encoding="utf-8"))["summary"]
        print("[replot] from existing robustness.json")
    else:
        print("running domain-randomization sweeps (this is the --robustness path, ~minutes)...")
        summary, trials = benchmark.dr_ablation()
        json.dump({"summary": summary, "trials": trials},
                  open(jpath, "w", encoding="utf-8"), indent=2)
        print("[OK] results/robustness.json", summary["randomization"]["headline"])

    W, H = 1080, 460
    img = Image.new("RGB", (W, H), COL["bg"])
    d = ImageDraw.Draw(img)
    d.text((40, 12), "Robustness under domain randomization - the feedback earns its keep",
           font=_font(20, True), fill=COL["accent"])
    rnd = summary["randomization"]["levels"]
    xs = [r["placement_mm"] for r in rnd]
    _panel(d, 20, 50, 520, H - 60,
           "crush-avoidance vs placement randomization",
           xs,
           [("closed-loop (force-regulated)", COL["closed"], [r["closed_crush_avoidance"] * 100 for r in rnd]),
            ("open-loop (blind slam)", COL["open"], [r["open_crush_avoidance"] * 100 for r in rnd])],
           "placement +/- mm", max(xs))
    nz = summary["sensor_noise"]["levels"]
    xs2 = [r["sigma_N"] for r in nz]
    _panel(d, 555, 50, 510, H - 60,
           "crush-avoidance vs force-sensor noise",
           xs2,
           [("closed-loop", COL["closed"], [r["crush_avoidance"] * 100 for r in nz])],
           "sensor noise sigma (N)", max(xs2))
    img.save(os.path.join(RES, "dr_robustness.png"))
    print("[OK] results/dr_robustness.png", img.size)


if __name__ == "__main__":
    sys.exit(main())
