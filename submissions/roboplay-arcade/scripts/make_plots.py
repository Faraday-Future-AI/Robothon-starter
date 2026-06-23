"""Render results/scoreboard.png — a bar chart of each game's mean arcade score.
Reads results/benchmark.json (run `python run.py` first). Uses PIL only.
"""
from __future__ import annotations
import json
import os
import sys
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")


def _font(sz, bold=False):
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
        return ImageFont.load_default(size=sz)   # Pillow >= 10.1 scalable default
    except TypeError:
        return ImageFont.load_default()


def main():
    with open(os.path.join(RESULTS, "benchmark.json"), encoding="utf-8") as fp:
        data = json.load(fp)
    pg = data["summary"]["per_game"]
    games = list(pg.values())

    W, H = 1000, 560
    bg, panel, ink, muted, accent, ok = (16, 18, 24), (24, 27, 36), (236, 240, 245), \
        (150, 158, 172), (90, 220, 200), (96, 214, 140)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    d.text((40, 30), "RoboPlay Arcade — Scoreboard", font=_font(34, True), fill=ink)
    d.text((40, 76), f"mean points per game over {games[0]['n_trials']} seeds  "
                     f"(overall {data['summary']['overall_mean_points']:.1f} / 100)",
           font=_font(18), fill=muted)

    x0, y0, bw, gap = 70, 460, 170, 60
    top, scale = 140, (460 - 140) / 100.0
    for i, g in enumerate(games):
        bx = x0 + i * (bw + gap)
        h = int(g["mean_points"] * scale)
        d.rectangle([bx, y0 - int(100 * scale), bx + bw, y0], fill=panel)
        d.rectangle([bx, y0 - h, bx + bw, y0], fill=accent if g["mean_points"] >= 95 else ok)
        d.text((bx + bw / 2, y0 - h - 30), f"{g['mean_points']:.0f}", font=_font(26, True),
               fill=ink, anchor="ma")
        d.text((bx + bw / 2, y0 + 12), g["title"], font=_font(17, True), fill=ink, anchor="ma")
        d.text((bx + bw / 2, y0 + 36), f"win {g['success_rate']*100:.0f}%", font=_font(14),
               fill=muted, anchor="ma")
    d.text((40, H - 30), "every score measured from MuJoCo physics — python run.py",
           font=_font(14), fill=muted)
    out = os.path.join(RESULTS, "scoreboard.png")
    img.save(out)
    print(f"[OK] {out}")


if __name__ == "__main__":
    sys.exit(main())
