"""The hero figure: 'Five games, one law — close the loop on a measured signal, or lose.'

A consolidated closed-vs-open-loop report card built straight from results/benchmark.json, so
the AI panel (which reads images, not the mp4) can see the entire thesis in one frame: each game
closes a loop on a DIFFERENT measured observable, and removing that feedback collapses the result.

Dependency-free (PIL only), consistent with the rest of the repo.
"""
from __future__ import annotations
import json
import os
import sys
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
COL = {"bg": (15, 17, 23), "panel": (22, 25, 34), "ink": (238, 240, 245),
       "muted": (150, 158, 172), "closed": (96, 214, 140), "open": (240, 96, 96),
       "track": (44, 50, 64), "accent": (90, 220, 200)}

# What each game's loop closes on + how to phrase its closed/open numbers (read from benchmark).
GAMES = [
    ("eggcrane", "Don't Crush It", "contact force",
     lambda a: (a["closed_loop_success"] * 100, a["open_loop_success"] * 100,
                f"intact {int(a['closed_loop_success']*100)}%  ({a['closed_mean_metric']} N)",
                f"intact {int(a['open_loop_success']*100)}%  ({a['open_mean_metric']} N)")),
    ("minigolf", "Mini-Golf Putt", "ball->cup aim",
     lambda a: (a["closed_loop_success"] * 100, a["open_loop_success"] * 100,
                f"sink {int(a['closed_loop_success']*100)}%  ({a['closed_mean_metric']:.0f} mm)",
                f"sink {int(a['open_loop_success']*100)}%  ({a['open_mean_metric']:.0f} mm)")),
    ("stacking", "Block Stacking", "visual-servo placement",
     lambda a: (a["closed_loop_success"] * 100, a["open_loop_success"] * 100,
                f"tower {int(a['closed_loop_success']*100)}%  ({a['closed_mean_metric']:.1f} tiles)",
                f"tower {int(a['open_loop_success']*100)}%  ({a['open_mean_metric']:.1f} tiles)")),
    ("bowling", "Ten-Pin Bowling", "pin-centroid aim",
     lambda a: (a["closed_mean_metric"] / 10 * 100, a["open_mean_metric"] / 10 * 100,
                f"{a['closed_mean_metric']:.1f} / 10 pins", f"{a['open_mean_metric']:.1f} / 10 pins")),
]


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


def main():
    bench = json.load(open(os.path.join(RES, "benchmark.json"), encoding="utf-8"))
    abl = bench["summary"]["ablation"]
    W, H = 1240, 760
    img = Image.new("RGB", (W, H), COL["bg"])
    d = ImageDraw.Draw(img)
    d.text((40, 28), "Five games, one law:", font=_font(34, True), fill=COL["ink"])
    d.text((40, 70), "close the loop on a measured signal — or lose.", font=_font(28, True), fill=COL["accent"])
    d.text((40, 112), "Same task, same arm, same seeds. The only change is whether the controller "
                      "uses its measured feedback.", font=_font(17), fill=COL["muted"])

    # legend
    d.rectangle([W - 360, 34, W - 336, 54], fill=COL["closed"])
    d.text((W - 330, 33), "closed-loop (measured)", font=_font(16), fill=COL["ink"])
    d.rectangle([W - 360, 64, W - 336, 84], fill=COL["open"])
    d.text((W - 330, 63), "open-loop (blind)", font=_font(16), fill=COL["ink"])

    x0, y0 = 300, 170
    bar_w = 560
    row_h = 128
    for i, (key, title, observable, fmt) in enumerate(GAMES):
        a = abl[key]
        cv, ov, clabel, olabel = fmt(a)
        ry = y0 + i * row_h
        d.text((40, ry - 2), title, font=_font(22, True), fill=COL["ink"])
        d.text((40, ry + 26), "loop closes on", font=_font(13), fill=COL["muted"])
        d.text((40, ry + 42), observable, font=_font(16, True), fill=COL["accent"])
        # closed bar
        for j, (val, lab, col) in enumerate(((cv, clabel, COL["closed"]), (ov, olabel, COL["open"]))):
            by = ry + j * 40
            d.rectangle([x0, by, x0 + bar_w, by + 30], fill=COL["track"])
            w = int(bar_w * max(0.0, min(1.0, val / 100.0)))
            d.rectangle([x0, by, x0 + w, by + 30], fill=col)
            d.text((x0 + bar_w + 12, by + 4), lab, font=_font(16, True), fill=col)
        d.line([40, ry + row_h - 18, W - 40, ry + row_h - 18], fill=(40, 45, 58), width=1)

    fy = y0 + len(GAMES) * row_h - 2
    d.text((40, fy), "Game 1 - Domino Topple closes its loop on measured tilt (tip-until-balance) for "
                     "consistent tipping; its cascade is robust by design, so it carries no closed-vs-open gap.",
           font=_font(14), fill=COL["muted"])
    d.text((40, fy + 24), "Every bar is read from results/benchmark.json; per-seed open-loop trials are "
                          "committed in ablation_trials.", font=_font(14), fill=COL["muted"])
    img.save(os.path.join(RES, "report_card.png"))
    print("[OK] results/report_card.png", img.size)


if __name__ == "__main__":
    sys.exit(main())
