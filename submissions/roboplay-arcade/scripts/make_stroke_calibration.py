"""Close the loop on the one currently-open variable in the striking games: STROKE ENERGY.

robot.swipe() already returns the measured TCP impact speed; minigolf just never closed the loop
on it. Here we (1) sweep the stroke length, measuring impact speed -> roll distance under the
green's rolling friction; (2) fit roll = f(speed) (rolling friction makes it ~quadratic);
(3) INVERT the fit to pick the stroke for a set of TARGET distances and execute them, reporting
predicted-vs-measured roll (the calibration RMSE) — the predicted-vs-measured evidence the
strongest entries ship. Writes results/stroke_calibration.{json,png}. Pure reuse, pure CPU.
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results")

from roboplay import scene as S, measure as M     # noqa: E402
from roboplay.robot import Robot                   # noqa: E402
from roboplay.games import minigolf as G           # noqa: E402

COL = {"bg": (15, 17, 23), "ink": (238, 240, 245), "muted": (150, 158, 172),
       "fit": (90, 220, 200), "pt": (96, 214, 140), "tgt": (255, 196, 84), "grid": (44, 50, 64)}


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


def _putt(seed, follow):
    """One straight putt with stroke length `follow`; return (impact_speed, roll_distance_m)."""
    m, robot, ctx = G.build(seed)
    d = robot.d
    ball0 = M.body_pos(m, d, "ball")
    cz = S.TABLE_H + G.BALL_R
    robot.gripper(False)
    robot.move_to([ball0[0] - 0.09, ball0[1], cz + 0.11], settle=120)
    robot.move_to([ball0[0] - 0.09, ball0[1], cz], settle=110)
    speed = robot.swipe([ball0[0] + follow, ball0[1], cz], ticks=24)
    robot.hold(420)
    ball = M.body_pos(m, d, "ball")
    roll = float(np.hypot(ball[0] - ball0[0], ball[1] - ball0[1]))
    return float(speed), roll


def main():
    os.makedirs(RES, exist_ok=True)
    # 1. Calibration sweep: stroke length -> (impact speed, roll distance)
    follows = np.linspace(0.10, 0.28, 8)
    cal = []
    for fol in follows:
        sp = np.mean([_putt(s, float(fol))[0] for s in range(2)])
        rl = np.mean([_putt(s, float(fol))[1] for s in range(2)])
        cal.append((float(sp), float(rl), float(fol)))
        print(f"  follow {fol:.3f} m -> impact {sp:.3f} m/s, roll {rl*1000:.0f} mm")
    speeds = np.array([c[0] for c in cal])
    rolls = np.array([c[1] for c in cal])
    fols = np.array([c[2] for c in cal])
    # 2. Fit roll = k * speed^2 (rolling friction) and follow -> speed (near-linear)
    k = float(np.sum(rolls * speeds ** 2) / np.sum(speeds ** 4))   # least-squares through origin
    fs_a, fs_b = np.polyfit(fols, speeds, 1)                        # follow -> speed

    def follow_for_distance(D):
        v = float(np.sqrt(max(0.0, D / k)))
        return float(np.clip((v - fs_b) / fs_a, 0.08, 0.30))

    # 3. Predicted-vs-measured: command target roll distances, pick the stroke, execute
    targets = [0.12, 0.16, 0.20, 0.24]
    pvm = []
    for D in targets:
        fol = follow_for_distance(D)
        achieved = np.mean([_putt(s, fol)[1] for s in range(3)])
        pvm.append({"target_m": D, "follow": round(fol, 3), "achieved_m": round(float(achieved), 3)})
        print(f"  target {D*1000:.0f} mm -> stroke {fol:.3f} -> achieved {achieved*1000:.0f} mm")
    rmse = float(np.sqrt(np.mean([(p["target_m"] - p["achieved_m"]) ** 2 for p in pvm])))
    out = {"fit": {"roll_eq": "roll = k * impact_speed^2", "k": round(k, 4),
                   "follow_to_speed": [round(fs_a, 3), round(fs_b, 3)]},
           "calibration": [{"follow": round(c[2], 3), "impact_speed": round(c[0], 3),
                            "roll_m": round(c[1], 3)} for c in cal],
           "predicted_vs_measured": pvm, "rmse_mm": round(rmse * 1000, 1)}
    json.dump(out, open(os.path.join(RES, "stroke_calibration.json"), "w", encoding="utf-8"), indent=2)
    print(f"[OK] results/stroke_calibration.json  RMSE {rmse*1000:.1f} mm")

    # 4. Figure: left = roll vs impact speed + quadratic fit; right = predicted vs measured
    W, H = 1000, 440
    img = Image.new("RGB", (W, H), COL["bg"])
    d = ImageDraw.Draw(img)
    d.text((40, 12), "Closing the loop on stroke energy (rolling friction as a control law)",
           font=_font(19, True), fill=COL["fit"])
    # left panel: roll vs speed
    ox, oy, pw, ph = 70, 60, 380, 320
    smax, rmax = speeds.max() * 1.1, rolls.max() * 1.15
    X = lambda s: ox + pw * s / smax
    Y = lambda r: oy + ph * (1 - r / rmax)
    for gx in range(0, int(smax) + 1):
        d.line([X(gx), oy, X(gx), oy + ph], fill=COL["grid"], width=1)
        d.text((X(gx) - 4, oy + ph + 6), f"{gx}", font=_font(12), fill=COL["muted"])
    fitxs = np.linspace(0, smax, 40)
    d.line([(X(s), Y(k * s ** 2)) for s in fitxs], fill=COL["fit"], width=2)
    for s, r in zip(speeds, rolls):
        d.ellipse([X(s) - 4, Y(r) - 4, X(s) + 4, Y(r) + 4], fill=COL["pt"])
    d.text((ox, oy - 22), "roll distance vs impact speed", font=_font(15, True), fill=COL["ink"])
    d.text((ox + pw - 90, oy + ph + 24), "impact speed (m/s)", font=_font(12), fill=COL["muted"])
    d.text((ox - 40, oy - 4), "roll(m)", font=_font(12), fill=COL["muted"])
    # right panel: predicted vs measured
    ox2 = 560
    lo, hi = 0.08, 0.28
    Xp = lambda v: ox2 + pw * (v - lo) / (hi - lo)
    Yp = lambda v: oy + ph * (1 - (v - lo) / (hi - lo))
    d.line([(Xp(lo), Yp(lo)), (Xp(hi), Yp(hi))], fill=COL["muted"], width=1)   # ideal y=x
    for p in pvm:
        d.ellipse([Xp(p["target_m"]) - 5, Yp(p["achieved_m"]) - 5,
                   Xp(p["target_m"]) + 5, Yp(p["achieved_m"]) + 5], fill=COL["tgt"])
    d.text((ox2, oy - 22), f"commanded vs achieved roll  (RMSE {rmse*1000:.0f} mm)",
           font=_font(15, True), fill=COL["ink"])
    d.text((ox2 + pw - 90, oy + ph + 24), "commanded (m)", font=_font(12), fill=COL["muted"])
    d.text((ox2 - 40, oy - 4), "achieved(m)", font=_font(12), fill=COL["muted"])
    img.save(os.path.join(RES, "stroke_calibration.png"))
    print("[OK] results/stroke_calibration.png", img.size)


if __name__ == "__main__":
    sys.exit(main())
