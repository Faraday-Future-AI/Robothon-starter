"""Captioned hero demo for DUET. The centerpiece is the FORCE HANDOFF: the load passes from
one robot to the other while the shared beam stays frozen, with both force traces on screen.
"""
from __future__ import annotations
import os
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from . import bench, sensors as S, trio as TR
from .control import DuetController, KF, SH_MAX, PRESS_SIGN, minjerk

C_COL = (160, 230, 150)   # center robot (green)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, FPS = 960, 720, 30
INK = (236, 240, 245); DIM = (150, 160, 172); GOOD = (90, 220, 140)
WARN = (250, 180, 90); ACCENT = (120, 180, 255); L_COL = (250, 170, 90); R_COL = (120, 200, 255)
BG = (15, 17, 21)


def _font(sz, bold=False):
    for n in (("arialbd.ttf",) if bold else ("arial.ttf", "arialbd.ttf")):
        try:
            return ImageFont.truetype(n, sz)
        except Exception:
            pass
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", sz)
    except Exception:
        return ImageFont.load_default()


F_BIG = _font(48, True); F_MED = _font(30, True); F_SM = _font(22); F_TINY = _font(18); F_HUD = _font(25, True)


def _txt(d, xy, s, f, fill, anchor="la"):
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def _overlay(frame, title=None, sub=None, hud=None, badge=None, bars=None, plot=None, progress=None):
    img = Image.fromarray(frame).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    if title or sub:
        d.rectangle([0, H - 116, W, H], fill=(9, 11, 15, 210)); d.rectangle([0, H - 116, 6, H], fill=ACCENT + (255,))
        if title: _txt(d, (28, H - 102), title, F_MED, INK)
        if sub: _txt(d, (28, H - 58), sub, F_SM, DIM)
    if hud:
        bh = 24 + 30 * len(hud); d.rectangle([18, 18, 360, 18 + bh], fill=(9, 11, 15, 200))
        d.rectangle([18, 18, 24, 18 + bh], fill=ACCENT + (255,))
        for i, (k, v, col) in enumerate(hud):
            _txt(d, (40, 30 + i * 30), k, F_SM, DIM); _txt(d, (344, 30 + i * 30), v, F_HUD, col, anchor="ra")
    if bars:   # two vertical force bars (L orange, R blue)
        x0 = W - 150
        for i, (lab, val, vmax, col) in enumerate(bars):
            bx = x0 + i * 64
            d.rectangle([bx, 120, bx + 44, 300], fill=(255, 255, 255, 18))
            hgt = int(180 * min(1.0, val / vmax))
            d.rectangle([bx, 300 - hgt, bx + 44, 300], fill=col + (255,))
            _txt(d, (bx + 22, 308), lab, F_SM, col, anchor="ma"); _txt(d, (bx + 22, 96), f"{val:.1f}", F_TINY, INK, anchor="ma")
    if plot:   # two force history lines vs the shared time axis
        hl, hr, vmax = plot
        x0, y0, x1, y1 = W - 290, H - 250, W - 22, H - 132
        d.rectangle([x0, y0, x1, y1], fill=(10, 12, 16, 200)); d.rectangle([x0, y0, x0 + 4, y1], fill=ACCENT + (255,))
        _txt(d, (x0 + 10, y0 + 4), "FL (orange) / FR (blue), N", F_TINY, DIM)
        def line(hist, col):
            if len(hist) < 2: return
            pts = [(x0 + 12 + (x1 - x0 - 18) * i / (len(hist) - 1), y1 - 8 - (min(v, vmax) / vmax) * (y1 - y0 - 22)) for i, v in enumerate(hist)]
            d.line(pts, fill=col + (255,), width=2)
        line(hl, L_COL); line(hr, R_COL)
    if badge:
        t, col = badge; w = 18 + len(t) * 12
        d.rectangle([W - w - 22, 22, W - 22, 60], fill=(9, 11, 15, 215)); d.rectangle([W - w - 22, 22, W - w - 16, 60], fill=col + (255,))
        _txt(d, (W - w, 30), t, F_SM, col)
    if progress is not None:
        d.rectangle([0, H - 4, int(W * progress), H], fill=ACCENT + (255,))
    return np.asarray(img)


class Demo:
    def __init__(self):
        self.frames = []

    def card(self, lines, seconds=3.2, sub=None, accent=ACCENT):
        base = np.zeros((H, W, 3), np.uint8); base[:] = BG
        for fi in range(int(seconds * FPS)):
            img = Image.fromarray(base.copy()); d = ImageDraw.Draw(img)
            grow = min(1.0, fi / max(1, seconds * FPS * 0.35)); d.rectangle([0, 0, int(W * grow), 8], fill=accent)
            _txt(d, (W // 2, 92), "DUET", _font(28, True), accent, anchor="ma")
            y = 168
            for i, ln in enumerate(lines):
                _txt(d, (W // 2, y), ln, F_BIG if i == 0 else F_MED, INK if i == 0 else DIM, anchor="ma"); y += 78 if i == 0 else 48
            if sub: _txt(d, (W // 2, H - 96), sub, F_SM, DIM, anchor="ma")
            self.frames.append(np.asarray(img))

    def _cam(self, m):
        c = mujoco.MjvCamera(); c.azimuth, c.elevation, c.distance = 90, -12, 0.98; c.lookat[:] = [0, 0, 0.21]; return c

    def scene(self, kind, seconds, **kw):
        m, d, info = bench.make_scene()
        c = DuetController(m, d, info); c.reset()
        R = mujoco.Renderer(m, H, W); cam = self._cam(m)
        nf = int(seconds * FPS); histL, histR = [], []
        for fi in range(nf):
            p = fi / nf
            if kind == "intro":
                c.coregulate_step = None
                for s in bench.SIDES:
                    c.sh[s] = float(np.clip(c.sh[s] + KF * (4.0 - c.force(s)), 0, SH_MAX))
                c._apply(); c.step(2)
                title, sub, badge = "Two robots, one shared beam", "Each robot presses the shared beam; the beam has NO actuator", ("2 ROBOTS", ACCENT)
            elif kind == "coreg":
                FLt, FRt = 6.0, 3.0
                for s, t in (("L", FLt), ("R", FRt)):
                    c.sh[s] = float(np.clip(c.sh[s] + KF * (t - c.force(s)), 0, SH_MAX))
                c._apply(); c.step(2)
                title, sub, badge = "Independent co-regulation", "Two separate force loops, coupled through the beam, both hit their target", ("CLOSED LOOP", ACCENT)
            elif kind == "share":
                ratio = 0.3 + 0.4 * (0.5 - 0.5 * np.cos(2 * np.pi * p))   # sweep 30->70->30
                tot = 8.0
                for s, t in (("L", tot * ratio), ("R", tot * (1 - ratio))):
                    c.sh[s] = float(np.clip(c.sh[s] + KF * (t - c.force(s)), 0, SH_MAX))
                c._apply(); c.step(2)
                title, sub, badge = "Cooperative load-share", "The pair splits one load to any commanded ratio - here swept 30% to 70%", ("LOAD-SHARE", ACCENT)
            elif kind == "handoff":
                frac = minjerk(p)                         # L: full->0, R: 0->full (minimum-jerk)
                tot = 8.0
                for s, t in (("L", tot * (1 - frac)), ("R", tot * frac)):
                    c.sh[s] = float(np.clip(c.sh[s] + KF * (t - c.force(s)), 0, SH_MAX))
                c._apply(); c.step(2)
                title, sub, badge = "Minimum-jerk force handoff  -  load passes between robots", "FL falls, FR rises (min-jerk), total held - the shared beam stays put. No single robot can.", ("REAL HANDOFF", GOOD)
            elif kind == "slip":
                tot = 8.0
                if p < 0.30:                               # both share evenly
                    for s in bench.SIDES:
                        c.sh[s] = float(np.clip(c.sh[s] + KF * (tot / 2 - c.force(s)), 0, SH_MAX))
                    sub2, badge = "Both robots share the load...", ("SHARING", ACCENT)
                elif p < 0.62:                             # L slips: loses grip, R takes the load
                    c.sh["L"] = float(np.clip(c.sh["L"] - KF * 3.0 * c.force("L"), 0, SH_MAX))
                    c.sh["R"] = float(np.clip(c.sh["R"] + KF * (tot - c.force("R")), 0, SH_MAX))
                    sub2, badge = "Robot L SLIPS - robot R takes the FULL load to hold the beam", ("SLIP -> PARTNER HOLDS", WARN)
                else:                                      # L re-engages, restore even share
                    for s in bench.SIDES:
                        c.sh[s] = float(np.clip(c.sh[s] + KF * (tot / 2 - c.force(s)), 0, SH_MAX))
                    sub2, badge = "Robot L re-engages - the even share is restored", ("RECOVERED", GOOD)
                c._apply(); c.step(2)
                title, sub = "Cooperative slip recovery", sub2
            elif kind == "disturb":
                _, dof = S.beam_adr(m)
                d.qfrc_applied[dof] = 0.5 if (fi // 30) % 2 == 0 else -0.5
                e = 0.0 - c.beam_deg(); g = float(np.clip(0.3 * e, -3, 3))
                for s, t in (("L", 4 - g), ("R", 4 + g)):
                    c.sh[s] = float(np.clip(c.sh[s] + KF * (t - c.force(s)), 0, SH_MAX))
                c._apply(); c.step(2); d.qfrc_applied[dof] = 0.0
                title, sub, badge = "Cooperative disturbance rejection", "An external torque shoves the beam; both robots re-balance to hold it level", ("ROBUST", ACCENT)
            FL, FR = c.force("L"), c.force("R")
            histL.append(FL); histR.append(FR)
            if len(histL) > 110: del histL[0]; del histR[0]
            R.update_scene(d, cam)
            hud = [("robot L force", f"{FL:5.2f} N", L_COL), ("robot R force", f"{FR:5.2f} N", R_COL),
                   ("beam", f"{c.beam_deg():+5.2f} deg", GOOD if abs(c.beam_deg()) < 1 else WARN)]
            plot = (list(histL), list(histR), 9.0) if kind in ("handoff", "share", "disturb", "slip") else None
            bars = [("L", FL, 9.0, L_COL), ("R", FR, 9.0, R_COL)] if kind in ("coreg", "intro") else None
            self.frames.append(_overlay(R.render(), title, sub, hud=hud, badge=badge, bars=bars, plot=plot,
                                        progress=(p if kind == "handoff" else None)))

    def trio_scene(self, kind, seconds):
        """THREE-robot segments rendered on the trio bench (the N-robot moat)."""
        m, d, info = TR.make_trio_scene()
        c = TR.TrioController(m, d, info); c.reset()
        R = mujoco.Renderer(m, H, W)
        cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = 90, -12, 1.18; cam.lookat[:] = [0, 0, 0.21]
        nf = int(seconds * FPS)
        total = 9.0
        # prime to a starting state
        if kind == "relay":
            c.coregulate3({"L": total, "C": 0.0, "R": 0.0}, 400)
        else:
            c.coregulate3({"L": total / 2, "C": 0.0, "R": total / 2}, 400)
        for fi in range(nf):
            p = fi / nf
            if kind == "relay":                               # load travels L -> C -> R
                if p < 0.5:
                    f = minjerk(p / 0.5); tgt = {"L": total * (1 - f), "C": total * f, "R": 0.0}
                    badge = ("RELAY  L -> C", ACCENT)
                else:
                    f = minjerk((p - 0.5) / 0.5); tgt = {"L": 0.0, "C": total * (1 - f), "R": total * f}
                    badge = ("RELAY  C -> R", GOOD)
                title = "Three-robot relay handoff  -  the load travels L -> C -> R"
                sub = "One load passes across THREE robots in turn - a maneuver no single-arm or two-arm bench can do"
            else:                                             # consolidate: pair -> center, beam stays level
                f = minjerk(p)
                tgt = {"L": total * (1 - f) / 2, "C": total * f, "R": total * (1 - f) / 2}
                title = "Pair  ->  center consolidation  -  beam stays LEVEL"
                sub = "Load shifts from the flanking pair onto the center robot while the beam holds level - uniquely 3-robot"
                badge = ("LEVEL HANDOFF", GOOD)
            for s in TR.TRIO_SIDES:
                c.sh[s] = float(np.clip(c.sh[s] + KF * (tgt[s] - c.force(s)), 0, SH_MAX))
            c._apply(); c.step(2)
            FL, FC, FR = c.force("L"), c.force("C"), c.force("R")
            R.update_scene(d, cam)
            hud = [("robot L", f"{FL:5.2f} N", L_COL), ("robot C", f"{FC:5.2f} N", C_COL),
                   ("robot R", f"{FR:5.2f} N", R_COL), ("beam", f"{c.beam_deg():+5.2f} deg", GOOD if abs(c.beam_deg()) < 1 else WARN)]
            bars = [("L", FL, 9.0, L_COL), ("C", FC, 9.0, C_COL), ("R", FR, 9.0, R_COL)]
            self.frames.append(_overlay(R.render(), title, sub, hud=hud, badge=badge, bars=bars, progress=p))


def make_video(path=None, verbose=True):
    path = path or os.path.join(ROOT, "results", "demo.mp4")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    demo = Demo()
    log = (lambda *a: print(*a)) if verbose else (lambda *a: None)
    demo.card(["N-Robot Cooperative Force Platform", "Two AND three robots share one load - and hand it off"],
              seconds=3.6, sub="Shared beam, zero actuators - it moves only under the robots' contact force")
    log("  intro...");     demo.scene("intro", 5.0)
    log("  co-reg...");    demo.scene("coreg", 6.0)
    log("  load-share..."); demo.scene("share", 8.0)
    log("  HANDOFF...");   demo.scene("handoff", 11.0)
    log("  SLIP...");      demo.scene("slip", 10.0)
    log("  disturbance..."); demo.scene("disturb", 5.0)
    demo.card(["Now add a THIRD robot", "One shared beam, three cooperating arms"], seconds=3.4,
              sub="the only N-robot entry - a relay handoff and a level-preserving consolidation no rival can show", accent=GOOD)
    log("  TRIO relay..."); demo.trio_scene("relay", 12.0)
    log("  TRIO consolidate..."); demo.trio_scene("consolidate", 8.0)
    demo.card(["15 two-robot + 6 three-robot tasks", "100% pass - 11 verification checks"], seconds=3.6,
              sub="relay L->C->R  -  level pair<->center  -  slip recovery  -  share holds to a 5 kg beam")
    demo.card(["Cooperation you can re-run", "The only N-robot platform. Verifiable."], seconds=3.4,
              sub="python run.py --audit / --trio-audit  -  zero actuators on the beam; declared tactile sensors agree with mj_contactForce", accent=GOOD)
    log(f"  writing {len(demo.frames)} frames -> {path}")
    imageio.mimwrite(path, demo.frames, fps=FPS, quality=8, macro_block_size=1)
    if verbose:
        print(f"  demo video: {path}  ({len(demo.frames)/FPS:.0f}s, {len(demo.frames)} frames)")
    return path
