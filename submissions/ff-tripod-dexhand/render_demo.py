#!/usr/bin/env python3
"""
Render the Robothon demo video for the FF Tripod Dexterous Hand.

The video is produced by *running the submitted code*: it plays the nominal
deterministic task, then several randomized-start takes to show grasp robustness,
with phase captions and live telemetry burned onto each frame.

    python render_demo.py                 # -> demo.mp4 (~70 s, 1280x720)
    python render_demo.py --seeds 3 7 9   # choose the randomized takes
    python render_demo.py --quick         # 1 take, smaller, for a fast check
"""
from __future__ import annotations
import argparse
import numpy as np
import mujoco
import imageio

from sim import run_episode, randomize_object, PHASE_CAPTION

W, H, FPS = 1280, 720, 30


def font(size):
    from PIL import ImageFont
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def caption(frame, title, sub):
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame)
    dr = ImageDraw.Draw(img, "RGBA")
    dr.rectangle([0, 0, img.width, 78], fill=(8, 10, 16, 190))
    dr.text((20, 12), title, fill=(255, 255, 255, 255), font=font(26))
    dr.text((20, 48), sub, fill=(150, 220, 255, 255), font=font(18))
    dr.rectangle([0, img.height - 30, img.width, img.height], fill=(8, 10, 16, 160))
    dr.text((20, img.height - 26),
            "FF Tripod Dexterous Hand  -  MuJoCo  -  Robothon 2026",
            fill=(180, 180, 190, 255), font=font(15))
    return np.asarray(img)


def title_card(lines, seconds=2.0):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (W, H), (8, 10, 16))
    dr = ImageDraw.Draw(img)
    y = H // 2 - 30 * len(lines)
    sizes = [44, 24, 20, 20]
    cols = [(255, 255, 255), (150, 220, 255), (180, 180, 190), (180, 180, 190)]
    for i, ln in enumerate(lines):
        f = font(sizes[min(i, len(sizes) - 1)])
        w = dr.textlength(ln, font=f)
        dr.text(((W - w) / 2, y), ln, fill=cols[min(i, len(cols) - 1)], font=f)
        y += sizes[min(i, len(sizes) - 1)] + 18
    arr = np.asarray(img)
    return [arr] * int(seconds * FPS)


def make_camera():
    """Free camera framing the whole task column (table up to the lifted hand)."""
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.15]
    cam.distance = 0.72
    cam.azimuth = 135.0
    cam.elevation = -18.0
    return cam


def render_take(writer, renderer, take_title, seed=None, reorient=2.6, duration=9.5):
    m = mujoco.MjModel.from_xml_path("hand.xml")
    d = mujoco.MjData(m)
    if seed is not None:
        randomize_object(m, d, seed)
    mujoco.mj_forward(m, d)

    cam = make_camera()
    frame_stride = max(1, int(round(1.0 / FPS / m.opt.timestep)))

    def on_frame(phase, info):
        renderer.update_scene(d, camera=cam)
        frame = renderer.render()
        sub = "obj z=%.3f m   reorient=%+.0f deg   contacts=%d/3   touch=[%s] N" % (
            info["obj_z"], info["yaw"], info["n_contact"],
            " ".join("%.0f" % v for v in info["touch"]))
        writer.append_data(caption(frame, "%s  -  %s" % (take_title, PHASE_CAPTION.get(phase, phase)), sub))

    metrics, _ = run_episode(m, d, duration=duration, reorient=reorient, on_frame=on_frame,
                             frame_stride=frame_stride, collect_trace=False)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--seeds", type=int, nargs="*", default=[3, 9, 6, 1])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    seeds = [] if args.quick else args.seeds
    renderer = mujoco.Renderer(mujoco.MjModel.from_xml_path("hand.xml"), H, W)
    writer = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8,
                                macro_block_size=None)

    # intro
    for f in title_card([
        "FF Tripod Dexterous Hand",
        "Grasp - Lift - In-Hand Reorientation in MuJoCo",
        "Self-contained MJCF  -  touch-feedback force closure",
        "Robothon 2026", ], seconds=2.5):
        writer.append_data(f)

    results = []
    print("rendering nominal take...")
    results.append(("Nominal", render_take(writer, renderer, "Nominal run")))

    for s in seeds:
        print("rendering randomized take seed=%d ..." % s)
        for f in title_card(["Randomized start", "seed = %d" % s], seconds=1.2):
            writer.append_data(f)
        results.append(("seed %d" % s, render_take(writer, renderer, "Randomized (seed %d)" % s, seed=s)))

    # outro summary
    wins = sum(r["success"] for _, r in results)
    lines = ["Results", "%d / %d takes succeeded" % (wins, len(results))]
    for name, r in results:
        lines.append("%-12s lift %3.0f mm   reorient %4.0f deg   %s"
                     % (name, r["max_lift_height_m"] * 1000, r["reorient_in_hand_deg"],
                        "OK" if r["success"] else "x"))
    for f in title_card(lines, seconds=4.0):
        writer.append_data(f)

    writer.close()
    print("\nwrote", args.out, "  takes:", len(results), " success:", wins, "/", len(results))


if __name__ == "__main__":
    main()
