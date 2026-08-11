#!/usr/bin/env python3
"""Render the demo video.

    python scripts/make_demo.py --out out/weft_demo.mp4

The video is produced by running the same task code that `run_task.py` runs —
there is no separate scripted animation — and the numbers burned into the
closing card are the numbers those episodes measured.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
mujoco.mj_loadAllPluginLibraries(
    os.path.join(os.path.dirname(mujoco.__file__), "plugin")
)

from weft.cell import Cell  # noqa: E402
from weft.record import Recorder  # noqa: E402
from weft.tasks import TASKS  # noqa: E402

BG = (14, 16, 22)
FG = (232, 234, 240)
DIM = (150, 156, 170)
OK = (108, 208, 148)

# Cycled per episode so the same fold is seen from three angles across the run.
CAMERAS = ("demo", "front", "top")


def _font(size: int):
    from PIL import ImageFont

    for path in (
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def card(width: int, height: int, lines: list[tuple[str, int, tuple]],
         seconds: float, fps: int) -> list[np.ndarray]:
    """A full-frame text card, repeated for `seconds`."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    total = sum(size + 14 for _, size, _ in lines)
    y = (height - total) // 2
    for text, size, colour in lines:
        f = _font(size)
        w = draw.textbbox((0, 0), text, font=f)[2]
        draw.text(((width - w) // 2, y), text, font=f, fill=colour)
        y += size + 14
    frame = np.asarray(img)
    return [frame] * int(seconds * fps)


def annotate(frames: list[np.ndarray], label: str) -> list[np.ndarray]:
    """Burn a caption into the corner of every frame."""
    from PIL import Image, ImageDraw

    out = []
    f = _font(22)
    for fr in frames:
        img = Image.fromarray(fr)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, img.width, 46], fill=BG)
        d.text((22, 12), label, font=f, fill=FG)
        out.append(np.asarray(img))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="fold", choices=sorted(TASKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="out/weft_demo.mp4")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    cls = TASKS[args.task]
    frames: list[np.ndarray] = []
    results = []

    frames += card(
        args.width, args.height,
        [
            ("Weft", 76, FG),
            ("bimanual deformable manipulation in MuJoCo", 30, DIM),
            ("", 10, DIM),
            ("flex cloth  .  native 2D elasticity  .  no external assets", 22, DIM),
        ],
        2.6, args.fps,
    )

    for i, seed in enumerate(args.seeds):
        task = cls()
        cell = Cell.from_scene(task.build(seed))
        rec = Recorder(cell, width=args.width, height=args.height,
                       fps=args.fps, camera=CAMERAS[i % len(CAMERAS)])
        cell.on_step.append(rec)
        t0 = time.perf_counter()
        result = task.run(cell)
        wall = time.perf_counter() - t0
        results.append(result)
        rec.hold(1.4)
        frames += annotate(
            rec.frames,
            f"{cls.name}  episode seed={seed}   "
            f"{result.sim_seconds:.0f}s sim in {wall:.0f}s wall",
        )
        rec.close()
        print(f"seed {seed}: {'PASS' if result.success else 'FAIL'} "
              f"({len(rec.frames)} frames)")

    lines = [("measured, not asserted", 40, FG), ("", 8, DIM)]
    for r, seed in zip(results, args.seeds):
        lines.append((f"seed {seed}   " + "   ".join(
            f"{k}={v:.4f}" for k, v in r.metrics.items()),
            24, OK if r.success else FG))
    lines.append(("", 8, DIM))
    for k, v in cls.criteria.items():
        lines.append((f"pass if  {k} {v}", 20, DIM))
    frames += card(args.width, args.height, lines, 4.0, args.fps)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    imageio.mimwrite(out, frames, fps=args.fps, quality=8, macro_block_size=1)
    print(f"\nwrote {out}  ({len(frames)} frames, "
          f"{len(frames) / args.fps:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
