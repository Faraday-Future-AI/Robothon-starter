"""Dev harness: run one game, print the measured result, save a quick clip + last frame.
Usage: python scripts/try_game.py <game> [seed]
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco
import imageio.v2 as imageio

from roboplay import scene, engine

game = sys.argv[1] if len(sys.argv) > 1 else "dominoes"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

frames = []
ren = {"r": None}
cam = scene.arcade_camera()


def on_step(robot):
    if ren["r"] is None:
        ren["r"] = mujoco.Renderer(robot.m, 540, 960)
    if int(robot.t / (robot.substeps * robot.m.opt.timestep)) % 3 == 0:
        ren["r"].update_scene(robot.d, cam)
        frames.append(ren["r"].render())


res = engine.run_game(game, seed, on_step=on_step)
print("RESULT:", res.title, "| seed", seed)
print("  score01 =", res.score01, " points =", res.points, " success =", res.success)
print("  detail  =", res.detail)
for k, v in res.raw.items():
    print(f"    {k}: {v}")

out = os.path.join(os.path.dirname(__file__), f"_try_{game}.mp4")
if frames:
    imageio.mimwrite(out, frames, fps=30, quality=7, macro_block_size=1)
    imageio.imwrite(out.replace(".mp4", ".png"), frames[-1])
    print("clip ->", out, f"({len(frames)} frames)")
