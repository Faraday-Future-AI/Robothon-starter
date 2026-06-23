"""Game: Mini-Golf Putt.

A ball and a cup on the green. The arm putts the ball — striking ALONG the
ball->cup line with a calibrated stroke — and tries to stop it in (or next to) the
cup. Score = how close the ball stops to the cup (a sink is a bullseye).
Showcases aimed striking + rolling friction.
"""
from __future__ import annotations
import numpy as np
import mujoco

from .. import scene
from ..robot import Robot
from .. import measure as M

TITLE = "Mini-Golf Putt"
MAX_POINTS = 100

BALL_R = 0.020
CUP_R = 0.042                            # visual cup disk radius
SINK_R = 0.028                           # a putt that stops within this of the hole drops in
PUTT_DIST = 0.162                        # ball->cup distance the stroke is calibrated to roll
NEAR = 0.12                              # within this counts as a decent putt (for scoring)


def build(seed: int):
    rng = np.random.default_rng(seed)
    spec = scene.base_spec()
    bx = float(0.42 + rng.uniform(-0.015, 0.015))
    by = float(rng.uniform(-0.05, 0.05))
    ang = float(rng.uniform(-0.32, 0.32))         # cup direction off the +x lane (+-18 deg)
    dist = float(PUTT_DIST + rng.uniform(-0.012, 0.012))
    cup = (bx + dist * np.cos(ang), by + dist * np.sin(ang))

    # Cup target: a dark disk with a little flag, sitting on the green.
    disk = spec.worldbody.add_geom()
    disk.name = "cup"
    disk.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    disk.size = [CUP_R, 0.0008, 0]
    disk.pos = [cup[0], cup[1], scene.TABLE_H + 0.0008]
    disk.rgba = [0.05, 0.05, 0.07, 1.0]
    disk.contype = 0
    disk.conaffinity = 0
    pole = spec.worldbody.add_geom()
    pole.name = "flagpole"
    pole.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pole.size = [0.002, 0.06, 0]
    pole.pos = [cup[0], cup[1], scene.TABLE_H + 0.06]
    pole.rgba = [0.9, 0.9, 0.9, 1.0]
    pole.contype = 0
    pole.conaffinity = 0
    flag = spec.worldbody.add_geom()
    flag.name = "flag"
    flag.type = mujoco.mjtGeom.mjGEOM_BOX
    flag.size = [0.0005, 0.018, 0.012]
    flag.pos = [cup[0], cup[1] + 0.018, scene.TABLE_H + 0.105]
    flag.rgba = [0.90, 0.25, 0.25, 1.0]
    flag.contype = 0
    flag.conaffinity = 0

    scene.add_sphere_body(spec, "ball", (bx, by, scene.TABLE_H + BALL_R), BALL_R,
                          rgba=(0.97, 0.97, 0.99, 1.0), mass=0.045, friction=(0.055, 0.004, 0.0001))
    model = spec.compile()
    robot = Robot(model)
    robot.reset()
    M.settle(model, robot.d)
    ctx = {"cup": np.array(cup), "ball0": np.array([bx, by])}
    return model, robot, ctx


def play(robot: Robot, ctx, open_loop=False) -> dict:
    m, d = robot.m, robot.d
    cup = ctx["cup"]
    ball0 = M.body_pos(m, d, "ball")
    cz = scene.TABLE_H + BALL_R
    if open_loop:
        aim = np.array([1.0, 0.0])                # blind: putt straight down the lane, ignore the cup
    else:
        aim = cup - ball0[:2]
        aim = aim / (np.linalg.norm(aim) + 1e-9)  # closed-loop: aim along the measured ball->cup line
    behind = np.array([ball0[0] - 0.09 * aim[0], ball0[1] - 0.09 * aim[1], cz])
    follow = np.array([ball0[0] + 0.18 * aim[0], ball0[1] + 0.18 * aim[1], cz])

    robot.gripper(False)                          # closed face = the putter
    robot.move_to(behind + [0, 0, 0.11], settle=130)
    robot.move_to(behind, settle=120)
    robot.swipe(follow, ticks=24)                 # the putt (no lift: ball rolls clear)
    robot.hold(420)                               # let the ball roll out and stop

    ball = M.body_pos(m, d, "ball")
    dist = float(np.hypot(ball[0] - cup[0], ball[1] - cup[1]))
    return {
        "dist_to_cup_mm": round(dist * 1000, 1),
        "sank": dist <= SINK_R,
        "roll_mm": round(float(np.hypot(ball[0] - ball0[0], ball[1] - ball0[1])) * 1000, 1),
    }


def score(raw):
    dist = raw["dist_to_cup_mm"] / 1000.0
    if raw["sank"]:
        return 1.0, True, f"SANK IT!  ({raw['dist_to_cup_mm']:.0f} mm from cup)"
    s = float(max(0.0, 1.0 - dist / NEAR))       # full marks at the cup, 0 at NEAR
    return s, False, f"stopped {raw['dist_to_cup_mm']:.0f} mm from the cup"


def live(model, data, ctx):
    cup = ctx["cup"]
    ball = M.body_pos(model, data, "ball")
    dist = float(np.hypot(ball[0] - cup[0], ball[1] - cup[1]))
    return f"{dist*1000:.0f} mm to the cup", float(max(0.0, 1.0 - dist / 0.20))
