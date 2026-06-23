"""Game: Ten-Pin Bowling.

A ball near the robot, ten pins in a triangle at the far end. The arm rolls the
ball down the lane and the ball + pin-to-pin collisions knock pins over. Score =
pins downed (measured from each pin's tilt / displacement). Showcases momentum
transfer and multi-body collision.
"""
from __future__ import annotations
import numpy as np

from .. import scene
from ..robot import Robot
from .. import measure as M

TITLE = "Ten-Pin Bowling"
MAX_POINTS = 100

BALL_R = 0.028
PIN_HX, PIN_HZ = 0.011, 0.032            # slim pin (thin box), topples easily
APEX_X = 0.52                            # front pin x (nearest the robot)
ROW_DX = 0.040                           # row spacing down the lane
PIN_DY = 0.040                           # lateral pin spacing
DOWN_TILT = 40.0                         # tilt >= this OR knocked off-spot counts as down


def build(seed: int):
    rng = np.random.default_rng(seed)
    spec = scene.base_spec()
    lane_y = float(rng.uniform(-0.04, 0.04))     # whole setup shifts a little across the table
    aim = float(rng.uniform(-0.045, 0.045))      # ball is offset from the pin centre -> entry
    pin_cy = lane_y + aim                         # angle varies per roll (a spare vs a strike)
    # 10 pins in a 1-2-3-4 triangle, apex toward the robot.
    pins = []
    k = 0
    for row in range(4):
        x = APEX_X + row * ROW_DX
        for j in range(row + 1):
            y = pin_cy + (j - row / 2.0) * PIN_DY
            nm = f"pin{k}"
            scene.add_box_body(spec, nm, (x, y, scene.TABLE_H + PIN_HZ),
                               (PIN_HX, PIN_HX, PIN_HZ), rgba=(0.96, 0.96, 0.98, 1.0),
                               mass=0.008, friction=(0.35, 0.01, 0.001))
            pins.append((nm, np.array([x, y])))
            k += 1
    ball_x = 0.43
    scene.add_sphere_body(spec, "ball", (ball_x, lane_y, scene.TABLE_H + BALL_R), BALL_R,
                          rgba=(0.20, 0.30, 0.85, 1.0), mass=0.11, friction=(0.06, 0.004, 0.0001))
    model = spec.compile()
    robot = Robot(model)
    robot.reset()
    M.settle(model, robot.d)
    ctx = {"pins": pins, "lane_y": lane_y, "ball_x": ball_x}
    return model, robot, ctx


def play(robot: Robot, ctx, open_loop=False) -> dict:
    m, d = robot.m, robot.d
    pins = ctx["pins"]
    ball0 = M.body_pos(m, d, "ball")
    cz = scene.TABLE_H + BALL_R                   # strike the ball at its centre height

    # Closed loop: AIM the roll into the pack, at the midpoint between the MEASURED head pin and
    # the pin centroid (the triangle is offset from the ball's lane by a per-seed entry angle, so
    # this enters the pocket head-on and scatters the most pins). Open-loop ablation: roll blindly
    # straight down the lane (+x), ignoring where the pins sit — a plausible naive bowler.
    pin_xy = np.mean([M.body_pos(m, d, nm)[:2] for nm, _home in pins], axis=0)
    head_xy = M.body_pos(m, d, pins[0][0])[:2]
    if open_loop:
        direction = np.array([1.0, 0.0])
    else:
        v = 0.5 * (pin_xy + head_xy) - ball0[:2]
        direction = v / max(1e-6, float(np.linalg.norm(v)))
    behind = np.array([ball0[0] - 0.10 * direction[0], ball0[1] - 0.10 * direction[1], cz])
    follow = np.array([ball0[0] + 0.13 * direction[0], ball0[1] + 0.13 * direction[1], cz])

    robot.gripper(False)                          # closed fist rolls the ball
    robot.move_to(behind + [0, 0, 0.12], settle=130)
    robot.move_to(behind, settle=120)
    robot.swipe(follow, ticks=22)                 # roll! (no lift: the ball rolls clear on its own)
    robot.hold(420)                               # let the ball travel, strike and pins settle

    down = []
    for nm, home in pins:
        p = M.body_pos(m, d, nm)
        tilt = M.tilt_deg(m, d, nm)
        moved = float(np.hypot(p[0] - home[0], p[1] - home[1]))
        down.append(tilt >= DOWN_TILT or moved > 0.05)
    n_down = int(sum(down))
    ball = M.body_pos(m, d, "ball")
    # Honest telemetry: forward travel down the lane (+x) only, and only while the ball is
    # still on the table. A ball knocked backward or off the end would otherwise log a
    # nonsensical large negative distance next to a high pin count.
    on_lane = bool(ball[2] > scene.TABLE_H - 0.04)
    fwd_mm = (ball[0] - ball0[0]) * 1000.0
    return {
        "n_pins": len(pins),
        "pins_down": n_down,
        "strike": n_down == len(pins),
        "ball_travel_mm": round(max(0.0, fwd_mm), 1) if on_lane else 0.0,
        "ball_on_lane": on_lane,
    }


def score(raw):
    frac = raw["pins_down"] / raw["n_pins"]
    success = raw["pins_down"] >= 7              # a strong roll
    tag = "STRIKE!" if raw["strike"] else f"{raw['pins_down']}/{raw['n_pins']} pins"
    return frac, success, f"{tag} down"


def live(model, data, ctx):
    pins = ctx["pins"]
    down = 0
    for nm, home in pins:
        p = M.body_pos(model, data, nm)
        if M.tilt_deg(model, data, nm) >= DOWN_TILT or float(np.hypot(p[0] - home[0], p[1] - home[1])) > 0.05:
            down += 1
    return f"{down} / {len(pins)} pins down", down / len(pins)
