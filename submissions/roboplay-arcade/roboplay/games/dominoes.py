"""Game: Domino Topple.

A straight row of standing dominoes; the arm tips the first one past its balance
point and the chain reaction does the rest. Score = fraction of the row that
toppled (measured from each domino's tilt angle). Showcases multi-body
contact-chain propagation.

Design notes (learned the hard way):
- The row is straight and axis-aligned so dominoes meet flat face-to-face and
  momentum transfers cleanly (a curved row bleeds energy at each off-centre hit).
- The row starts well clear of the base so the arm can reach BEHIND the first
  domino to push it (too close and the pre-push pose is unreachable).
- The tip is closed-loop: we push the first domino only until its measured tilt
  passes the balance point, then retract — consistent energy, never bulldozing.
"""
from __future__ import annotations
import numpy as np

from .. import scene
from ..robot import Robot
from .. import measure as M

TITLE = "Domino Topple"
MAX_POINTS = 100

HX, HY, HZ = 0.004, 0.016, 0.045        # tall & thin (real domino proportions), topple along +x
X0 = 0.385                              # first domino — far enough that the arm can get behind it
FALL_TILT = 45.0                        # tilt >= 45 deg counts as fallen
TIP_TILT = 22.0                         # closed-loop: tip the first domino to here, then let go


def build(seed: int):
    rng = np.random.default_rng(seed)
    spec = scene.base_spec()
    n = int(rng.integers(7, 10))                # 7..9 dominoes
    spacing = float(rng.uniform(0.034, 0.040))  # ~0.38..0.44 x height
    y0 = float(rng.uniform(-0.05, 0.05))
    names = []
    for i in range(n):
        x = X0 + i * spacing
        y = y0 + float(rng.uniform(-0.0004, 0.0004))
        nm = f"dom{i}"
        scene.add_box_body(
            spec, nm, (x, y, scene.TABLE_H + HZ), (HX, HY, HZ),
            rgba=(0.93, 0.93, 0.95, 1.0), mass=0.02, friction=(0.3, 0.01, 0.001))
        names.append(nm)
    model = spec.compile()
    robot = Robot(model)
    robot.reset()
    M.settle(model, robot.d)                    # let the dominoes settle upright
    ctx = {"names": names, "spacing": spacing, "y0": y0}
    return model, robot, ctx


def play(robot: Robot, ctx) -> dict:
    m, d = robot.m, robot.d
    names = ctx["names"]
    first = M.body_pos(m, d, names[0])
    fy = float(first[1])
    push_z = scene.TABLE_H + 1.55 * HZ           # contact a little above the COM

    robot.gripper(False)                         # closed fist = a clean pusher
    robot.move_to([first[0] - 0.05, fy, push_z + 0.12], settle=140)   # approach from above
    robot.move_to([first[0] - 0.05, fy, push_z], settle=110)          # behind the first domino

    # Closed-loop tip: creep forward until the FIRST domino's measured tilt passes the
    # balance point, then stop. Same delivered energy regardless of arm pose.
    tx = robot.tcp_pos()[0]
    for _ in range(70):
        if M.tilt_deg(m, d, names[0]) > TIP_TILT:
            break
        tx += 0.0015
        robot.move_to([tx, fy, push_z], settle=5)
    robot.move_to([robot.tcp_pos()[0], fy, push_z + 0.24], settle=90)  # lift clear
    robot.hold(340)                              # let the cascade propagate and settle

    tilts = [M.tilt_deg(m, d, nm) for nm in names]
    fell = [t >= FALL_TILT for t in tilts]
    return {
        "n": len(names),
        "n_fell": int(sum(fell)),
        "fraction": round(sum(fell) / len(names), 3),
        "tilts_deg": [round(t, 1) for t in tilts],
    }


def score(raw):
    frac = raw["fraction"]
    success = frac >= 0.8
    detail = f"{raw['n_fell']}/{raw['n']} dominoes toppled ({frac*100:.0f}%)"
    return frac, success, detail


def live(model, data, ctx):
    names = ctx["names"]
    fell = sum(M.tilt_deg(model, data, nm) >= FALL_TILT for nm in names)
    return f"{fell} / {len(names)} toppled", fell / len(names)
