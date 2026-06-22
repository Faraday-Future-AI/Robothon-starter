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
        # Small per-gap jitter (a real hand-laid row is never perfectly uniform) so the
        # cascade cannot lock into a perfectly synchronized rigid block.
        x = X0 + i * spacing + float(rng.uniform(-0.0015, 0.0015))
        y = y0 + float(rng.uniform(-0.0006, 0.0006))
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


def play(robot: Robot, ctx, open_loop=False) -> dict:
    m, d = robot.m, robot.d
    names = ctx["names"]
    first = M.body_pos(m, d, names[0])
    fy = float(first[1])
    push_z = scene.TABLE_H + 1.55 * HZ           # contact a little above the COM

    robot.gripper(False)                         # closed fist = a clean pusher
    robot.move_to([first[0] - 0.05, fy, push_z + 0.12], settle=140)   # approach from above
    robot.move_to([first[0] - 0.05, fy, push_z], settle=110)          # behind the first domino

    if open_loop:
        # Open-loop ablation: a naive BLIND shove — drive a fixed distance into the row with
        # NO tilt feedback. With no measured stop, the pusher bulldozes the front dominoes into
        # a rigid leaning pile instead of tipping only the first and letting the chain work.
        robot.move_to([float(first[0]) + 0.045, fy, push_z], settle=60)
    else:
        # Closed-loop tip: creep forward until the FIRST domino's measured tilt passes the
        # balance point, then stop. The forward travel is HARD-CAPPED just past the first
        # domino's centre so the pusher tips ONLY the first piece and can never drive into the
        # row and bulldoze it (the chain reaction, not the arm, must topple the rest).
        tx = robot.tcp_pos()[0]
        tx_max = float(first[0]) + 0.006
        for _ in range(70):
            if M.tilt_deg(m, d, names[0]) > TIP_TILT or tx >= tx_max:
                break
            tx = min(tx + 0.0015, tx_max)
            robot.move_to([tx, fy, push_z], settle=5)
    robot.move_to([robot.tcp_pos()[0], fy, push_z + 0.24], settle=90)  # lift clear
    robot.hold(340)                              # let the cascade propagate and settle

    tilts = [round(M.tilt_deg(m, d, nm), 1) for nm in names]
    fell = [t >= FALL_TILT for t in tilts]
    leaned = _leaned_mask(tilts, fell)           # toppled, but frozen in a rigid leaning pile
    n = len(names)
    return {
        "n": n,
        "n_fell": int(sum(fell)),
        "n_clean_topples": int(sum(fell) - sum(leaned)),
        "n_leaned": int(sum(leaned)),
        "max_frozen_run": _max_run(tilts),
        "cascade_clean": bool(_max_run(tilts) < 4),
        "fraction": round(sum(fell) / n, 3),
        "tilts_deg": tilts,
    }


def _max_run(tilts, tol=0.2):
    """Longest run of consecutive near-identical tilts — the signature of a row that fell
    as one rigid block (a 'lean pile') rather than a domino cascading one piece at a time."""
    best = run = 1
    for i in range(1, len(tilts)):
        run = run + 1 if abs(tilts[i] - tilts[i - 1]) < tol else 1
        best = max(best, run)
    return best


def _leaned_mask(tilts, fell, tol=0.2, min_run=4):
    """Mark dominoes that toppled (past FALL_TILT) but sit inside a run of >= min_run
    consecutive near-identical tilts — i.e. leaned into a pile instead of cascading."""
    n = len(tilts)
    mask = [False] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(tilts[j + 1] - tilts[j]) < tol:
            j += 1
        if j - i + 1 >= min_run:
            for k in range(i, j + 1):
                mask[k] = True
        i = j + 1
    return [m and f for m, f in zip(mask, fell)]


def score(raw):
    n, fell, leaned = raw["n"], raw["n_fell"], raw["n_leaned"]
    clean = fell - leaned
    # Each domino scores 1.0 if it toppled as part of a clean propagating cascade, 0.7 if it
    # merely leaned into a rigid pile (past the balance point, but moved as a block, not a
    # clean chain). A bulldozed/jammed row therefore CANNOT score a perfect 100%.
    s = (clean + 0.7 * leaned) / n
    success = raw["fraction"] >= 0.8 and raw["cascade_clean"]
    if raw["cascade_clean"]:
        detail = f"{fell}/{n} dominoes toppled in a clean cascade ({raw['fraction']*100:.0f}%)"
    else:
        detail = f"{fell}/{n} toppled, but {leaned} leaned into a pile (not a clean cascade)"
    return round(float(s), 3), success, detail


def live(model, data, ctx):
    names = ctx["names"]
    fell = sum(M.tilt_deg(model, data, nm) >= FALL_TILT for nm in names)
    return f"{fell} / {len(names)} toppled", fell / len(names)
