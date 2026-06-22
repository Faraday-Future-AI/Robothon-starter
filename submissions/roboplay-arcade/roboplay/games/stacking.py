"""Game: Block Stacking.

Flat tiles scattered on the table; the arm picks each one and stacks it into a
tower. Score = how many tiles end up stacked (measured from final positions after
the tower is left to settle). Showcases pick-and-place, grasping and placement
precision under accumulating stability constraints.

Design notes (learned the hard way):
- Tiles are wide and flat: the wide footprint forgives the ~1 cm placement error,
  and the short tower stays inside the arm's reach (a tall cube tower climbs out
  of reach and the held block is dropped on the way up).
- The grasp sits a little off the gripper centreline, so before each placement we
  MEASURE the held tile's offset from the tool point and compensate the target.
- Each tile is released a couple of cm above the stack so the fingers retract
  without colliding with (and launching) the tile below.
- Closed loop: the next tile is aimed at where the current top tile ACTUALLY
  landed, so small errors do not compound.
"""
from __future__ import annotations
import numpy as np

from .. import scene
from ..robot import Robot
from .. import measure as M

TITLE = "Block Stacking"
MAX_POINTS = 100

HX, HZ = 0.036, 0.011                    # wide flat tile: 72 x 72 x 22 mm
N = 4                                    # tiles to stack
COLORS = [(0.86, 0.30, 0.28, 1), (0.30, 0.55, 0.85, 1), (0.95, 0.78, 0.25, 1),
          (0.40, 0.75, 0.45, 1), (0.70, 0.45, 0.80, 1), (0.90, 0.55, 0.25, 1)]
RELEASE_GAP = 0.020                      # drop the tile from this height onto the stack
DRIFT = (0.014, 0.0)                     # the tool tilts slightly, so a released tile drifts
                                         # ~14 mm in -x; aim this far the other way so it lands
                                         # straight above the tile below (a leaning tower topples)


def build(seed: int):
    rng = np.random.default_rng(seed)
    spec = scene.base_spec()
    xs = np.linspace(0.42, 0.54, N)
    spots = []
    for i in range(N):
        x = float(xs[i] + rng.uniform(-0.008, 0.008))
        y = float(rng.uniform(-0.15, -0.08) if i % 2 == 0 else rng.uniform(0.08, 0.15))
        spots.append((x, y))
    names = []
    for i, (x, y) in enumerate(spots):
        nm = f"blk{i}"
        scene.add_box_body(spec, nm, (x, y, scene.TABLE_H + HZ), (HX, HX, HZ),
                           rgba=COLORS[i % len(COLORS)], mass=0.015,
                           friction=(1.5, 0.05, 0.002))
        names.append(nm)
    base = (float(0.47 + rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.03, 0.03)))
    model = spec.compile()
    robot = Robot(model)
    robot.reset()
    M.settle(model, robot.d)
    ctx = {"names": names, "spots": spots, "base": base}
    return model, robot, ctx


def play(robot: Robot, ctx, open_loop=False) -> dict:
    m, d = robot.m, robot.d
    names = ctx["names"]
    cx, cy = ctx["base"]
    surface = scene.TABLE_H                       # top surface to stack onto
    placed = 0
    peak_grip = 0.0                               # tactile telemetry (mj_contactForce)
    touch_peak = 0.0
    for nm in names:
        p = M.body_pos(m, d, nm)
        robot.pick([float(p[0]), float(p[1]), scene.TABLE_H + HZ], approach=0.11, lift_h=0.13)
        peak_grip = max(peak_grip, M.grasp_force(m, d, nm))   # how hard the gripper holds the tile
        touch_peak = max(touch_peak, max(M.touch(m, d)))
        robot.move_to([cx, cy, surface + 0.14], settle=120)   # above the column, holding tile
        if (M.body_pos(m, d, nm) - robot.tcp_pos())[2] < -0.08:   # slipped out in transit
            robot.gripper(True)
            continue
        # Closed-loop: visual-servo the HELD tile to (column + drift compensation), nudging
        # the tool in xy until the tile sits there. Robust to any grasp offset; the drift
        # term lands the tile straight above the one below. (Open-loop ablation skips this:
        # the tile is dropped at the nominal column with no measured correction.)
        if not open_loop:
            aim = np.array([cx + DRIFT[0], cy + DRIFT[1]])
            for _ in range(4):
                tile = M.body_pos(m, d, nm)
                err = aim - tile[:2]
                if float(np.linalg.norm(err)) < 0.004:
                    break
                cur = robot.tcp_pos()
                robot.move_to([cur[0] + err[0], cur[1] + err[1], cur[2]], settle=45)
        if open_loop:
            # Blind placement: drop at the FIXED base column and a NOMINAL tier height,
            # with NO measured reads — so the ~2 cm grasp offset and drift compound and the
            # tower topples. This is the open-loop arm of the ablation.
            bx, by = ctx["base"]
            target_z = scene.TABLE_H + placed * 2 * HZ + HZ + RELEASE_GAP
            robot.move_to([bx, by, target_z + 0.06], settle=90, reach_tol=8e-3)
            robot.move_to([bx, by, target_z], settle=90, reach_tol=8e-3)
            robot.hold(35); robot.gripper(True); robot.hold(40)
            robot.move_to([bx, by, target_z + 0.16], settle=110); robot.hold(25)
            placed += 1
            continue
        # Closed-loop: descend so the tile lands RELEASE_GAP above the measured stack top,
        # settle to kill horizontal velocity, release straight down, then track the column.
        tile = M.body_pos(m, d, nm)
        cur = robot.tcp_pos()
        drop_to = cur[2] - (tile[2] - (surface + HZ + RELEASE_GAP))
        robot.move_to([cur[0], cur[1], drop_to], settle=100, reach_tol=5e-3)
        robot.hold(35)                            # let the arm/tile come to rest
        robot.gripper(True)
        robot.hold(40)                            # let the tile drop and settle on the stack
        robot.move_to([robot.tcp_pos()[0], robot.tcp_pos()[1], drop_to + 0.16], settle=120)
        robot.hold(25)                            # let it come fully to rest before measuring
        landed = M.body_pos(m, d, nm)
        cx, cy = float(landed[0]), float(landed[1])
        surface = float(landed[2] + HZ)
        placed += 1
    # Retract the arm AWAY from the tower (back over empty table) rather than hovering
    # straight up over it, so the final move can't clip the finished stack.
    robot.move_to([cx, cy, scene.TABLE_H + 0.30], settle=70)
    robot.move_to([0.30, 0.0, scene.TABLE_H + 0.32], settle=80)
    robot.hold(180)                              # let the tower settle / topple on its own

    # Count the contiguous tower from the table up.
    by_tier = {}
    for nm in names:
        pp = M.body_pos(m, d, nm)
        k = int(round((pp[2] - (scene.TABLE_H + HZ)) / (2 * HZ)))
        by_tier.setdefault(k, []).append(pp)
    tiers = 0
    prev = None
    tower_xy = []                                 # (x, y) of each tile actually in the tower
    for k in range(len(names)):
        if k not in by_tier:
            break
        pp = by_tier[k][0]
        if prev is not None and float(np.hypot(pp[0] - prev[0], pp[1] - prev[1])) > 0.045:
            break
        tiers += 1
        prev = pp
        tower_xy.append((float(pp[0]), float(pp[1])))
    # Continuous, MEASURED quality metrics that vary seed-to-seed (so the result is a live
    # read, not a replayed constant): the actual top-tile height, the horizontal scatter of
    # the stacked tiles about their column axis, and how far the tower leans off-plumb.
    top_z = max((M.body_pos(m, d, nm)[2] for nm in names), default=scene.TABLE_H)
    height_mm = round(float((top_z + HZ - scene.TABLE_H) * 1000), 1)
    if len(tower_xy) >= 2:
        ax = float(np.mean([p[0] for p in tower_xy]))
        ay = float(np.mean([p[1] for p in tower_xy]))
        placement_rmse_mm = round(float(np.sqrt(np.mean(
            [(p[0] - ax) ** 2 + (p[1] - ay) ** 2 for p in tower_xy]))) * 1000, 2)
        span = float(np.hypot(tower_xy[-1][0] - tower_xy[0][0], tower_xy[-1][1] - tower_xy[0][1]))
        lean_deg = round(float(np.degrees(np.arctan2(span, max(1e-6, (tiers - 1) * 2 * HZ)))), 2)
    else:
        placement_rmse_mm, lean_deg = 0.0, 0.0
    return {
        "n_blocks": len(names),
        "tower_tiers": int(tiers),
        "tower_height_mm": height_mm,
        "placement_rmse_mm": placement_rmse_mm,    # measured tile-to-axis scatter (varies)
        "tower_lean_deg": lean_deg,                # off-plumb tilt of the column (varies)
        "peak_grip_N": round(float(peak_grip), 2),
        "fingertip_touch_N": round(float(touch_peak), 2),
    }


def score(raw):
    n = raw["n_blocks"]
    tiers = min(raw["tower_tiers"], n)
    s = tiers / n
    success = tiers >= n - 1                       # a tower of >= n-1 tiles is a win
    detail = (f"tower {tiers}/{n} tiles high ({raw['tower_height_mm']:.0f} mm, "
              f"placement RMSE {raw['placement_rmse_mm']:.1f} mm)")
    return s, success, detail


def live(model, data, ctx):
    names = ctx["names"]
    top = max((M.body_pos(model, data, nm)[2] - scene.TABLE_H for nm in names), default=0.0)
    tiers = int(round(top / (2 * HZ))) if top > 0 else 0
    grip = max((M.grasp_force(model, data, nm) for nm in names), default=0.0)
    cap = f"{tiers}/{N} tiles  ·  grip {grip:.1f} N" if grip > 0.1 else f"{tiers} / {N} tiles stacked"
    return cap, min(tiers, N) / N
