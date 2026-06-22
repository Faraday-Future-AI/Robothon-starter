"""WRITE phase: the probe carries pegs to form the reply Braille cell.

For each raised dot of the reply, the probe:
  1. moves above the staged peg,
  2. descends and grasps it (kinematic attach — the peg tracks the probe),
  3. lifts and translates to the target dot position on the write tile,
  4. lowers and releases; physics settles the peg as a raised Braille dot.

Deterministic: fixed waypoints + scripted grasp, no weld snap or random settle.
Returns placement metrics (per-dot xy error vs target).
"""

from __future__ import annotations

import numpy as np
import mujoco

from braille_encoder import dot_offset
from scene_builder import SceneInfo
from scan_controller import ProbeRig

CARRY_Z = None          # computed from scene
GRASP_SETTLE = 60
PLACE_TOL = 0.004       # m; xy error under this = success


def write_reply(model, data, info: SceneInfo, recorder=None,
                log: list | None = None):
    """Place pegs to form info.reply; return (placements, summary)."""
    if not info.reply:
        return [], {"reply": "", "placed": 0, "success": 0, "success_rate": 1.0}

    rig = ProbeRig(model, data, info)
    hud = getattr(recorder, "hud", None)
    if hud is not None:
        hud["phase"] = "WRITE"

    tile_top = info.tile_top_z
    half_h = info.dot_height / 2.0           # peg half-height
    grasp_off = info.probe_radius + half_h   # probe-centre to peg-centre when held
    z_up = tile_top + 0.06
    z_grasp = tile_top + 2 * half_h + info.probe_radius   # touch peg top at staging
    z_place = tile_top + half_h + info.probe_radius       # peg seated on tile

    placements = []
    n_success = 0
    for k, dot in enumerate(info.reply_dots):
        peg = info.peg_names[k]
        jid = model.joint(f"{peg}_j").id
        qadr = int(model.jnt_qposadr[jid])
        dadr = int(model.jnt_dofadr[jid])
        sx, sy, _ = info.peg_init[k]
        dx, dy = dot_offset(dot, info.dot_pitch)
        tx, ty = info.write_tile_x + dx, dy

        # 1. above peg
        rig.goto(sx, sy, z_up, steps=50, recorder=recorder)
        # 2. descend + grasp
        rig.goto(sx, sy, z_grasp, steps=GRASP_SETTLE, recorder=recorder)
        rig.held = (qadr, dadr, grasp_off)
        # 3. lift + carry to target
        rig.goto(sx, sy, z_up, steps=60, recorder=recorder)
        rig.goto(tx, ty, z_up, steps=90, recorder=recorder)
        # 4. lower + release
        rig.goto(tx, ty, z_place, steps=80, recorder=recorder)
        rig.held = None
        rig.goto(tx, ty, z_up, steps=80, recorder=recorder)  # retreat, let settle

        pos = data.xpos[model.body(peg).id]
        err = float(np.hypot(pos[0] - tx, pos[1] - ty))
        ok = err < PLACE_TOL
        n_success += int(ok)
        placements.append({"dot": dot, "target": [tx, ty],
                           "final": [float(pos[0]), float(pos[1])],
                           "xy_err_mm": round(err * 1000, 2), "ok": ok})
        if log is not None:
            log.append(placements[-1])

    summary = {
        "reply": info.reply,
        "placed": len(placements),
        "success": n_success,
        "success_rate": round(n_success / len(placements), 4),
        "max_xy_err_mm": round(max(p["xy_err_mm"] for p in placements), 2),
    }
    return placements, summary
