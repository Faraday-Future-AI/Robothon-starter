"""Tactile raster scan + decode.

The probe visits all six dot slots of every cell. At each slot it descends to a
target height that lies *between* the tile-base contact height and the raised-dot
contact height, so the `touch` sensor reads non-zero force only when a dot is
present. Thresholding the force stream recovers the dot set -> character.

Deterministic: fixed waypoints, fixed settle counts, no randomness.
"""

from __future__ import annotations

import numpy as np
import mujoco

from braille_encoder import dot_offset, dots_to_char
from scene_builder import SceneInfo

ALL_DOTS = (1, 2, 3, 4, 5, 6)
SETTLE_STEPS = 220          # sim steps to settle at each waypoint
TOUCH_THRESHOLD = 0.02      # N; force above this => dot present


def _press_center_z(info: SceneInfo) -> float:
    """Target probe-centre z: midway between base-contact and dot-contact."""
    base_contact = info.tile_top_z + info.probe_radius
    dot_contact = info.tile_top_z + info.dot_height + info.probe_radius
    return 0.5 * (base_contact + dot_contact)


class ProbeRig:
    """Thin wrapper exposing actuator/sensor indices for the probe."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 info: SceneInfo):
        self.model = model
        self.data = data
        self.info = info
        self.ax = model.actuator("ax").id
        self.ay = model.actuator("ay").id
        self.az = model.actuator("az").id
        self.touch = model.sensor("tip_touch").id
        self._touch_adr = model.sensor_adr[self.touch]
        self.probe_id = model.body("probe").id
        # currently grasped peg: (qpos_adr, dof_adr, carry_offset_z) or None
        self.held = None

    def _apply_grasp(self):
        if self.held is None:
            return
        qadr, dadr, off = self.held
        ppos = self.data.xpos[self.probe_id]
        self.data.qpos[qadr:qadr + 3] = [ppos[0], ppos[1], ppos[2] - off]
        self.data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[dadr:dadr + 6] = 0.0

    def goto(self, x: float, y: float, z: float, steps: int = SETTLE_STEPS,
             recorder=None):
        # Slide-joint targets are in joint space (zero = body initial pos),
        # so subtract the probe body's initial world position.
        ix, iy, iz = self.info.probe_init
        self.data.ctrl[self.ax] = x - ix
        self.data.ctrl[self.ay] = y - iy
        self.data.ctrl[self.az] = z - iz
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
            self._apply_grasp()
            if recorder is not None:
                recorder(self)

    def touch_force(self) -> float:
        return float(self.data.sensordata[self._touch_adr])


def scan_and_decode(model, data, info: SceneInfo, recorder=None,
                    log: list | None = None):
    """Raster every cell; return (decoded_text, per_cell_dotsets, raw_forces)."""
    rig = ProbeRig(model, data, info)
    z_up = info.tile_top_z + 0.04
    z_press = _press_center_z(info)

    hud = getattr(recorder, "hud", None)
    if hud is not None:
        hud["input"] = info.text
        hud["phase"] = "READ"

    decoded_cells: list[frozenset[int]] = []
    raw_forces: list[dict[int, float]] = []

    for i in range(info.n_cells):
        cx = info.cell_x0 + i * info.cell_pitch
        forces: dict[int, float] = {}
        present: set[int] = set()
        for dot in ALL_DOTS:
            dx, dy = dot_offset(dot, info.dot_pitch)
            tx, ty = cx + dx, dy
            # approach above the slot, then press down
            rig.goto(tx, ty, z_up, steps=60, recorder=recorder)
            rig.goto(tx, ty, z_press, steps=SETTLE_STEPS, recorder=recorder)
            f = rig.touch_force()
            forces[dot] = f
            if f > TOUCH_THRESHOLD:
                present.add(dot)
            if log is not None:
                log.append({
                    "cell": i, "dot": dot, "x": tx, "y": ty,
                    "z_target": z_press, "force": f,
                    "detected": f > TOUCH_THRESHOLD,
                })
            rig.goto(tx, ty, z_up, steps=40, recorder=recorder)
        decoded_cells.append(frozenset(present))
        raw_forces.append(forces)
        if hud is not None:
            hud["decoded"] = "".join(dots_to_char(c) for c in decoded_cells)

    text = "".join(dots_to_char(c) for c in decoded_cells)
    return text, decoded_cells, raw_forces
