"""Dexterous reading: the Shadow Hand fingertip rasters the Braille tiles.

Same deterministic raster logic as the probe pipeline, but the tactile element
is a real multi-finger hand: the first finger is extended, the others curled,
and the whole hand is translated on x/y/z slide actuators so the ff fingertip
presses each dot slot. The ff distal touch sensor reports contact force.

Run:  python src/shadow_read.py --text hi
"""

from __future__ import annotations

import argparse

import numpy as np
import mujoco

from braille_encoder import dot_offset, dots_to_char
from shadow_scene import build_hand_scene, set_reading_posture

ALL_DOTS = (1, 2, 3, 4, 5, 6)
SETTLE = 240
THRESH = 0.02


class HandRig:
    """Kinematically drives the 3 mount slide joints (hx/hy/hz).

    The heavy forearm makes a force servo unstable, so instead of actuators we
    pin the slide-joint positions directly each step (zeroing their velocity).
    The nub then tracks commands exactly while contact forces still register.
    """

    def __init__(self, model, data, info):
        self.model = model
        self.data = data
        self.info = info
        self.touch_adr = model.sensor_adr[model.sensor("ff_touch").id]
        self.gid = model.geom("ff_nub").id
        self.qx = int(model.jnt_qposadr[model.joint("hx").id])
        self.qy = int(model.jnt_qposadr[model.joint("hy").id])
        self.qz = int(model.jnt_qposadr[model.joint("hz").id])
        self.dx = int(model.jnt_dofadr[model.joint("hx").id])
        self.dy = int(model.jnt_dofadr[model.joint("hy").id])
        self.dz = int(model.jnt_dofadr[model.joint("hz").id])
        # Freeze every finger joint at its posture value so the hand is rigid
        # (compliant fingers would otherwise flex under gravity and ruin the
        # slide->nub mapping). Only hx/hy/hz move.
        self._frozen = []   # (qadr, dofadr, value)
        for jid in range(model.njnt):
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if jn.startswith("lh_"):
                qa = int(model.jnt_qposadr[jid])
                da = int(model.jnt_dofadr[jid])
                self._frozen.append((qa, da, float(data.qpos[qa])))
        # Empirically calibrate the slide-joint -> nub-world transform. The
        # rotated forearm frame makes the axes non-trivial, so we measure the
        # nub displacement per unit slide and invert it. Exact, frame-agnostic.
        self._j = np.zeros(3)
        self._settle(120)
        p0 = self._nub()
        cols = []
        for k in range(3):
            self._j[:] = 0.0
            self._j[k] = 0.01
            self._settle(120)
            cols.append((self._nub() - p0) / 0.01)
        self._j[:] = 0.0
        self._settle(120)
        self.base = p0
        self.M = np.column_stack(cols)        # world = base + M @ j
        self.Minv = np.linalg.inv(self.M)

    def _nub(self):
        return np.array(self.data.geom_xpos[self.gid], dtype=float)

    def _pin(self):
        self.data.qpos[self.qx] = self._j[0]
        self.data.qpos[self.qy] = self._j[1]
        self.data.qpos[self.qz] = self._j[2]
        self.data.qvel[self.dx] = 0.0
        self.data.qvel[self.dy] = 0.0
        self.data.qvel[self.dz] = 0.0
        for qa, da, val in self._frozen:   # hold the hand rigid
            self.data.qpos[qa] = val
            self.data.qvel[da] = 0.0

    def _settle(self, steps, recorder=None):
        for _ in range(steps):
            self._pin()
            mujoco.mj_step(self.model, self.data)
            if recorder is not None:
                recorder(self)
        self._pin()
        mujoco.mj_forward(self.model, self.data)

    def goto(self, x, y, z, steps=SETTLE, recorder=None):
        self._j = self.Minv @ (np.array([x, y, z]) - self.base)
        self._settle(steps, recorder=recorder)

    def touch_force(self):
        return float(self.data.sensordata[self.touch_adr])

    def calibrate(self, info, recorder=None):
        """Descend onto the known reference dot to find the contact height.

        Returns (contact_z, cal_force). All reading is done relative to this,
        so no hand-specific tuning constants are needed.
        """
        cx, cy = info.cal_xy
        z_hi = info.tile_top_z + 0.04
        # Empirically descend the command coordinate over a wide range until the
        # nub contacts the known reference dot. This auto-finds the contact
        # command height regardless of frame offset/scale.
        z = z_hi
        while z > info.tile_top_z - 0.06:
            self.goto(cx, cy, z_hi, steps=30, recorder=recorder)
            self.goto(cx, cy, z, steps=SETTLE, recorder=recorder)
            f = self.touch_force()
            if f > THRESH:
                return z, f
            z -= 0.002
        return info.tile_top_z - 0.04, 0.0      # fallback


def scan_and_decode(model, data, info, recorder=None, log=None):
    rig = HandRig(model, data, info)
    z_up = info.tile_top_z + 0.04

    hud = getattr(recorder, "hud", None)
    if hud is not None:
        hud["input"] = info.text
        hud["phase"] = "CALIBRATE"

    contact_z, cal_force = rig.calibrate(info, recorder=recorder)
    # press 1mm past contact for solid dot contact; flat tile is 8mm lower so
    # empty slots never touch.
    graze_z = contact_z - 0.001
    if hud is not None:
        hud["phase"] = "READ (Shadow Hand)"

    cells = []
    for i in range(info.n_cells):
        cx = info.cell_x0 + i * info.cell_pitch
        present = set()
        for dot in ALL_DOTS:
            dx, dy = dot_offset(dot, info.dot_pitch)
            tx, ty = cx + dx, dy
            rig.goto(tx, ty, z_up, steps=60, recorder=recorder)
            rig.goto(tx, ty, graze_z, steps=SETTLE, recorder=recorder)
            f = rig.touch_force()
            if f > THRESH:
                present.add(dot)
            if log is not None:
                log.append({"cell": i, "dot": dot, "force": f,
                            "detected": f > THRESH})
            rig.goto(tx, ty, z_up, steps=40, recorder=recorder)
        cells.append(frozenset(present))
        if hud is not None:
            hud["decoded"] = "".join(dots_to_char(c) for c in cells)
    return "".join(dots_to_char(c) for c in cells), cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="hi")
    ap.add_argument("--record", default=None,
                    help="path to write the Shadow Hand scan mp4")
    args = ap.parse_args()

    model, info = build_hand_scene(args.text)
    data = mujoco.MjData(model)
    set_reading_posture(model, data)

    recorder = None
    if args.record:
        from video import FrameRecorder
        recorder = FrameRecorder(
            model, data, stride=10, cam_distance=0.58, cam_azimuth=118,
            cam_elevation=-26, cam_lookat=(0.03, 0.0, 0.07),
            title="BRAILLE HANDS — Shadow Hand (24-DOF) reads Braille by touch")

    decoded, cells = scan_and_decode(model, data, info, recorder=recorder)
    target = args.text.lower()
    acc = sum(a == b for a, b in zip(decoded, target)) / max(len(target), 1)
    if recorder is not None:
        for _ in range(20):
            recorder.capture()
        recorder.save(args.record)
        print(f"wrote {args.record}")
    print(f"Shadow Hand (24-DOF) read {args.text!r} by touch -> "
          f"{decoded!r}  ({acc*100:.0f}% accuracy)")


if __name__ == "__main__":
    main()
