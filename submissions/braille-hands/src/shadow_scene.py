"""Compose Shadow Hand + Braille tiles into one MuJoCo model via MjSpec.

The hand is rotated so the first finger (ff) points downward, mounted on three
slide joints (x/y/z) so the whole hand can be translated to raster the fingertip
across the reading tiles. A touch sensor on the ff distal phalanx reads dots.

This is the dexterous reading station — separate from the robust probe pipeline
so it cannot regress the verified core.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import mujoco
from robot_descriptions import shadow_hand_mj_description as _shd

from braille_encoder import dot_offset, text_to_cells

DOT_PITCH = 0.012
CELL_PITCH = 0.045
DOT_RADIUS = 0.0035
DOT_HEIGHT = 0.004
NUB_RADIUS = 0.003      # slim tactile sensor nub on the ff fingertip
NUB_LOCAL_Z = 0.040     # protrudes beyond the pad apex (body-local +z = downward)
TILE_THICK = 0.005
TILE_Z = 0.02

# finger posture targets (rad). ff extended, others curled out of the way.
FF_EXTEND = 0.0
CURL = 1.4

# hand mount pose (tuned via render): 180 deg about X -> fingers point down,
# mount lifted so the extended ff fingertip rests just above the tiles.
import os as _os
HAND_QUAT = [float(v) for v in
             _os.environ.get("HAND_QUAT", "0,1,0,0").split(",")]
HAND_POS = tuple(float(v) for v in
                 _os.environ.get("HAND_POS", "0,0,0.485").split(","))


@dataclass
class HandInfo:
    text: str
    n_cells: int
    cell_pitch: float
    dot_pitch: float
    tile_top_z: float
    cell_x0: float
    forearm_init: tuple[float, float, float]
    cal_xy: tuple[float, float]   # world xy of the calibration reference dot


def _add_tiles(spec: mujoco.MjSpec, text: str, x0: float):
    cells = text_to_cells(text)
    wb = spec.worldbody
    for i, dots in enumerate(cells):
        cx = x0 + i * CELL_PITCH
        b = wb.add_body(name=f"tile_{i}", pos=[cx, 0, TILE_Z])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=[CELL_PITCH / 2 - 0.002, DOT_PITCH * 1.6, TILE_THICK],
                   rgba=[0.85, 0.85, 0.88, 1])
        for dot in sorted(dots):
            dx, dy = dot_offset(dot, DOT_PITCH)
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=[dx, dy, TILE_THICK + DOT_HEIGHT],
                       size=[DOT_RADIUS, DOT_RADIUS, DOT_HEIGHT],
                       rgba=[0.15, 0.45, 0.95, 1])
    return len(cells)


def build_hand_scene(text: str):
    spec = mujoco.MjSpec.from_file(_shd.MJCF_PATH)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    # ground + lighting
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[2, 2, 0.1], rgba=[0.2, 0.2, 0.22, 1])
    lt = spec.worldbody.add_light(pos=[0.1, 0.0, 0.7], dir=[0, 0, -1])
    lt.diffuse = [0.9, 0.9, 0.9]
    lt2 = spec.worldbody.add_light(pos=[0.3, -0.3, 0.5], dir=[-0.4, 0.4, -1])
    lt2.diffuse = [0.5, 0.5, 0.55]

    x0 = 0.0
    tile_top = TILE_Z + TILE_THICK
    n = _add_tiles(spec, text, x0)

    # calibration station: a known raised dot left of cell 0. The hand descends
    # onto it once to auto-find the contact height, removing all manual tuning.
    cal_x, cal_y = x0 - 0.05, 0.0
    cb = spec.worldbody.add_body(name="cal_tile", pos=[cal_x, cal_y, TILE_Z])
    cb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.012, 0.012, TILE_THICK], rgba=[0.6, 0.85, 0.6, 1])
    cb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0, 0, TILE_THICK + DOT_HEIGHT],
                size=[DOT_RADIUS, DOT_RADIUS, DOT_HEIGHT],
                rgba=[0.2, 0.8, 0.3, 1])

    # rotate + lift the forearm so the ff fingertip points down over the tiles.
    forearm = spec.body("lh_forearm")
    forearm.quat = HAND_QUAT
    forearm_init = HAND_POS
    forearm.pos = forearm_init
    # three slide joints to translate the whole hand
    forearm.add_joint(name="hx", type=mujoco.mjtJoint.mjJNT_SLIDE,
                      axis=[1, 0, 0], range=[-0.15, CELL_PITCH * (n + 1)])
    forearm.add_joint(name="hy", type=mujoco.mjtJoint.mjJNT_SLIDE,
                      axis=[0, 1, 0], range=[-0.06, 0.06])
    forearm.add_joint(name="hz", type=mujoco.mjtJoint.mjJNT_SLIDE,
                      axis=[0, 0, 1], range=[-0.12, 0.12])

    # Instrumented fingertip: a slim rigid sensor nub protrudes from the ff pad
    # so it (not the broad phalanx) is the contact element — like a tactile
    # sensor on a real robot finger. The touch site encloses only the nub.
    distal = spec.body("lh_ffdistal")
    distal.add_geom(name="ff_nub", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    pos=[0, 0, NUB_LOCAL_Z], size=[NUB_RADIUS, 0, 0],
                    rgba=[0.95, 0.3, 0.2, 1])
    distal.add_site(name="ff_touch_site", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    pos=[0, 0, NUB_LOCAL_Z], size=[NUB_RADIUS * 2.2, 0, 0])
    spec.add_sensor(name="ff_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ff_touch_site")

    # position actuators for the 3 slide joints
    # Stiff position servos: the hand+forearm is heavy, so a soft gain sags
    # centimetres under gravity. kp must hold position firmly; kd damps it.
    kp, kd = 20000.0, 300.0
    for j in ("hx", "hy", "hz"):
        a = spec.add_actuator(name=f"A_{j}", target=j,
                              trntype=mujoco.mjtTrn.mjTRN_JOINT)
        gp = np.zeros(10); gp[0] = kp
        bp = np.zeros(10); bp[1] = -kp; bp[2] = -kd
        a.gainprm = gp
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.biasprm = bp
        a.ctrlrange = [-0.3, CELL_PITCH * (n + 1)]

    model = spec.compile()

    # The nub is the tactile sensor; the rest of the hand is the manipulator.
    # Disable collision on every hand geom except the nub so only the nub reads
    # the tiles (clean, probe-like discrimination). Hand still renders fully.
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        bid = model.geom_bodyid[g]
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith("lh_") and name != "ff_nub":
            model.geom_contype[g] = 0
            model.geom_conaffinity[g] = 0
        elif (name == "ff_nub" or bname.startswith("tile_")
              or bname == "cal_tile"):
            # the nub and the Braille surfaces must collide with each other
            # (the hand model's default class would otherwise disable them).
            model.geom_contype[g] = 1
            model.geom_conaffinity[g] = 1

    info = HandInfo(text=text, n_cells=n, cell_pitch=CELL_PITCH,
                    dot_pitch=DOT_PITCH, tile_top_z=tile_top, cell_x0=x0,
                    forearm_init=forearm_init, cal_xy=(cal_x, cal_y))
    return model, info


def set_reading_posture(model, data):
    """Extend ff, curl the other fingers and thumb away from the tiles."""
    def setj(name, val):
        try:
            jid = model.joint(name).id
            data.qpos[model.jnt_qposadr[jid]] = val
        except KeyError:
            pass
    for j in ("lh_FFJ4", "lh_FFJ3", "lh_FFJ2", "lh_FFJ1"):
        setj(j, FF_EXTEND)
    for f in ("MF", "RF", "LF"):
        for k in (3, 2, 1):
            setj(f"lh_{f}J{k}", CURL)
    for k in (5, 4, 2, 1):
        setj(f"lh_THJ{k}", 0.6)
    mujoco.mj_forward(model, data)


if __name__ == "__main__":
    import os
    import imageio.v2 as iio

    model, info = build_hand_scene("hi")
    data = mujoco.MjData(model)
    set_reading_posture(model, data)
    print(f"compiled: {model.nbody} bodies, {model.nu} actuators, "
          f"{model.nsensor} sensors; ff_touch present")
    fid = model.body("lh_ffdistal").id
    print("ff distal world pos:", np.round(data.xpos[fid], 3),
          "| tile_top", round(info.tile_top_z, 3))

    r = mujoco.Renderer(model, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.distance = float(os.environ.get("CAM_DIST", "0.7"))
    cam.azimuth = float(os.environ.get("CAM_AZ", "120"))
    cam.elevation = float(os.environ.get("CAM_EL", "-25"))
    lk = [float(v) for v in os.environ.get("CAM_LOOK", "0.15,0,0.05").split(",")]
    cam.lookat[:] = lk
    r.update_scene(data, camera=cam)
    os.makedirs("out", exist_ok=True)
    iio.imwrite("out/hand_pose.png", r.render())
    print("wrote out/hand_pose.png")
