"""Programmatic scene construction (MjSpec API).

We load the bare Franka Emika Panda from `mujoco_menagerie`, mount it on a play
table, attach a tool-center-point (TCP) site between the gripper fingers for IK,
add an overhead camera + lighting, and expose helpers so each game module can drop
its own props onto the same table. The vendored robot XML is never edited.

The table top is the play surface; the robot base sits on it so the whole tabletop
falls inside the arm's comfortable workspace (verified by `scripts/check_reach`).
"""
from __future__ import annotations

import os
import numpy as np
import mujoco

_HERE = os.path.dirname(os.path.abspath(__file__))
_PANDA_XML = os.path.normpath(
    os.path.join(_HERE, "..", "vendor", "mujoco_menagerie", "franka_emika_panda", "panda.xml")
)

# --- play-area geometry (metres) ---------------------------------------------
TABLE_H = 0.40                 # table-top height; the robot base is mounted here
TABLE_CENTER = (0.34, 0.0)     # (x, y) centre of the table in front of the robot
TABLE_HALF = (0.40, 0.46)      # half extents in x, y
TABLE_THICK = 0.02

# 7 arm joints + the single gripper tendon actuator (menagerie panda)
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
ARM_ACTS = [f"actuator{i}" for i in range(1, 8)]
GRIPPER_ACT = "actuator8"
GRIPPER_OPEN = 255.0           # tendon ctrl: 255 = fully open, 0 = closing force
GRIPPER_CLOSE = 0.0

# A ready posture with the gripper pointing straight down onto the table.
# (Derived once with IK in scripts/check_reach, then frozen here for determinism.)
HOME_QPOS = np.array([0.0, 0.30, 0.0, -2.10, 0.0, 2.40, 0.785])


def panda_xml_path() -> str:
    return _PANDA_XML


def base_spec() -> "mujoco.MjSpec":
    """Return an MjSpec with the Panda mounted on the table, plus camera/lights/TCP.

    Game modules call this, add their props to `spec.worldbody`, then `spec.compile()`.
    """
    spec = mujoco.MjSpec.from_file(_PANDA_XML)
    spec.option.gravity = [0, 0, -9.81]
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]

    # Mount the robot base on the table surface.
    spec.body("link0").pos = [0.0, 0.0, TABLE_H]

    # TCP site between the fingers (z ~= +0.10 past the hand frame to the fingertips).
    hand = spec.body("hand")
    tcp = hand.add_site()
    tcp.name = "tcp"
    tcp.pos = [0.0, 0.0, 0.103]
    tcp.size = [0.005, 0.005, 0.005]
    tcp.rgba = [1.0, 0.2, 0.2, 0.0]
    tcp.type = mujoco.mjtGeom.mjGEOM_SPHERE

    # --- tactile sensing: a touch sensor on each fingertip + a wrist force/torque sensor.
    # Added in code (the vendored XML is never edited) so the arm can read contact force
    # the way the dexterous-hand entries do — used for grasp-force telemetry and the
    # disturbance-rejection metric.
    for fb, nm in (("left_finger", "touch_l"), ("right_finger", "touch_r")):
        site = spec.body(fb).add_site()
        site.name = nm + "_site"
        site.type = mujoco.mjtGeom.mjGEOM_BOX
        site.pos = [0.0, 0.004, 0.047]       # over the fingertip pads, facing the grasped object
        site.size = [0.013, 0.010, 0.020]
        site.rgba = [1.0, 0.5, 0.0, 0.0]
        s = spec.add_sensor()
        s.name = nm
        s.type = mujoco.mjtSensor.mjSENS_TOUCH
        s.objtype = mujoco.mjtObj.mjOBJ_SITE
        s.objname = nm + "_site"
    wsite = hand.add_site()
    wsite.name = "wrist_site"
    wsite.pos = [0.0, 0.0, 0.0]
    wsite.size = [0.005, 0.005, 0.005]
    wsite.rgba = [0.2, 0.6, 1.0, 0.0]
    for nm, stype in (("wrist_force", mujoco.mjtSensor.mjSENS_FORCE),
                      ("wrist_torque", mujoco.mjtSensor.mjSENS_TORQUE)):
        s = spec.add_sensor()
        s.name = nm
        s.type = stype
        s.objtype = mujoco.mjtObj.mjOBJ_SITE
        s.objname = "wrist_site"

    wb = spec.worldbody

    # Floor (visual only; play happens on the table).
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [3.0, 3.0, 0.05]
    floor.pos = [0, 0, 0]
    floor.rgba = [0.12, 0.13, 0.16, 1.0]

    # Play table (top surface exactly at TABLE_H).
    tx, ty = TABLE_CENTER
    top = wb.add_geom()
    top.name = "table_top"
    top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.size = [TABLE_HALF[0], TABLE_HALF[1], TABLE_THICK]
    top.pos = [tx, ty, TABLE_H - TABLE_THICK]
    top.rgba = [0.17, 0.45, 0.32, 1.0]      # arcade felt green
    top.friction = [0.9, 0.02, 0.001]
    top.condim = 3

    # A subtle raised rail around the table edge keeps stray pieces in frame.
    _add_rails(wb, tx, ty)

    # Lighting (the camera is a free MjvCamera created by the renderer, see arcade_camera).
    for lx, ly in [(0.3, 0.6), (0.3, -0.6)]:
        L = wb.add_light()
        L.pos = [lx, ly, 1.4]
        L.dir = [0.0, -np.sign(ly) * 0.3, -1.0]
        L.diffuse = [0.45, 0.45, 0.45]

    return spec


def arcade_camera() -> "mujoco.MjvCamera":
    """A 3/4 view that frames the whole table top."""
    cam = mujoco.MjvCamera()
    cam.azimuth = 90
    cam.elevation = -32
    cam.distance = 1.25
    tx, ty = TABLE_CENTER
    cam.lookat[:] = [tx + 0.02, ty, TABLE_H + 0.02]
    return cam


def _add_rails(wb, tx, ty) -> None:
    """Thin rails along the +x, -y and +y table edges (the robot sits on the -x edge)."""
    hx, hy = TABLE_HALF
    h, t = 0.012, 0.008
    rails = [
        ("rail_far", [tx + hx, ty, TABLE_H + h], [t, hy, h]),
        ("rail_left", [tx, ty + hy, TABLE_H + h], [hx, t, h]),
        ("rail_right", [tx, ty - hy, TABLE_H + h], [hx, t, h]),
    ]
    for name, pos, size in rails:
        g = wb.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = size
        g.pos = pos
        g.rgba = [0.30, 0.22, 0.16, 1.0]


# --- small prop helpers shared by the games ----------------------------------
def add_free_body(spec, name, pos):
    """Add a free body (6-DOF) at `pos`; caller attaches geoms and returns it."""
    b = spec.worldbody.add_body()
    b.name = name
    b.pos = list(pos)
    j = b.add_joint()
    j.name = name + "_free"
    j.type = mujoco.mjtJoint.mjJNT_FREE
    return b


def add_box_body(spec, name, pos, half, rgba, mass=None, friction=(1.0, 0.02, 0.001)):
    b = add_free_body(spec, name, pos)
    g = b.add_geom()
    g.name = name + "_g"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = list(half)
    g.rgba = list(rgba)
    g.friction = list(friction)
    g.condim = 4
    if mass is not None:
        g.mass = mass
    return b


def add_sphere_body(spec, name, pos, radius, rgba, mass=None, friction=(0.6, 0.02, 0.001)):
    b = add_free_body(spec, name, pos)
    g = b.add_geom()
    g.name = name + "_g"
    g.type = mujoco.mjtGeom.mjGEOM_SPHERE
    g.size = [radius, 0, 0]
    g.rgba = list(rgba)
    g.friction = list(friction)
    g.condim = 4
    if mass is not None:
        g.mass = mass
    return b


def add_ellipsoid_body(spec, name, pos, radii, rgba, mass=None, friction=(1.6, 0.05, 0.002)):
    """An egg-shaped free body (round in xy, taller in z) — stable to grasp across its
    minor axis with the parallel jaws, unlike a pure sphere that squirts out."""
    b = add_free_body(spec, name, pos)
    g = b.add_geom()
    g.name = name + "_g"
    g.type = mujoco.mjtGeom.mjGEOM_ELLIPSOID
    g.size = list(radii)
    g.rgba = list(rgba)
    g.friction = list(friction)
    g.condim = 4
    if mass is not None:
        g.mass = mass
    return b


def add_static_box(spec, name, pos, half, rgba, friction=(1.0, 0.02, 0.001)):
    """A fixed (world-attached) box — used for nests, walls and other furniture."""
    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = list(half)
    g.pos = list(pos)
    g.rgba = list(rgba)
    g.friction = list(friction)
    g.condim = 3
    return g
