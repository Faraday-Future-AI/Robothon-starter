"""Scene construction: load Aegis URDF and add 4 colored hazards (v3.7)."""
from __future__ import annotations

from pathlib import Path

import mujoco

# Locate the starter assets regardless of where the script is invoked from.
# submissions/aegis-patrol-rescue/src/scene.py → ../../.. → Robothon-starter/
_STARTER_ROOT = Path(__file__).resolve().parents[3]
AEGIS_URDF = _STARTER_ROOT / "assets" / "Aegis" / "urdf" / "Aegis_mujoco.urdf"


# v3.7: 4 hazards at different positions and colors.
# These define the multi-hazard sub-task set the robot must navigate.
HAZARD_SPECS = [
    # name,        pos,           geom_type,          size,    rgba
    ("hazard_red_ball",   [1.5,  0.0,  0.25], "sphere", [0.18], [1.0, 0.1, 0.1, 1.0]),
    ("hazard_yellow_box", [-1.2,  1.0,  0.20], "box",    [0.15, 0.15, 0.15], [1.0, 0.85, 0.1, 1.0]),
    ("hazard_blue_cyl",  [-1.2, -1.0,  0.30], "cylinder",[0.12, 0.20],  [0.2, 0.4, 1.0, 1.0]),
    ("hazard_green_cyl", [ 1.2,  1.4,  0.20], "cylinder",[0.10, 0.15],  [0.2, 0.9, 0.3, 1.0]),
]
# The primary "first" hazard that v3.6 was designed around.
PRIMARY_HAZARD = "hazard_red_ball"


def build_scene(urdf_path: Path | None = None) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build the simulation model and data.

    v3.7: 4 colored hazards (red ball, yellow box, blue cyl, green cyl) at
    different world positions. The robot's FSM still drives to whichever
    hazard is the current target (see sub_tasks.py).
    """
    if urdf_path is None:
        urdf_path = AEGIS_URDF
    if not urdf_path.exists():
        raise FileNotFoundError(
            f"Aegis URDF not found at {urdf_path}. "
            "Make sure you cloned the starter repo."
        )

    spec = mujoco.MjSpec.from_file(str(urdf_path))

    if spec.visual is not None and getattr(spec.visual, "global_", None) is not None:
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720

    base = spec.body("BASE_LINK")
    if base is not None and not _has_free_joint(spec, base):
        base.add_joint(name="robot_freejoint", type=mujoco.mjtJoint.mjJNT_FREE)

    floor = spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[5.0, 5.0, 0.1],
        pos=[0.0, 0.0, 0.0],
        rgba=[0.45, 0.55, 0.45, 1.0],
    )

    spec.worldbody.add_light(
        pos=[0.0, 0.0, 3.0], dir=[0.0, 0.0, -1.0],
        diffuse=[0.8, 0.8, 0.8], specular=[0.2, 0.2, 0.2],
    )

    # Add 4 hazards
    for name, pos, gtype, size, rgba in HAZARD_SPECS:
        body = spec.worldbody.add_body(name=name, pos=pos)
        body.add_joint(name=f"{name}_freejoint", type=mujoco.mjtJoint.mjJNT_FREE)
        if gtype == "sphere":
            body.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          size=size, rgba=rgba, contype=1, conaffinity=1, mass=0.2)
        elif gtype == "box":
            body.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=size, rgba=rgba, contype=1, conaffinity=1, mass=0.2)
        elif gtype == "cylinder":
            body.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=size, rgba=rgba, contype=1, conaffinity=1, mass=0.2)

    # v2: add a "laser beam" geom attached to the robot's BASE_LINK.
    laser_body = base.add_body(name="laser_body", pos=[0.4, 0.0, 0.0])
    laser_body.add_geom(
        name="laser_beam",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[1.0, 0.015, 0.015],
        rgba=[0.0, 1.0, 0.0, 0.30],
        contype=0, conaffinity=0,
    )

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _has_free_joint(spec: mujoco.MjSpec, body) -> bool:
    for j in body.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            return True
    return False
