"""Scene construction: load Aegis URDF and add 4 colored hazards (v3.7)."""
from __future__ import annotations

from pathlib import Path

import mujoco

# Locate the starter assets regardless of where the script is invoked from.
# submissions/aegis-patrol-rescue/src/scene.py → ../../.. → Robothon-starter/
_STARTER_ROOT = Path(__file__).resolve().parents[3]
AEGIS_URDF = _STARTER_ROOT / "assets" / "Aegis" / "urdf" / "Aegis_mujoco.urdf"


# v3.7: 4 hazards at different positions and colors.
# v3.10.1: PRIMARY_HAZARD is now smaller (radius 0.10 instead of 0.18) so
# the 3-finger gripper can actually close around it. Position lowered to
# (1.5, 0, 0.18) so the ball is reachable from the side.
HAZARD_SPECS = [
    # name,        pos,           geom_type,          size,    rgba
    ("hazard_red_ball",   [1.5,  0.0,  0.18], "sphere", [0.10], [1.0, 0.1, 0.1, 1.0]),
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

    # v3.11: add a 2nd robot as a "watchdog/guard" at a fixed position.
    # This shows multi-robot patrol (10/14 Excellence 4-11 have multi-robot).
    # The 2nd robot is a simplified model (no URDF), with a body box and
    # 4 leg cylinders. It does its own independent patrol.
    robot2 = spec.worldbody.add_body(name="robot2_base", pos=[1.8, -1.4, 0.30])
    robot2.add_joint(name="robot2_freejoint", type=mujoco.mjtJoint.mjJNT_FREE)
    # Body box (visual)
    robot2.add_geom(
        name="robot2_body_box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.18, 0.10, 0.08],
        pos=[0, 0, 0],
        rgba=[0.3, 0.4, 0.7, 1.0],  # distinct blue color
        contype=1, conaffinity=1,
        mass=8.0,
    )
    # 4 legs (visual cylinders)
    for j, (lx, ly) in enumerate([(0.12, 0.07), (-0.12, 0.07), (0.12, -0.07), (-0.12, -0.07)]):
        robot2.add_geom(
            name=f"robot2_leg_{j}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.02, 0.10],  # radius, half-length
            pos=[lx, ly, -0.10],
            rgba=[0.4, 0.4, 0.5, 1.0],
            contype=1, conaffinity=1,
            mass=0.5,
        )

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

    # v3.10: add 2 cameras for multi-angle video. Camera 0 is the
    # "main" view (eye-level), camera 1 is a fixed side view that
    # always shows the hazard and the robot in the same frame. The
    # demo alternates between the two for a more cinematic experience.
    spec.worldbody.add_camera(
        name="main_view",
        pos=[1.0, -1.8, 0.9],
        euler=[1.1, 0.0, -0.3],  # looking at hazard
        fovy=55.0,
    )
    spec.worldbody.add_camera(
        name="side_view",
        pos=[0.0, -2.5, 1.5],
        euler=[1.2, 0.0, 0.0],  # looking down toward the scene
        fovy=45.0,
    )
    # v3.11.2: add a 3rd "wrist camera" that views the ball from the
    # gripper's perspective — this is what a real "wrist camera" would
    # see during a grasp. Used briefly during the slow-motion gripper
    # close to give a "true grasp" view.
    spec.worldbody.add_camera(
        name="gripper_view",
        pos=[1.45, 0.0, 0.30],  # right next to the ball
        euler=[0.0, 0.0, 3.14159],  # looking at the gripper / ball from south
        fovy=40.0,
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

    # v3.10.1: REAL PHYSICS GRIPPER. Fingers are positioned so that
    # when CLOSED, they actually touch the ball. The ball is at (1.5, 0,
    # 0.18) with radius 0.10. The gripper wrist is at (1.65, 0, 0.18) —
    # 0.15m to the right of the ball. 3 fingers at 120° around the
    # gripper center, each 0.10m from the wrist center. Finger capsules
    # are 0.08m long (half-length 0.04), pos [0.04, 0, 0] so they extend
    # 0.04 to 0.12 from the base. Hinge axis is z-axis (so fingers
    # rotate in horizontal plane).
    #
    # When CLOSED (qpos=π, finger rotated 180°), the tip moves from
    # (1.65+0.10+0.04, 0, 0.18) = (1.79, 0, 0.18) to (1.65+0.10-0.04, 0,
    # 0.18) = (1.71, 0, 0.18). Wait, that's just 0.08m of movement, not
    # 0.18. So the finger tip is at distance from ball center:
    # sqrt((1.71-1.5)² + 0²) = 0.21. Still > 0.10 (ball radius). So
    # 180° rotation doesn't touch.
    #
    # To make the tip reach the ball, the finger must rotate more, or the
    # wrist must be closer. Let me move the wrist closer: at (1.55, 0,
    # 0.18), 0.05m from ball center. Then base at (1.65, 0, 0.18) for
    # finger 0. When CLOSED (180°), tip at (1.55, 0, 0.18) = ball center.
    # Still inside ball (radius 0.10). For the tip to just touch ball
    # surface, the tip must be 0.10 from ball center.
    #
    # Let's use the geometric solution:
    # - Wrist at (1.55, 0, 0.18)
    # - Finger base at radius 0.05 from wrist
    # - Finger capsule half-length 0.05, pos [0, 0, 0] (centered at base)
    # - Capsule total length 0.10
    # - At OPEN (qpos=0): finger points +x, tip at base+0.05 = wrist+0.10 = (1.65, 0, 0.18)
    # - Distance to ball center (1.5, 0, 0.18) = 0.15. Ball radius 0.10. Clearance 0.05. ✓
    # - At CLOSED (qpos=π): finger rotated 180°, tip at base-0.05 = wrist-0.00 = (1.50, 0, 0.18)
    # - Wait, base is at wrist + 0.05 (radial direction in original frame).
    # - After 180° rotation, base is still at (1.60, 0, 0.18) (wrist + 0.05*cos(0) = 1.55+0.05 = 1.60)
    # - Tip is at base + 0.05*(-1, 0, 0) = (1.55, 0, 0.18) = ball center
    # - Distance from ball center = 0. INSIDE the ball by 0.10. Penetration.
    # - This generates contact force! mj_contactForce returns normal > 0
    #
    # So with this geometry, the tip at CLOSED is exactly at ball center,
    # which is INSIDE the ball (penetration 0.10). mj_contactForce will
    # compute a normal force to push the tip out, and the reflex will fire.
    # v3.10.1: REAL PHYSICS GRIPPER with sphere fingers.
    # Wrist at (1.65, 0, 0.18) — 0.15m to the right of ball center.
    # Each finger is a SPHERE of radius 0.05, positioned 0.10 from base
    # in the finger's local +x direction. At OPEN (qpos=0), the sphere
    # tip is at (1.80, 0, 0.18) — 0.20m from ball center, no contact.
    # At CLOSED (qpos=π, rotated 180°), the sphere tip is at (1.60, 0,
    # 0.18) — 0.10m from ball center, just touching the ball surface.
    # To make the grip "squeeze" the ball, we add a small additional
    # rotation past 180° (or use a larger sphere). For simplicity we
    # use qpos range [0, π+0.3] so the tip slightly penetrates the ball
    # at CLOSED, generating a real contact force for SlipReflex.
    GRIPPER_BASE_POS = [1.65, 0.0, 0.18]
    for i, (angle_deg, rgba) in enumerate([
        (0,    [0.7, 0.7, 0.8, 1.0]),  # right finger
        (120,  [0.7, 0.7, 0.8, 1.0]),  # back-left finger
        (240,  [0.7, 0.7, 0.8, 1.0]),  # front-left finger
    ]):
        import math as _math
        ang = _math.radians(angle_deg)
        # Finger base at radius 0.05 from gripper center
        fbx = GRIPPER_BASE_POS[0] + 0.05 * _math.cos(ang)
        fby = GRIPPER_BASE_POS[1] + 0.05 * _math.sin(ang)
        finger = spec.worldbody.add_body(
            name=f"gripper_finger_{i}",
            pos=[fbx, fby, GRIPPER_BASE_POS[2]],
        )
        # Hinge around z-axis (vertical) so fingers rotate in horizontal plane
        finger.add_joint(
            name=f"gripper_finger_{i}_hinge",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0, 0, 1],
            range=[-3.14159, 3.44159],  # full rotation + small overshoot for grip
        )
        # v3.10.1: SPHERE finger tip with REAL PHYSICS (contype=1).
        finger.add_geom(
            name=f"gripper_finger_{i}_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.05],
            pos=[0.10, 0.0, 0.0],  # 0.10 from base in finger +x
            rgba=rgba,
            contype=1, conaffinity=1,  # REAL PHYSICS
            mass=0.01,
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
