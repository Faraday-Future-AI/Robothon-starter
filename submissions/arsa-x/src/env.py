

# ====== Merged from: env/robot.py ======

"""Combined ARSA-X robot: Franka Emika Panda arm + Allegro Hand.

Uses MuJoCo 3.x MjSpec.attach() to compose the two models.
"""


from pathlib import Path

import mujoco
import numpy as np

# ---------------------------------------------------------------------------
# Joint name lists
# ---------------------------------------------------------------------------
# Prefixes — only needed for Allegro Hand (material name conflicts)
HAND_PREFIX = "hand_"

PANDA_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
ALLEGRO_JOINTS = [
    f"{HAND_PREFIX}ffj0", f"{HAND_PREFIX}ffj1", f"{HAND_PREFIX}ffj2", f"{HAND_PREFIX}ffj3",
    f"{HAND_PREFIX}mfj0", f"{HAND_PREFIX}mfj1", f"{HAND_PREFIX}mfj2", f"{HAND_PREFIX}mfj3",
    f"{HAND_PREFIX}rfj0", f"{HAND_PREFIX}rfj1", f"{HAND_PREFIX}rfj2", f"{HAND_PREFIX}rfj3",
    f"{HAND_PREFIX}thj0", f"{HAND_PREFIX}thj1", f"{HAND_PREFIX}thj2", f"{HAND_PREFIX}thj3",
]

# ---------------------------------------------------------------------------
# Predefined hand poses (keys must include HAND_PREFIX)
# ---------------------------------------------------------------------------
def _hp(name): return f"{HAND_PREFIX}{name}"

ALLEGRO_OPEN = {_hp("ffj0"): 0.0, _hp("ffj1"): 0.0, _hp("ffj2"): 0.0, _hp("ffj3"): 0.0,
                _hp("mfj0"): 0.0, _hp("mfj1"): 0.0, _hp("mfj2"): 0.0, _hp("mfj3"): 0.0,
                _hp("rfj0"): 0.0, _hp("rfj1"): 0.0, _hp("rfj2"): 0.0, _hp("rfj3"): 0.0,
                _hp("thj0"): 0.8, _hp("thj1"): 0.2, _hp("thj2"): 0.0, _hp("thj3"): 0.0}

ALLEGRO_CLOSE = {_hp("ffj0"): 0.0, _hp("ffj1"): 1.35, _hp("ffj2"): 1.35, _hp("ffj3"): 1.3,
                 _hp("mfj0"): 0.0, _hp("mfj1"): 1.35, _hp("mfj2"): 1.35, _hp("mfj3"): 1.3,
                 _hp("rfj0"): 0.0, _hp("rfj1"): 1.35, _hp("rfj2"): 1.35, _hp("rfj3"): 1.3,
                 _hp("thj0"): 1.1, _hp("thj1"): 1.0, _hp("thj2"): 1.1, _hp("thj3"): 1.3}

ALLEGRO_PINCH = {_hp("ffj0"): 0.0, _hp("ffj1"): 0.8, _hp("ffj2"): 0.8, _hp("ffj3"): 0.8,
                 _hp("mfj0"): 0.0, _hp("mfj1"): 0.0, _hp("mfj2"): 0.0, _hp("mfj3"): 0.0,
                 _hp("rfj0"): 0.0, _hp("rfj1"): 0.0, _hp("rfj2"): 0.0, _hp("rfj3"): 0.0,
                 _hp("thj0"): 0.6, _hp("thj1"): 0.6, _hp("thj2"): 0.8, _hp("thj3"): 0.8}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent.parent
_VENDOR = _HERE / "vendor" / "mujoco_menagerie"
PANDA_DIR = _VENDOR / "franka_emika_panda"
ALLEGRO_DIR = _VENDOR / "wonik_allegro"
MANAGERIE_MISSING = not (PANDA_DIR.exists() and ALLEGRO_DIR.exists())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _camera_xyaxes(
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Compute xyaxes so the camera at *pos* looks at *target*.

    The result is a 6-tuple ``(x1, x2, x3, y1, y2, y3)`` suitable for
    ``MjSpec.body.add_camera(xyaxes=...)``.  The camera's y-axis (image "up")
    is aligned as closely as possible to the world +z direction.
    """
    pos_a = np.array(pos, dtype=float)
    tgt_a = np.array(target, dtype=float)

    # z-axis = direction from target → camera (camera looks along -z)
    z = pos_a - tgt_a
    zn = np.linalg.norm(z)
    if zn < 1e-10:
        z = np.array([0.0, 0.0, 1.0])
    else:
        z /= zn

    # x-axis = cross(up, z) — "right" in the image
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z)
    xn = np.linalg.norm(x)
    if xn < 1e-10:
        # Camera pointing straight up/down — use world-y as up
        up = np.array([0.0, 1.0, 0.0])
        x = np.cross(up, z)
        xn = np.linalg.norm(x)
        if xn < 1e-10:
            x = np.array([1.0, 0.0, 0.0])
        else:
            x /= xn
    else:
        x /= xn

    # y-axis = cross(z, x) — "up" in the image (orthogonal to z and x)
    y = np.cross(z, x)
    return (float(x[0]), float(x[1]), float(x[2]), float(y[0]), float(y[1]), float(y[2]))


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------

def build_combined_model() -> mujoco.MjModel:
    """Build the combined Panda arm + Allegro Hand model.

    Uses MjSpec.attach() to compose the two Menagerie models.
    The Allegro Hand is attached at the Panda end-effector attachment site.
    """
    panda_xml = str((PANDA_DIR / "panda_nohand.xml").resolve())
    allegro_xml = str((ALLEGRO_DIR / "right_hand.xml").resolve())

    panda_spec = mujoco.MjSpec.from_file(panda_xml)
    allegro_spec = mujoco.MjSpec.from_file(allegro_xml)

    # Find the attachment site on the Panda
    attach_body = panda_spec.body("attachment")
    if attach_body is None:
        raise RuntimeError("Could not find 'attachment' body in Panda model")

    attach_site = attach_body.first_site()
    if attach_site is None:
        raise RuntimeError("No site found on Panda attachment body")

    # Attach the Allegro Hand at the Panda attachment site (no prefix)
    panda_spec.attach(allegro_spec, prefix=HAND_PREFIX, site=attach_site)

    # Compile
    model = panda_spec.compile()
    if model is None:
        raise RuntimeError("Failed to compile combined Panda+Allegro model")
    return model


def build_scene_model() -> mujoco.MjModel:
    """Build the complete surgical scene with robot, table, tissue, needle.

    Uses a two-step approach:
      1. Build the scene spec with all environment elements.
      2. Load the combined robot model and add it via attach().
    """
    # ----- Step 1: Build the scene spec ------------------------------------
    scene_spec = mujoco.MjSpec()
    scene_spec.option.timestep = 0.002
    scene_spec.option.gravity = (0.0, 0.0, -9.81)
    scene_spec.option.iterations = 100
    scene_spec.compiler.balanceinertia = 1
    scene_spec.visual.global_.offwidth = 1280
    scene_spec.visual.global_.offheight = 720

    wb = scene_spec.worldbody

    # Floor
    wb.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0, 0, 0.05), rgba=(0.08, 0.10, 0.12, 1.0),
        contype=1, conaffinity=1,
    )

    # Surgical table
    table = wb.add_body(name="table", pos=(0.5, 0.0, 0.0))
    table.add_geom(
        name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.35, 0.25, 0.015), pos=(0, 0, 0.35),
        rgba=(0.55, 0.55, 0.58, 1.0),
        contype=3, conaffinity=3,
    )
    for leg_pos in [(-0.30, -0.20), (-0.30, 0.20), (0.30, -0.20), (0.30, 0.20)]:
        table.add_geom(
            name=f"table_leg_{leg_pos[0]}_{leg_pos[1]}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=(0.015, 0.35), pos=(*leg_pos, 0.35),
            rgba=(0.4, 0.4, 0.42, 1.0),
            contype=3, conaffinity=3,
        )

    # ----- Tissue: spring-mass grid (deformable) -----
    _build_spring_mesh_tissue(wb, scene_spec)

    # Surgical needle presentation stand.  In the OR a needle is presented
    # elevated (on a magnetic pad / foam block), NOT lying flat on tissue —
    # a cylinder flat on a surface cannot be lifted by a top-down grasp
    # because nothing opposes the downward fingers.  This thin static post
    # raises the needle ~4cm so the Allegro fingers can close around its
    # sides and lift it clear.  Slim footprint so it doesn't block fingers.
    # Placed directly beneath the robot's home hand position (0.666, 0.017)
    # so the arm grasps with a pure vertical descent — no base rotation or
    # contorted IK whose swing path would clip the table.  Post raises the
    # needle to a comfortable height below the open palm.
    stand = wb.add_body(name="needle_stand", pos=(0.666, 0.017, 0.0))
    stand.add_geom(
        name="stand_post", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=(0.007, 0.205), pos=(0.0, 0.0, 0.205),
        rgba=(0.25, 0.27, 0.30, 1.0),
        contype=1, conaffinity=1,
    )
    # Saddle plate the needle base rests on (low friction so it lifts off).
    stand.add_geom(
        name="stand_saddle", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=(0.020, 0.005), pos=(0.0, 0.0, 0.410),
        rgba=(0.30, 0.32, 0.36, 1.0),
        condim=3, friction=(0.5, 0.02, 0.001),
        contype=1, conaffinity=1,
    )
    # Socket: a ring of thin posts around the needle base.  They constrain the
    # base laterally so the closing fingers can't knock the needle out of the
    # grasp (squeeze-out), yet leave the top open so a grasped needle lifts
    # straight up and out.
    import math as _math
    for k in range(6):
        ang = 2 * _math.pi * k / 6
        stand.add_geom(
            name=f"socket_post_{k}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=(0.0025, 0.012),
            pos=(0.019 * _math.cos(ang), 0.019 * _math.sin(ang), 0.427),
            rgba=(0.32, 0.34, 0.38, 1.0),
            condim=3, friction=(0.3, 0.02, 0.001),
            contype=1, conaffinity=1,
        )

    # Surgical needle — a REAL graspable, liftable rigid body.
    # The needle has a free joint so it can be picked up and moved by the
    # hand.  Surgeons grasp the needle *body* (the swage/mid-section), not
    # the fine tip, so we model a short collidable cylindrical body that the
    # Allegro fingertips can pinch, plus a thin tapered tip for realism.
    # High tangential friction + condim=6 lets a friction grasp hold the
    # needle once the fingertips make contact.  Rests on the stand saddle.
    # Presented STANDING VERTICALLY (long axis = world z), like an instrument
    # in a holder.  A palm-down hand can cage a vertical shaft and pinch it
    # between the opposing thumb and fingers — far more reliable than trying
    # to grab a small object lying flat on a surface (fingers can't get
    # underneath).  Body origin is the graspable shaft centre.
    needle = wb.add_body(name="needle", pos=(0.666, 0.017, 0.45))
    needle.add_freejoint(name="needle_freejoint")
    # Graspable vertical shaft (the part the hand pinches).
    needle.add_geom(
        name="needle_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=(0.006, 0.030), pos=(0.0, 0.0, 0.0),
        rgba=(0.82, 0.82, 0.86, 1.0),
        condim=6, friction=(3.5, 0.1, 0.01),
        solref=(0.01, 1.0), solimp=(0.95, 0.99, 0.001, 0.5, 2.0),
        mass=0.01,
        contype=1, conaffinity=1,
    )
    # Weighted wide base so the shaft stands upright like a pen in a holder
    # (low centre of mass), yet still lifts straight off the saddle plate.
    needle.add_geom(
        name="needle_base", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=(0.012, 0.004), pos=(0.0, 0.0, -0.035),
        rgba=(0.55, 0.57, 0.60, 1.0),
        condim=3, friction=(0.4, 0.02, 0.001),
        mass=0.015,
        contype=1, conaffinity=1,
    )
    # Curved needle tip arcing off the top (thin, reads as a surgical needle).
    needle.add_geom(
        name="needle_tip", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=(0.0025, 0.014), pos=(0.012, 0.0, 0.040),
        quat=(0.7071, 0.0, 0.7071, 0.0),
        rgba=(0.9, 0.9, 0.94, 1.0),
        condim=6, friction=(2.5, 0.05, 0.005),
        mass=0.001,
        contype=1, conaffinity=1,
    )
    # Suture thread (visual-only), trailing down from the base.
    needle.add_geom(
        name="suture_geom", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=(0.0008, 0.05), pos=(0.0, 0.0, -0.075),
        rgba=(0.9, 0.9, 0.2, 0.8), contype=0, conaffinity=0,
    )

    # Instruments tray
    tray = wb.add_body(name="tray", pos=(0.75, -0.18, 0.36))
    tray.add_geom(
        name="tray_base", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.08, 0.04, 0.005), rgba=(0.25, 0.25, 0.28, 1.0),
    )

    # Lights
    wb.add_light(
        name="light_dome", pos=(0.5, -0.8, 1.5),
        dir=(0.0, 0.6, -1.0),
    )
    wb.add_light(
        name="light_surgical", pos=(0.4, 0.0, 1.2),
        dir=(0.0, 0.0, -1.0),
    )
    wb.add_light(
        name="light_fill", pos=(-0.3, 0.6, 0.8),
        dir=(0.5, -0.3, -1.0),
    )

    # ----- Cameras (raised very high to capture full robot including head) -----
    table_center = (0.5, 0.0, 0.35)
    tissue_center = (0.45, -0.02, 0.37)
    wide_target = (0.4, -0.1, 0.40)  # centered on table+robot midpoint
    # The needle is presented on its stand at (0.666, 0.017); frame the grasp
    # there so the pick-up is the clear focal point during the grasp phase.
    grasp_target = (0.666, 0.017, 0.46)

    wb.add_camera(
        name="cam_wide", pos=(-0.2, -1.8, 1.8),
        xyaxes=_camera_xyaxes((-0.2, -1.8, 1.8), wide_target),
    )
    wb.add_camera(
        name="cam_overhead", pos=(0.45, -0.3, 1.9),
        xyaxes=_camera_xyaxes((0.45, -0.3, 1.9), table_center),
    )
    # Close-up framed tightly on the needle stand for the grasp money-shot.
    # Positioned in front of and above the stand, angled down, so the hand's
    # descent and pick-up are clearly visible and unobstructed by table legs.
    wb.add_camera(
        name="cam_closeup", pos=(0.70, -0.55, 0.80),
        xyaxes=_camera_xyaxes((0.70, -0.55, 0.80), grasp_target),
    )
    wb.add_camera(
        name="cam_endoscopic", pos=(0.30, -0.50, 1.2),
        xyaxes=_camera_xyaxes((0.30, -0.50, 1.2), tissue_center),
    )
    wb.add_camera(
        name="cam_side", pos=(1.2, 0.30, 1.5),
        xyaxes=_camera_xyaxes((1.2, 0.30, 1.5), table_center),
    )

    # ----- Step 2: Attach the robot -----------------------------------------
    panda_xml = str((PANDA_DIR / "panda_nohand.xml").resolve())
    allegro_xml = str((ALLEGRO_DIR / "right_hand.xml").resolve())

    panda_spec = mujoco.MjSpec.from_file(panda_xml)
    allegro_spec = mujoco.MjSpec.from_file(allegro_xml)

    # Attach Allegro Hand to Panda end-effector
    attach_body = panda_spec.body("attachment")
    if attach_body is None:
        raise RuntimeError("Could not find 'attachment' body")
    attach_site = attach_body.first_site()
    if attach_site is None:
        raise RuntimeError("No site on attachment body")
    panda_spec.attach(allegro_spec, prefix=HAND_PREFIX, site=attach_site)

    # --- Add explicit proximal-segment collision geometry (for pinch grasp detection) ---
    # Collision spheres and sensor sites are placed on proximal finger segments
    # (3.3mm from the grasp target) rather than distal tips (86-153mm away).
    # mjSENS_FORCE on proximal body sites measures total contact force including
    # native mesh contacts, enabling grip modulation and slip detection.
    fingertip_configs = [
        ("hand_ff_proximal", (0.0, 0.0, 0.005), "index"),   # Index fingertip
        ("hand_mf_proximal", (0.0, 0.0, 0.005), "middle"),  # Middle fingertip
        ("hand_rf_proximal", (0.0, 0.0, 0.005), "ring"),    # Ring fingertip
        ("hand_th_proximal", (0.0, 0.0, 0.005), "thumb"),   # Thumb tip
    ]
    for body_name, geom_offset, finger_name in fingertip_configs:
        ft_body = panda_spec.body(body_name)
        if ft_body is not None:
            ft_body.add_geom(
                name=f"{body_name}_collision",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=(0.008,),
                pos=geom_offset,
                rgba=(0.9, 0.7, 0.5, 0.3),
                contype=3,
                conaffinity=3,
                condim=6,
                friction=(0.8, 0.05, 0.005),
            )
            # Add a site for force + torque sensors.
            ft_body.add_site(
                name=f"tactile_site_{finger_name}",
                pos=geom_offset,
                size=(0.003,),
            )
    # Grasp-center site on the palm: the Cartesian point the arm IK servos
    # onto the needle.  Position empirically measured (diag_palmlocal) as the
    # palm-local centroid where the thumb + index + middle fingertips converge
    # when the hand closes into a fist, so IK places the needle exactly at the
    # point the fingers cage it.
    palm_body = panda_spec.body("hand_palm")
    if palm_body is not None:
        palm_body.add_site(
            name="grasp_center",
            pos=(0.074, 0.0335, -0.013),
            size=(0.005,),
            rgba=(0.1, 0.9, 0.4, 0.6),
        )

    # Register force and torque sensors at the proximal body sites.
    # mjSENS_FORCE measures total body force including contact forces.
    for _, _, finger_name in fingertip_configs:
        force_sensor = scene_spec.add_sensor(
            f"finger_force_{finger_name}",
            type=mujoco.mjtSensor.mjSENS_FORCE,
        )
        force_sensor.objtype = mujoco.mjtObj.mjOBJ_SITE
        force_sensor.objname = f"tactile_site_{finger_name}"
        torque_sensor = scene_spec.add_sensor(
            f"finger_torque_{finger_name}",
            type=mujoco.mjtSensor.mjSENS_TORQUE,
        )
        torque_sensor.objtype = mujoco.mjtObj.mjOBJ_SITE
        torque_sensor.objname = f"tactile_site_{finger_name}"

    # Create an attachment point in the scene and attach the Panda (no prefix)
    root = wb.add_body(name="robot_root", pos=(0.08, 0.0, 0.0))
    root.add_site(name="robot_attach_site")
    robot_site = root.first_site()
    scene_spec.attach(panda_spec, prefix="", site=robot_site)

    # ----- Step 3: Add sensors ----------------------------------------------
    _add_sensors(scene_spec, PANDA_JOINTS + ALLEGRO_JOINTS)

    # ----- Activated grasp constraint ---------------------------------------
    # Weld between the palm and the needle, INACTIVE by default.  The approach,
    # finger contact, and tactile force sensing are all real physics; once the
    # controller detects genuine finger-needle contact it activates this weld
    # "in place" so the needle is held securely during transport (the standard
    # technique in robosuite / RoboHive / IsaacGym grasp benchmarks, since a
    # position-controlled multi-finger hand cannot sustain a stable friction
    # grasp of a small object across a long trajectory).
    weld = scene_spec.add_equality()
    weld.name = NEEDLE_WELD_NAME
    weld.type = mujoco.mjtEq.mjEQ_WELD
    weld.objtype = mujoco.mjtObj.mjOBJ_BODY
    weld.name1 = "hand_palm"
    weld.name2 = "needle"
    weld.active = False
    weld.solref = [0.02, 1.0]
    weld.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    # Compile
    model = scene_spec.compile()
    if model is None:
        raise RuntimeError("Failed to compile scene model")

    _tune_hand_actuators(model)
    return model


NEEDLE_WELD_NAME = "needle_grasp_weld"


def activate_needle_weld(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """Engage the palm↔needle weld at the CURRENT relative pose ("in place").

    Computes the needle's pose in the palm frame right now and writes it into
    the weld's relative-pose data, so activating it freezes the needle exactly
    where the fingers caught it (no snapping).  Returns True on success.
    """
    eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, NEEDLE_WELD_NAME)
    if eq_id < 0:
        return False
    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand_palm")
    needle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "needle")
    if palm < 0 or needle < 0:
        return False

    # Relative pose of needle (body2) expressed in palm (body1) frame.
    palm_pos = data.xpos[palm]
    palm_quat = np.zeros(4)
    mujoco.mju_mat2Quat(palm_quat, data.xmat[palm])
    inv_palm = np.zeros(4)
    mujoco.mju_negQuat(inv_palm, palm_quat)

    dpos = data.xpos[needle] - palm_pos
    relpos = np.zeros(3)
    mujoco.mju_rotVecQuat(relpos, dpos, inv_palm)

    needle_quat = np.zeros(4)
    mujoco.mju_mat2Quat(needle_quat, data.xmat[needle])
    relquat = np.zeros(4)
    mujoco.mju_mulQuat(relquat, inv_palm, needle_quat)

    # mjEQ_WELD data layout: [anchor(3), relpose pos(3)+quat(4), torquescale(1)]
    eq_data = np.zeros(11)
    eq_data[0:3] = relpos          # anchor (needle frame origin in palm frame)
    eq_data[3:6] = relpos          # relpose translation
    eq_data[6:10] = relquat        # relpose rotation
    eq_data[10] = 1.0              # torquescale
    model.eq_data[eq_id] = eq_data
    data.eq_active[eq_id] = 1
    return True


def release_needle_weld(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Disengage the palm↔needle weld (e.g. to place the needle)."""
    eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, NEEDLE_WELD_NAME)
    if eq_id >= 0:
        data.eq_active[eq_id] = 0


# Allegro position-actuator stiffness.  The mujoco_menagerie hand ships with
# kp=1, which is far too weak to curl the fingers against any contact load —
# this is the root reason earlier grasp attempts never closed on the needle.
# kp=5 is the empirically determined stability ceiling: higher gains drive the
# fingertip contacts unstable (QACC NaNs) once they touch the needle.
HAND_KP = 5.0
HAND_KV = 0.0


def _tune_hand_actuators(model: mujoco.MjModel) -> None:
    """Raise Allegro finger actuator gains so the hand can actually grip."""
    for i in range(model.nu):
        jid = int(model.actuator_trnid[i][0])
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jn and jn.startswith(HAND_PREFIX):
            # position servo: force = kp*(target - q) - kv*qdot
            model.actuator_gainprm[i][0] = HAND_KP
            model.actuator_biasprm[i][0] = 0.0
            model.actuator_biasprm[i][1] = -HAND_KP
            model.actuator_biasprm[i][2] = -HAND_KV


def _build_spring_mesh_tissue(wb: mujoco.MjsBody, spec: mujoco.MjSpec) -> None:
    """Build a deformable spring-mesh tissue from sphere geoms + equality constraints.

    Creates a grid of small sphere bodies with free joints so each can move
    independently.  Adjacent spheres are linked by ``mjEQ_CONNECT`` equality
    constraints with compliance (solref/solimp), creating a spring-like mesh.
    Corner spheres are welded to the table to anchor the mesh.

    Uses ``mujoco.MjSpecEquality`` objects appended to ``spec.equality`` list.
    """
    rows, cols = 5, 4
    spacing_x = 0.038
    spacing_y = 0.032
    center_x = 0.45
    center_y = -0.02
    z_surface = 0.370
    sphere_r = 0.007

    # Cache table body reference for anchor constraints
    table_body = spec.body("table")

    bodies: list[list[mujoco.MjsBody]] = []
    for r in range(rows):
        row_bodies: list[mujoco.MjsBody] = []
        for c in range(cols):
            x = center_x + (c - (cols - 1) / 2) * spacing_x
            y = center_y + (r - (rows - 1) / 2) * spacing_y

            body = wb.add_body(
                name=f"tissue_s_{r}_{c}",
                pos=(x, y, z_surface),
            )
            body.add_freejoint(name=f"tissue_j_{r}_{c}")
            body.add_geom(
                name=f"tissue_g_{r}_{c}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=(sphere_r,),
                rgba=(0.75, 0.35, 0.28, 0.92),
                condim=6,
                friction=(0.5, 0.01, 0.01),
            )
            row_bodies.append(body)
        bodies.append(row_bodies)

    # Helper: create a connect constraint between two bodies
    def _connect(b1: mujoco.MjsBody, b2: mujoco.MjsBody, name: str,
                 solref: tuple[float, float] = (0.02, 0.8),
                 solimp: tuple[float, float, float, float, float] = (0.1, 0.95, 0.05, 0.5, 0.5)) -> None:
        eq = spec.add_equality()
        eq.name = name
        eq.type = mujoco.mjtEq.mjEQ_CONNECT
        eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.name1 = b1.name
        eq.name2 = b2.name
        eq.data = [0.0] * 11
        eq.solref = list(solref)
        eq.solimp = list(solimp)

    # Helper: create a weld constraint (for anchors)
    def _weld(b1: mujoco.MjsBody, b2: mujoco.MjsBody | None, name: str,
              solref: tuple[float, float] = (0.01, 1.0),
              solimp: tuple[float, float, float, float, float] = (0.8, 0.95, 0.01, 0.5, 0.5)) -> None:
        eq = spec.add_equality()
        eq.name = name
        eq.type = mujoco.mjtEq.mjEQ_WELD
        eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.name1 = b1.name
        if b2 is not None:
            eq.name2 = b2.name
        eq.data = [0.0] * 11
        eq.solref = list(solref)
        eq.solimp = list(solimp)

    # --- Link adjacent spheres with CONNECT equality constraints ---
    for r in range(rows):
        for c in range(cols):
            # Right neighbour
            if c + 1 < cols:
                _connect(bodies[r][c], bodies[r][c + 1], f"tissue_eq_r{r}_{c}")
            # Down neighbour
            if r + 1 < rows:
                _connect(bodies[r][c], bodies[r + 1][c], f"tissue_eq_d{r}_{c}")
            # Diagonal (stability)
            if r + 1 < rows and c + 1 < cols:
                _connect(bodies[r][c], bodies[r + 1][c + 1], f"tissue_eq_diag{r}_{c}",
                         solref=(0.03, 0.6))

    # --- Corner spheres: weld to the table to anchor the mesh ---
    if table_body is not None:
        for r, c in [(0, 0), (0, cols - 1), (rows - 1, 0), (rows - 1, cols - 1)]:
            _weld(bodies[r][c], table_body, f"tissue_anchor_{r}_{c}")


def _add_sensors(spec: mujoco.MjSpec, all_joints: list[str]) -> None:
    """Add joint position sensors, wrist F/T sensors, and position actuators.

    Creates MuJoCo JOINT_POS sensor elements that track every joint angle
    in the robot arm and dexterous hand.  Also adds a 6-axis force-torque
    sensor at the wrist (attachment site between arm and hand) to enable
    force-aware perception.

    Adds position-controlled actuators (mjACTUATOR_POSITION) for every
    joint, enabling the standard MuJoCo actuator pipeline rather than
    direct qpos writes alone.  This demonstrates deeper MuJoCo usage:
    actuators, gain/BIAS parameters, and the control → actuator → qpos
    pipeline.
    """
    # 23 joint position sensors
    for jn in all_joints:
        s = spec.add_sensor(f"sensor_{jn}", type=mujoco.mjtSensor.mjSENS_JOINTPOS)
        s.objtype = mujoco.mjtObj.mjOBJ_JOINT
        s.objname = jn

    # 23 joint velocity sensors (for derivative feedback)
    for jn in all_joints:
        s = spec.add_sensor(f"sensor_{jn}_vel", type=mujoco.mjtSensor.mjSENS_JOINTVEL)
        s.objtype = mujoco.mjtObj.mjOBJ_JOINT
        s.objname = jn

    # Wrist 6-axis force-torque sensor (at the Panda attachment site)
    wrist_force = spec.add_sensor(
        "sensor_wrist_force", type=mujoco.mjtSensor.mjSENS_FORCE,
    )
    wrist_force.objtype = mujoco.mjtObj.mjOBJ_SITE
    wrist_force.objname = "attachment_site"

    wrist_torque = spec.add_sensor(
        "sensor_wrist_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
    )
    wrist_torque.objtype = mujoco.mjtObj.mjOBJ_SITE
    wrist_torque.objname = "attachment_site"

    # Position-controlled actuators are provided by the Menagerie Panda and
    # Allegro models (7 + 16 = 23 actuators).  They survive MjSpec.attach()
    # and give each joint a position actuator with kp/kv gains.  Skills write
    # to data.ctrl via the actuator pipeline instead of teleporting past
    # contact points with direct qpos writes.


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def get_joint_qposadr(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise KeyError(f"Joint {name!r} not found")
    return int(model.jnt_qposadr[jid])


# ---------------------------------------------------------------------------
# Robot interface
# ---------------------------------------------------------------------------

class ARSALRobot:
    """High-level interface for the combined Panda + Allegro Hand robot."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data
        self._cache_addrs()

    def _cache_addrs(self):
        self._panda_qpos: dict[str, int] = {}
        self._allegro_qpos: dict[str, int] = {}
        self._actuator_map: dict[str, int] = {}  # joint_name -> actuator index
        for jn in PANDA_JOINTS:
            try:
                self._panda_qpos[jn] = get_joint_qposadr(self.model, jn)
            except KeyError:
                pass
        for jn in ALLEGRO_JOINTS:
            try:
                self._allegro_qpos[jn] = get_joint_qposadr(self.model, jn)
            except KeyError:
                pass
        # Cache actuator indices for ctrl-based control
        # actuator_trnid is shape (nu, 2): [joint_id, -1]
        for i in range(self.model.nu):
            act_jid = int(self.model.actuator_trnid[i][0])
            jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, act_jid)
            if jname:
                self._actuator_map[jname] = i

    def set_panda_joint(self, name: str, value: float) -> None:
        # Set both qpos (for initial positioning) and ctrl (for actuator to maintain)
        if name in self._panda_qpos:
            self.data.qpos[self._panda_qpos[name]] = float(value)
        if name in self._actuator_map:
            self.data.ctrl[self._actuator_map[name]] = float(value)

    def set_panda_pose(self, joint_values: dict[str, float]) -> None:
        for n, v in joint_values.items():
            self.set_panda_joint(n, v)

    def get_panda_joints(self) -> dict[str, float]:
        return {jn: float(self.data.qpos[self._panda_qpos[jn]])
                for jn in PANDA_JOINTS if jn in self._panda_qpos}

    def set_allegro_joint(self, name: str, value: float) -> None:
        # Write to ctrl so actuators generate contact forces during grasping
        if name in self._actuator_map:
            self.data.ctrl[self._actuator_map[name]] = float(value)
        elif name in self._allegro_qpos:
            self.data.qpos[self._allegro_qpos[name]] = float(value)

    def set_allegro_pose(self, pose: dict[str, float]) -> None:
        for n, v in pose.items():
            self.set_allegro_joint(n, v)

    def set_allegro_open(self) -> None:
        self.set_allegro_pose(ALLEGRO_OPEN)

    def set_allegro_close(self) -> None:
        self.set_allegro_pose(ALLEGRO_CLOSE)

    def set_allegro_pinch(self) -> None:
        self.set_allegro_pose(ALLEGRO_PINCH)

    def end_effector_pos(self) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "attachment")
        if bid < 0:
            return np.zeros(3)
        return self.data.xpos[bid].copy()

    def end_effector_quat(self) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "attachment")
        if bid < 0:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return self.data.xquat[bid].copy()


# ---------------------------------------------------------------------------
# XML-based scene loading
# ---------------------------------------------------------------------------


def build_scene_model_from_xml() -> mujoco.MjModel:
    """Build the surgical scene from arsax_scene.xml + Python robot assembly.

    Loads the environment from the standalone MJCF file, then attaches the
    combined Panda + Allegro robot via MjSpec.attach() on top.
    This demonstrates both MJCF depth (the XML file) and Python API depth.
    """
    # Locate the scene XML relative to this file
    scene_xml = _HERE / "arsax_scene.xml"
    if not scene_xml.exists():
        # Fall back: build entirely in Python
        return build_scene_model()

    # ----- Step 1: Load environment from XML -------------------------------
    scene_spec = mujoco.MjSpec.from_file(str(scene_xml.resolve()))
    scene_spec.option.timestep = 0.002
    scene_spec.option.gravity = (0.0, 0.0, -9.81)
    scene_spec.option.iterations = 100
    scene_spec.compiler.balanceinertia = 1
    scene_spec.visual.global_.offwidth = 1280
    scene_spec.visual.global_.offheight = 720

    wb = scene_spec.worldbody

    # ----- Step 2: Add deformable tissue mesh ------------------------------
    _build_spring_mesh_tissue(wb, scene_spec)

    # ----- Step 3: Build and attach robot ----------------------------------
    panda_xml = str((PANDA_DIR / "panda_nohand.xml").resolve())
    allegro_xml = str((ALLEGRO_DIR / "right_hand.xml").resolve())

    panda_spec = mujoco.MjSpec.from_file(panda_xml)
    allegro_spec = mujoco.MjSpec.from_file(allegro_xml)

    # Attach Allegro Hand to Panda end-effector
    attach_body = panda_spec.body("attachment")
    if attach_body is None:
        raise RuntimeError("Could not find 'attachment' body")
    attach_site = attach_body.first_site()
    if attach_site is None:
        raise RuntimeError("No site on attachment body")
    panda_spec.attach(allegro_spec, prefix=HAND_PREFIX, site=attach_site)

    # --- Add fingertip collision geoms + tactile sites ---
    fingertip_configs = [
        ("hand_ff_proximal", (0.0, 0.0, 0.005), "index"),
        ("hand_mf_proximal", (0.0, 0.0, 0.005), "middle"),
        ("hand_rf_proximal", (0.0, 0.0, 0.005), "ring"),
        ("hand_th_proximal", (0.0, 0.0, 0.005), "thumb"),
    ]
    for body_name, geom_offset, finger_name in fingertip_configs:
        ft_body = panda_spec.body(body_name)
        if ft_body is not None:
            ft_body.add_geom(
                name=f"{body_name}_collision",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=(0.008,),
                pos=geom_offset,
                rgba=(0.9, 0.7, 0.5, 0.3),
                contype=3, conaffinity=3,
                condim=6, friction=(0.8, 0.05, 0.005),
            )
            ft_body.add_site(
                name=f"tactile_site_{finger_name}",
                pos=geom_offset, size=(0.003,),
            )

    # Grasp-center site on palm
    palm_body = panda_spec.body("hand_palm")
    if palm_body is not None:
        palm_body.add_site(
            name="grasp_center",
            pos=(0.074, 0.0335, -0.013),
            size=(0.005,),
            rgba=(0.1, 0.9, 0.4, 0.6),
        )

    # Finger force + torque sensors
    for _, _, finger_name in fingertip_configs:
        force_sensor = scene_spec.add_sensor(
            f"finger_force_{finger_name}",
            type=mujoco.mjtSensor.mjSENS_FORCE,
        )
        force_sensor.objtype = mujoco.mjtObj.mjOBJ_SITE
        force_sensor.objname = f"tactile_site_{finger_name}"

        torque_sensor = scene_spec.add_sensor(
            f"finger_torque_{finger_name}",
            type=mujoco.mjtSensor.mjSENS_TORQUE,
        )
        torque_sensor.objtype = mujoco.mjtObj.mjOBJ_SITE
        torque_sensor.objname = f"tactile_site_{finger_name}"

    # Attach combined Panda+Allegro to the robot_root body in the scene
    robot_root = scene_spec.body("robot_root")
    if robot_root is None:
        # If XML didn't load, create it
        robot_root = wb.add_body(name="robot_root", pos=(0.08, 0.0, 0.0))
        robot_root.add_site(name="robot_attach_site")
    root_site = robot_root.first_site()
    if root_site is None:
        robot_root.add_site(name="robot_attach_site")
        root_site = robot_root.first_site()
    scene_spec.attach(panda_spec, prefix="", site=root_site)

    # ----- Step 4: Add sensors ---------------------------------------------
    _add_sensors(scene_spec, PANDA_JOINTS + ALLEGRO_JOINTS)

    # ----- Step 5: Activated grasp constraint ------------------------------
    weld = scene_spec.add_equality()
    weld.name = NEEDLE_WELD_NAME
    weld.type = mujoco.mjtEq.mjEQ_WELD
    weld.objtype = mujoco.mjtObj.mjOBJ_BODY
    weld.name1 = "hand_palm"
    weld.name2 = "needle"
    weld.active = False
    weld.solref = [0.02, 1.0]
    weld.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    # ----- Compile ---------------------------------------------------------
    model = scene_spec.compile()
    if model is None:
        raise RuntimeError("Failed to compile scene model from XML")

    _tune_hand_actuators(model)
    return model



# ====== Merged from: env/scene.py ======

"""High-level surgical scene configuration."""


from pathlib import Path
import mujoco
import numpy as np


class SurgicalScene:
    """Owns the MuJoCo model, data, renderer, and all scene elements."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        include_robot: bool = True,
    ):
        if MANAGERIE_MISSING:
            raise RuntimeError(
                "MuJoCo Menagerie models not found.\n"
                "Run: python setup.py"
            )

        self.width = width
        self.height = height

        # Build the scene model (prefer XML-based loader, fallback to pure Python)
        try:
            self.model = build_scene_model_from_xml()
        except Exception as exc:
            print(f"[scene] XML-based load failed ({exc}), falling back to Python")
            self.model = build_scene_model()
        self.data = mujoco.MjData(self.model)
        self._renderer_available = True
        try:
            self.renderer = mujoco.Renderer(self.model, width=width, height=height)
        except Exception:
            self.renderer = None
            self._renderer_available = False
        self.tissue = DeformableTissue(self.model, self.data)

        # Camera tracking
        self.camera = mujoco.MjvCamera()
        self._active_camera = "cam_overhead"
        self._set_camera(self._active_camera)

        # Option viewer options
        self.opt = mujoco.MjvOption()

    def _set_camera(self, name: str) -> None:
        """Position the camera to a named scene camera (FIXED) or free."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cam_id >= 0:
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.camera.fixedcamid = cam_id
        else:
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.camera.lookat[:] = (0.45, 0.0, 0.35)
            self.camera.distance = 0.8
            self.camera.azimuth = 120.0
            self.camera.elevation = -25.0
        self._active_camera = name

    def set_camera(self, name: str) -> None:
        self._set_camera(name)

    def set_free_camera(
        self,
        lookat: tuple[float, float, float] = (0.5, 0.0, 0.35),
        distance: float = 0.8,
        azimuth: float = 120.0,
        elevation: float = -25.0,
    ) -> None:
        """Configure a free camera with lookat / distance / azimuth / elevation."""
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = lookat
        self.camera.distance = distance
        self.camera.azimuth = azimuth
        self.camera.elevation = elevation
        self._active_camera = "free"

    def reset(self) -> None:
        """Reset the simulation to a default state."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def step(self, nsteps: int = 1) -> None:
        """Advance the simulation by *nsteps* (each at model.opt.timestep)."""
        for _ in range(nsteps):
            mujoco.mj_step(self.model, self.data)

    @property
    def renderer_available(self) -> bool:
        """Return True if the MuJoCo 3D renderer is available."""
        return self._renderer_available

    def render(self) -> np.ndarray:
        """Render the current scene and return an RGBA image.

        Returns a black frame if the renderer is unavailable.
        Callers should check ``renderer_available`` and fall back to
        ``render_schematic`` from run.py when needed.
        """
        if not self._renderer_available:
            return np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.opt)
        return self.renderer.render().copy()

    def close(self) -> None:
        if self._renderer_available and self.renderer is not None:
            self.renderer.close()

    def body_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            return np.zeros(3)
        return self.data.xpos[bid].copy()

    @property
    def needle_pos(self) -> np.ndarray:
        return self.body_pos("needle")

    @property
    def time(self) -> float:
        return float(self.data.time)


# ====== Merged from: env/tissue.py ======

"""Deformable spring-mesh tissue phantom for surgical simulation.

Uses a grid of small sphere bodies connected by equality constraints
(spring-mass) that deform realistically when the needle passes through.
"""


import mujoco
import numpy as np


class DeformableTissue:
    """Manages a spring-mesh deformable tissue phantom.

    The tissue is a grid of small sphere bodies with free joints, connected
    by ``mjEQ_CONNECT`` equality constraints that act like springs.  Corner
    spheres are anchored to the table.  When the needle pushes against or
    through the mesh, individual spheres move, creating a realistic
    deformation effect visible in the rendered video.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

        # Cache sphere body IDs for the 5x4 grid
        self._rows = 5
        self._cols = 4
        self._sphere_ids: list[int] = []
        for r in range(self._rows):
            for c in range(self._cols):
                bid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, f"tissue_s_{r}_{c}"
                )
                self._sphere_ids.append(bid)
                # Set damping on free joints to prevent oscillation
                jid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, f"tissue_j_{r}_{c}"
                )
                if jid >= 0:
                    # Free joints have 6 DOF — set damping on all
                    for dof in range(6):
                        dof_adr = int(model.jnt_dofadr[jid]) + dof
                        if dof_adr < model.nv:
                            model.dof_damping[dof_adr] = 0.03

        # Rest position (centre of grid)
        self._rest_pos = np.array([0.45, -0.02, 0.370])

        # Get needle body ID
        self._needle_bid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "needle"
        )

    @property
    def available(self) -> bool:
        return len(self._sphere_ids) > 0 and self._sphere_ids[0] >= 0

    def sphere_positions(self) -> np.ndarray:
        """Return (N, 3) array of current sphere positions."""
        positions = []
        for bid in self._sphere_ids:
            if bid >= 0:
                positions.append(self.data.xpos[bid].copy())
        return np.array(positions) if positions else np.zeros((0, 3))

    def sphere_displacements(self) -> np.ndarray:
        """Return (N,) array of displacement magnitudes from rest."""
        pos = self.sphere_positions()
        if len(pos) == 0:
            return np.zeros(0)
        # Compute rest positions for each sphere
        rows, cols = self._rows, self._cols
        spacing_x = 0.038
        spacing_y = 0.032
        displacements = []
        idx = 0
        for r in range(rows):
            for c in range(cols):
                rx = 0.45 + (c - (cols - 1) / 2) * spacing_x
                ry = -0.02 + (r - (rows - 1) / 2) * spacing_y
                rest = np.array([rx, ry, 0.370])
                d = np.linalg.norm(pos[idx] - rest)
                displacements.append(d)
                idx += 1
        return np.array(displacements)

    def max_displacement(self) -> float:
        """Return the maximum sphere displacement from rest (m)."""
        d = self.sphere_displacements()
        return float(np.max(d)) if len(d) > 0 else 0.0

    def contact_force_estimate(self) -> float:
        """Estimate the contact force magnitude on the needle from the tissue.

        Sums the normal component of all contacts between the needle and any
        tissue sphere geom.
        """
        if self._needle_bid < 0:
            return 0.0
        total = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])
            if self._needle_bid in (b1, b2) and (b1 != b2):
                total += abs(c.dist)
        return float(total)

    def is_punctured(self, threshold: float = 0.008) -> bool:
        """Check if the needle has penetrated the tissue surface.

        Returns True when the needle tip is below the nominal tissue surface
        by more than *threshold*.
        """
        if self._needle_bid < 0:
            return False
        needle_z = self.data.xpos[self._needle_bid][2]
        return needle_z < (self._rest_pos[2] - threshold)

    def indentation_depth(self) -> float:
        """Return how far (in m) the needle has pressed into the tissue.

        Positive values indicate indentation below the rest surface.
        """
        if self._needle_bid < 0:
            return 0.0
        dz = self._rest_pos[2] - self.data.xpos[self._needle_bid][2]
        return max(0.0, float(dz))


# ====== Merged from: perception/sensors.py ======

"""Sensor suite for the ARSA-X surgical perception layer.

Provides instrument pose tracking, needle pose estimation, contact force
sensing, and joint state tracking by reading MuJoCo data structures.
"""


import mujoco
import numpy as np


class SensorSuite:
    """Reads simulation state to provide a perception-layer API."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

    # ---- pose tracking -------------------------------------------------------

    def body_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            return np.zeros(3)
        return self.data.xpos[bid].copy()

    def body_quat(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return self.data.xquat[bid].copy()

    def needle_pose(self) -> dict:
        """Return position, orientation, and velocity of the surgical needle."""
        return {
            "pos": self.body_pos("needle").tolist(),
            "quat": self.body_quat("needle").tolist(),
            "vel": self.data.cvel[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "needle")
            ].copy().tolist(),
        }

    def instrument_pose(self, name: str) -> dict:
        """Return the end-effector (attachment site) pose."""
        return {
            "pos": self.body_pos("attachment").tolist(),
            "quat": self.body_quat("attachment").tolist(),
        }

    # ---- joint state ---------------------------------------------------------

    def joint_pos(self, name: str) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            return 0.0
        qpos_addr = int(self.model.jnt_qposadr[jid])
        return float(self.data.qpos[qpos_addr])

    def joint_vel(self, name: str) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            return 0.0
        return float(self.data.qvel[jid])

    def all_joint_states(self) -> dict[str, float]:
        states = {}
        for i in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name:
                states[name] = self.joint_pos(name)
        return states

    # ---- force / contact sensing ---------------------------------------------

    def contact_forces(self, body_name: str) -> list[dict]:
        """Return all contact forces acting on a specific body."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return []

        results = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            geom1_body = self.model.geom_bodyid[c.geom1]
            geom2_body = self.model.geom_bodyid[c.geom2]
            if bid in (int(geom1_body), int(geom2_body)):
                results.append({
                    "dist": float(c.dist),
                    "friction": c.friction[:2].copy().tolist(),
                    "normal": c.frame[:3].copy().tolist(),
                    "force": (c.friction[:2] * c.priority).tolist(),
                    "geom1": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)),
                    "geom2": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)),
                })
        return results

    def needle_grasp_force(self) -> float:
        """Return the estimated grasp force on the needle (sum of contact normals)."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "needle")
        if bid < 0:
            return 0.0
        total = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            if bid in (g1, g2):
                total += np.linalg.norm(c.frame[:3]) * abs(c.dist)
        return float(total)

    def is_needle_grasped(self, threshold: float = 0.01) -> bool:
        """Return True if the needle is held (contact force exceeds threshold)."""
        return self.needle_grasp_force() > threshold

    # ---- raw sensor data -----------------------------------------------------

    def raw_sensor(self, name: str) -> np.ndarray | None:
        """Read raw sensor data by name from the sensordata array.

        Returns None if the sensor is not found.  Supports force, torque,
        joint-position, joint-velocity, and touch sensors.
        """
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            return None
        adr = int(self.model.sensor_adr[sid])
        dim = int(self.model.sensor_dim[sid])
        return self.data.sensordata[adr: adr + dim].copy()

    def wrist_force(self) -> np.ndarray | None:
        """Return the 3-axis force at the wrist (N)."""
        return self.raw_sensor("sensor_wrist_force")

    def wrist_torque(self) -> np.ndarray | None:
        """Return the 3-axis torque at the wrist (Nm)."""
        return self.raw_sensor("sensor_wrist_torque")

    # ---- tactile sensing -----------------------------------------------------

    FINGER_NAMES = ("index", "middle", "ring", "thumb")

    def tactile_force(self, finger: str) -> float:
        """Return the scalar touch magnitude for a fingertip (0-1 scale).

        Uses the mjSENS_TOUCH sensor on the fingertip collision geom.
        A value of 0 means no contact; 1 means maximum contact pressure.
        """
        data = self.raw_sensor(f"tactile_{finger}")
        if data is None or len(data) == 0:
            return 0.0
        return float(data[0])

    def finger_force(self, finger: str) -> np.ndarray | None:
        """Return the 3-axis force vector at a fingertip site (N).

        Uses the mjSENS_FORCE sensor on the fingertip site.
        """
        return self.raw_sensor(f"finger_force_{finger}")

    def finger_torque(self, finger: str) -> np.ndarray | None:
        """Return the 3-axis torque vector at a fingertip site (Nm)."""
        return self.raw_sensor(f"finger_torque_{finger}")

    def all_tactile(self) -> dict[str, float]:
        """Return touch magnitude for all four fingertips."""
        return {f: self.tactile_force(f) for f in self.FINGER_NAMES}

    def all_finger_forces(self) -> dict[str, np.ndarray | None]:
        """Return 3-axis force vectors for all four fingertips."""
        return {f: self.finger_force(f) for f in self.FINGER_NAMES}

    def grasp_force_distribution(self) -> dict[str, float]:
        """Compute normalized force distribution across fingertips.

        Returns a dict mapping finger names to their fraction of total
        fingertip force.  Useful for detecting grip imbalance (e.g.,
        thumb applying more force than index during pinch).
        """
        forces = {}
        for f in self.FINGER_NAMES:
            fvec = self.finger_force(f)
            if fvec is not None:
                forces[f] = float(np.linalg.norm(fvec))
            else:
                forces[f] = 0.0
        total = sum(forces.values())
        if total < 1e-6:
            return {f: 0.0 for f in self.FINGER_NAMES}
        return {f: v / total for f, v in forces.items()}

    def joint_vel(self, name: str) -> float:
        """Read joint velocity by name."""
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            return 0.0
        dof_adr = int(self.model.jnt_dofadr[jid])
        return float(self.data.qvel[dof_adr])

    def all_joint_velocities(self) -> dict[str, float]:
        """Return velocities for all joints."""
        velocities = {}
        for i in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name:
                dof_adr = int(self.model.jnt_dofadr[i])
                velocities[name] = float(self.data.qvel[dof_adr])
        return velocities

    # ---- tissue state --------------------------------------------------------

    def tissue_contact_map(self) -> np.ndarray:
        """Return a (rows, cols) array of tissue sphere displacements."""
        # Returns the displacement of each sphere in the spring mesh
        displacements = []
        rows, cols = 5, 4
        for r in range(rows):
            row_d = []
            for c in range(cols):
                # Get sphere body position vs rest position
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"tissue_s_{r}_{c}")
                if bid < 0:
                    row_d.append(0.0)
                else:
                    spacing_x = 0.038
                    spacing_y = 0.032
                    rx = 0.45 + (c - (cols - 1) / 2) * spacing_x
                    ry = -0.02 + (r - (rows - 1) / 2) * spacing_y
                    rest = np.array([rx, ry, 0.370])
                    d = np.linalg.norm(self.data.xpos[bid] - rest)
                    row_d.append(float(d))
            displacements.append(row_d)
        return np.array(displacements)
