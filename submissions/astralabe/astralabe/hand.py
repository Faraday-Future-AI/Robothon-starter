"""Custom 15-DOF five-finger hand, built from MuJoCo primitives (no external mesh).

The palm is fixed to the world (a bench-mounted hand). Four fingers (index..pinky) plus
an opposed thumb. Each finger = 3 hinge-jointed phalanges (proximal/middle/distal) that
curl about +y; the thumb adds an opposition hinge about +z. 15 actuated DOF.

Stability (critical for near-massless phalanges): position servos use a modest gain, all
joints are range-limited, and every finger DOF gets reflected motor inertia (armature) +
damping added post-compile — without this the servo diverges (qpos spins, QACC NaN).
"""
from __future__ import annotations
import numpy as np
import mujoco

# --- geometry (metres) -----------------------------------------------------------------
FINGERS = ["index", "middle", "ring", "pinky"]
FINGER_Y = {"index": 0.030, "middle": 0.010, "ring": -0.010, "pinky": -0.030}
FINGER_LEN = {
    "index": (0.040, 0.026, 0.020),
    "middle": (0.044, 0.030, 0.022),
    "ring": (0.040, 0.028, 0.021),
    "pinky": (0.032, 0.022, 0.018),
}
PHAL = ("prox", "mid", "dist")
PALM_Z = 0.12                      # palm height above bench origin
SKIN = np.array([0.86, 0.80, 0.74, 1.0])
GRIP_FRICTION = np.array([2.2, 0.06, 0.003])

# servo + DOF dynamics (de-risked values)
KP, KV = 1.1, 0.16
ARMATURE = 0.004
DOF_DAMPING = 0.06


def _add_finger(palm, name, root_pos, lengths, radius=0.008):
    """Append a 3-phalanx finger to the palm body; returns nothing (mutates spec)."""
    parent = palm
    pos = np.array(root_pos, float)
    for k, L in enumerate(lengths):
        b = parent.add_body()
        b.name = f"{name}_{PHAL[k]}"
        b.pos = pos
        j = b.add_joint()
        j.name = f"{name}_{PHAL[k]}_j"
        j.type = mujoco.mjtJoint.mjJNT_HINGE
        j.axis = np.array([0.0, 1.0, 0.0])                     # curl about +y (fingertip arcs +x -> -z)
        j.range = np.array([-0.20, 1.65]) if k == 0 else np.array([0.0, 1.75])
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        g = b.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.fromto = np.array([0, 0, 0, L, 0, 0])
        g.size = np.array([radius, 0, 0])
        g.rgba = SKIN
        g.friction = GRIP_FRICTION
        g.condim = 4
        if k == len(lengths) - 1:                              # fingertip site = touch-sensor zone
            s = b.add_site()
            s.name = f"{name}_tip"
            s.pos = np.array([L * 0.5, 0, 0])                  # centred on the distal pad
            s.size = np.array([L * 0.5 + radius * 1.4, 0, 0])  # sphere enclosing the fingertip
            s.type = mujoco.mjtGeom.mjGEOM_SPHERE
            s.rgba = np.array([1, 0.3, 0.3, 0.0])
        parent = b
        pos = np.array([L, 0, 0])


# wrist carriage (only added for free-object grasp scenes): a 2-DOF bench mount that lets
# the otherwise-fixed palm raise a grasped object (lift) and roll it about the approach axis
# (in-hand reorientation). Position-servoed like the fingers; NEVER touches a task DOF.
WRIST_LIFT_RANGE = (0.0, 0.12)            # metres of vertical travel
WRIST_ROLL_RANGE = (-1.3, 1.3)           # radians about +x (approach axis)
WRIST_YAW_RANGE = (-3.8, 3.8)            # radians about +z THROUGH the part axis -> in-place cap-twist (>200 deg)
WRIST_YAW_ANCHOR_X = 0.052               # the grasp/socket x (bench.OBJ_XY[0]) -> yaw axis runs through the part
WRIST_KP, WRIST_KV = 700.0, 45.0         # stiff: holds its commanded pose against finger-curl reaction + a lifted load
WRIST_YAW_KP, WRIST_YAW_KV = 80.0, 6.0   # authority to carry the gripped part around (fins key the rotation)
WRIST_CARRIAGE_MASS = 0.5                 # inertia so the stiff servo is stable and steady


def add_hand(spec, palm_pos=(0.0, 0.0, PALM_Z), wrist=False):
    """Add the palm + 5 fingers to `spec.worldbody`. Returns the palm body.

    `wrist=False` (default) welds the palm to the world — byte-identical to the original
    bench-mounted hand used by the force/dial tasks. `wrist=True` inserts a 2-DOF carriage
    (vertical lift + roll) between world and palm so the hand can grasp, lift and reorient a
    free object. The carriage joints are position-servoed (add_wrist_actuators), not task DOFs.
    """
    wb = spec.worldbody
    if wrist:
        car = wb.add_body()
        car.name = "wrist_carriage"
        car.pos = np.array(palm_pos, float)
        jl = car.add_joint()
        jl.name = "wrist_lift"
        jl.type = mujoco.mjtJoint.mjJNT_SLIDE
        jl.axis = np.array([0.0, 0.0, 1.0])
        jl.range = np.array(WRIST_LIFT_RANGE)
        jl.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        jr = car.add_joint()
        jr.name = "wrist_roll"
        jr.type = mujoco.mjtJoint.mjJNT_HINGE
        jr.axis = np.array([1.0, 0.0, 0.0])
        jr.range = np.array(WRIST_ROLL_RANGE)
        jr.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        jy = car.add_joint()                      # yaw about +z, anchored ON the part axis -> spins it in place
        jy.name = "wrist_yaw"
        jy.type = mujoco.mjtJoint.mjJNT_HINGE
        jy.axis = np.array([0.0, 0.0, 1.0])
        jy.pos = np.array([WRIST_YAW_ANCHOR_X, 0.0, 0.0])
        jy.range = np.array(WRIST_YAW_RANGE)
        jy.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        cg = car.add_geom()                       # inertial puck (no collision) -> stable wrist servo
        cg.name = "wrist_carriage_g"
        cg.type = mujoco.mjtGeom.mjGEOM_BOX
        cg.size = np.array([0.018, 0.018, 0.010])
        cg.pos = np.array([-0.02, 0.0, 0.0])
        cg.rgba = np.array([0.30, 0.30, 0.34, 1.0])
        cg.mass = WRIST_CARRIAGE_MASS
        cg.contype = 0
        cg.conaffinity = 0
        palm = car.add_body()
        palm.pos = np.array([0.0, 0.0, 0.0])     # palm rides at the carriage origin
    else:
        palm = wb.add_body()
        palm.pos = np.array(palm_pos, float)
    palm.name = "palm"
    pg = palm.add_geom()
    pg.name = "palm_g"
    pg.type = mujoco.mjtGeom.mjGEOM_BOX
    pg.size = np.array([0.026, 0.042, 0.012])
    pg.rgba = np.array([0.80, 0.74, 0.68, 1])
    pg.friction = GRIP_FRICTION
    pg.condim = 4
    for f in FINGERS:
        _add_finger(palm, f, [0.026, FINGER_Y[f], 0.006], FINGER_LEN[f])
    # thumb: yawed ~90deg so it opposes the fingers; opposition hinge + 2 flex phalanges
    th = palm.add_body()
    th.name = "thumb_base"
    th.pos = np.array([0.0, 0.044, -0.004])
    th.quat = np.array([0.7071, 0.0, 0.0, 0.7071])
    tj = th.add_joint()
    tj.name = "thumb_opp_j"
    tj.type = mujoco.mjtJoint.mjJNT_HINGE
    tj.axis = np.array([0.0, 0.0, 1.0])
    tj.range = np.array([-0.4, 1.2])
    tj.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    tg = th.add_geom()
    tg.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    tg.fromto = np.array([0, 0, 0, 0.030, 0, 0])
    tg.size = np.array([0.010, 0, 0])
    tg.rgba = SKIN
    tg.friction = GRIP_FRICTION
    tg.condim = 4
    parent = th
    pos = np.array([0.030, 0, 0])
    for k, L in enumerate((0.028, 0.022)):
        b = parent.add_body()
        b.name = f"thumb_{PHAL[k]}"
        b.pos = pos
        j = b.add_joint()
        j.name = f"thumb_{PHAL[k]}_j"
        j.type = mujoco.mjtJoint.mjJNT_HINGE
        j.axis = np.array([0.0, 1.0, 0.0])
        j.range = np.array([-0.2, 1.6])
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        g = b.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.fromto = np.array([0, 0, 0, L, 0, 0])
        g.size = np.array([0.0095, 0, 0])
        g.rgba = SKIN
        g.friction = GRIP_FRICTION
        g.condim = 4
        if k == 1:
            s = b.add_site()
            s.name = "thumb_tip"
            s.pos = np.array([L * 0.5, 0, 0])                  # centred on the distal pad
            s.size = np.array([L * 0.5 + 0.012, 0, 0])         # sphere enclosing the thumb tip
            s.type = mujoco.mjtGeom.mjGEOM_SPHERE
            s.rgba = np.array([1, 0.3, 0.3, 0.0])
        parent = b
        pos = np.array([L, 0, 0])
    return palm


def add_wrist_actuators(spec):
    """Position servos for the wrist carriage (lift slide + roll + yaw), if present. These
    drive the MOUNT, never a task DOF; the grasped object stays un-actuated. The yaw servo is
    softer (it twists a gripped part in place); lift/roll are stiff (they hold a load steady)."""
    specs = {"wrist_lift": (WRIST_LIFT_RANGE, WRIST_KP, WRIST_KV),
             "wrist_roll": (WRIST_ROLL_RANGE, WRIST_KP, WRIST_KV),
             "wrist_yaw":  (WRIST_YAW_RANGE, WRIST_YAW_KP, WRIST_YAW_KV)}
    for jt in list(spec.joints):
        if jt.name not in specs:
            continue
        rng, kp, kv = specs[jt.name]
        a = spec.add_actuator()
        a.name = jt.name + "_a"
        a.target = jt.name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm = np.array([kp] + [0.0] * 9)
        a.biasprm = np.array([0.0, -kp, -kv] + [0.0] * 7)
        a.ctrlrange = np.array(rng)
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE


def add_finger_actuators(spec):
    """Position servos on every finger/thumb hinge. NEVER on a task DOF (dial/wheel)."""
    for jt in list(spec.joints):
        if jt.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        if not (jt.name.endswith("_j") and ("dial" not in jt.name and "wheel" not in jt.name)):
            continue
        a = spec.add_actuator()
        a.name = jt.name + "_a"
        a.target = jt.name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm = np.array([KP] + [0.0] * 9)
        a.biasprm = np.array([0.0, -KP, -KV] + [0.0] * 7)
        a.ctrlrange = np.array(jt.range)
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE


WRIST_ARMATURE = 0.3
WRIST_DAMPING = 12.0


def tune_finger_dofs(model):
    """Post-compile: armature + damping on the FINGER DOFs so the servo is stable. Task DOFs
    (dial/wheel) and the free grasp object are left alone (they move only under contact); the
    wrist carriage gets its own heavier armature/damping so it holds a lifted load steadily."""
    for jid in range(model.njnt):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if nm in ("wrist_lift", "wrist_roll", "wrist_yaw"):        # mount: heavier, separate tune
            dof = model.jnt_dofadr[jid]
            model.dof_armature[dof] = WRIST_ARMATURE
            model.dof_damping[dof] = WRIST_DAMPING
            continue
        if not (nm.endswith("_j") and "dial" not in nm and "wheel" not in nm):
            continue                                               # skip dial/wheel + object free joint
        dof = model.jnt_dofadr[jid]
        model.dof_armature[dof] = ARMATURE
        model.dof_damping[dof] = DOF_DAMPING
