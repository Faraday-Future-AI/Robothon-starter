"""The Astralabe calibration bench: assemble the hand + instruments into a compiled model.

Instruments (each built only when a task needs it, to keep the workspace uncluttered):
  - dial : an UN-actuated hinge cylinder (knurled vernier) — the hero. Turns only under
           fingertip friction; no actuator, no applied torque ever touches its DOF.
  - pad  : a fixed plate for force regulation / threshold seating.

Collision bitmasks keep finger<->finger collisions off while letting the right pairs touch:
  hand=(1,2)  instruments=(2,1)  decorative=(0,0)
"""
from __future__ import annotations
import numpy as np
import mujoco
from . import hand as H

DIAL_POS = (0.050, 0.0, 0.044)
DIAL_R = 0.026
DIAL_HALF_LEN = 0.020
PAD_POS = (0.052, 0.0, 0.066)


def _base_spec():
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.gravity = np.array([0.0, 0.0, -9.81])
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.headlight.diffuse = np.array([0.5, 0.5, 0.5])
    wb = spec.worldbody
    wb.add_light(pos=np.array([0.18, -0.18, 0.6]), dir=np.array([-0.18, 0.18, -1.0]),
                 diffuse=np.array([0.85, 0.85, 0.85]), specular=np.array([0.2, 0.2, 0.2]))
    wb.add_light(pos=np.array([-0.2, 0.2, 0.5]), dir=np.array([0.2, -0.2, -1.0]),
                 diffuse=np.array([0.35, 0.35, 0.4]))
    return spec


def _add_bench_frame(spec):
    """Static brass-and-steel console look (decorative; no collision)."""
    wb = spec.worldbody
    base = wb.add_geom()
    base.name = "frame_base"
    base.type = mujoco.mjtGeom.mjGEOM_BOX
    base.size = np.array([0.16, 0.13, 0.012])
    base.pos = np.array([0.06, 0.0, 0.010])
    base.rgba = np.array([0.16, 0.17, 0.20, 1])
    panel = wb.add_geom()
    panel.name = "frame_panel"
    panel.type = mujoco.mjtGeom.mjGEOM_BOX
    panel.size = np.array([0.006, 0.13, 0.07])
    panel.pos = np.array([-0.075, 0.0, 0.07])
    panel.rgba = np.array([0.22, 0.20, 0.16, 1])


def add_dial(spec, name="dial", pos=DIAL_POS, r=DIAL_R, half_len=DIAL_HALF_LEN,
             spring=0.0, slots=0, spoke=True, fric=3.5, mass=0.02):
    """Un-actuated hinge cylinder (axis +y). `slots` only annotates discrete target
    angles for the controller — it adds NO torque/geometry (kept honest & smooth)."""
    wb = spec.worldbody
    body = wb.add_body()
    body.name = f"{name}_body"
    body.pos = np.array(pos, float)
    j = body.add_joint()
    j.name = f"{name}_j"                            # NOTE: "dial"/"wheel" in name => never actuated
    j.type = mujoco.mjtJoint.mjJNT_HINGE
    j.axis = np.array([0.0, 1.0, 0.0])
    g = body.add_geom()
    g.name = f"{name}_g"
    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.size = np.array([r, half_len, 0.0])
    g.quat = np.array([0.70710678, 0.70710678, 0.0, 0.0])   # cylinder axis z -> y
    g.rgba = np.array([0.72, 0.58, 0.30, 1])
    g.friction = np.array([fric, 0.10, 0.004])     # knurled rim = high slide friction (randomizable)
    g.condim = 4
    g.solref = np.array([0.01, 1.0])
    g.mass = mass
    if spoke:                                       # visual index mark (no collision)
        sp = body.add_geom()
        sp.name = f"{name}_spoke"
        sp.type = mujoco.mjtGeom.mjGEOM_BOX
        sp.size = np.array([0.004, half_len + 0.001, r * 0.92])
        sp.rgba = np.array([0.95, 0.45, 0.18, 1])
        sp.contype = 0
        sp.conaffinity = 0
    return {"joint": f"{name}_j", "geom": f"{name}_g", "slots": slots, "spring": spring}


def add_pad(spec, name="pad", pos=PAD_POS, fric=2.0):
    """Fixed plate the fingertips press against (force-threshold seating)."""
    wb = spec.worldbody
    g = wb.add_geom()
    g.name = f"{name}_g"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = np.array([0.020, 0.030, 0.006])
    g.pos = np.array(pos, float)
    g.rgba = np.array([0.40, 0.46, 0.55, 1])
    g.friction = np.array([fric, 0.06, 0.003])
    g.condim = 4
    g.solref = np.array([0.012, 1.0])
    return {"geom": f"{name}_g"}


# --- declared MuJoCo sensors -----------------------------------------------------------
def add_sensors(spec, want_dial=True, want_pad=False):
    """Declare real MJCF <sensor> elements — the on-device measurement suite.

    These are genuine MuJoCo sensors (read from data.sensordata), independent of the manual
    mj_contactForce path used by control. The two paths AGREE (audit check 7), which is what
    makes the numbers cross-checkable rather than self-reported:

      - fingertip `touch`     -> fingertip tactile pad (normal contact force in the tip zone)
      - dial `jointpos/vel`   -> the rotary encoder on the un-actuated dial shaft
      - finger `jointpos`     -> per-joint proprioception (servo encoders)
    """
    # 5 fingertip tactile pads (touch sensors over the fingertip sites)
    for f in H.FINGERS + ["thumb"]:
        s = spec.add_sensor()
        s.name = f"{f}_touch"
        s.type = mujoco.mjtSensor.mjSENS_TOUCH
        s.objtype = mujoco.mjtObj.mjOBJ_SITE
        s.objname = f"{f}_tip"
    # rotary encoder on the un-actuated dial (position + velocity)
    if want_dial:
        for nm, st in (("dial_encoder_pos", mujoco.mjtSensor.mjSENS_JOINTPOS),
                       ("dial_encoder_vel", mujoco.mjtSensor.mjSENS_JOINTVEL)):
            s = spec.add_sensor()
            s.name = nm
            s.type = st
            s.objtype = mujoco.mjtObj.mjOBJ_JOINT
            s.objname = "dial_j"
    # per-joint proprioception on every actuated finger DOF (servo encoders)
    for jt in list(spec.joints):
        if jt.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        if not (jt.name.endswith("_j") and "dial" not in jt.name and "wheel" not in jt.name):
            continue
        s = spec.add_sensor()
        s.name = jt.name + "_pos"
        s.type = mujoco.mjtSensor.mjSENS_JOINTPOS
        s.objtype = mujoco.mjtObj.mjOBJ_JOINT
        s.objname = jt.name


# --- collision-group assignment --------------------------------------------------------
def _assign_groups(model):
    for g in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith("frame_") or nm.endswith("_spoke"):
            ct, ca = 0, 0                              # decorative
        elif nm in ("dial_g", "pad_g"):
            ct, ca = 2, 1                              # instrument: collides hand only
        else:
            ct, ca = 1, 2                              # hand: collides instruments, not itself
        model.geom_contype[g] = ct
        model.geom_conaffinity[g] = ca


def make_scene(want_dial=True, want_pad=False, frame=True, dial_kwargs=None, pad_kwargs=None):
    """Build & compile a scene. Returns (model, data, info) where info maps instrument
    handles. The hand is always present; instruments are opt-in per task. dial_kwargs /
    pad_kwargs let a robustness sweep randomize friction/mass."""
    spec = _base_spec()
    if frame:
        _add_bench_frame(spec)
    H.add_hand(spec)
    info = {}
    if want_dial:
        info["dial"] = add_dial(spec, **(dial_kwargs or {}))
    if want_pad:
        info["pad"] = add_pad(spec, **(pad_kwargs or {}))
    H.add_finger_actuators(spec)
    add_sensors(spec, want_dial=want_dial, want_pad=want_pad)
    model = spec.compile()
    _assign_groups(model)
    H.tune_finger_dofs(model)
    if want_dial:                                      # dial DOF: light, free, un-actuated
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, info["dial"]["joint"])
        dof = model.jnt_dofadr[jid]
        model.dof_damping[dof] = 0.002
        model.dof_frictionloss[dof] = 0.0005
        if info["dial"].get("spring", 0.0) > 0:
            model.jnt_stiffness[jid] = info["dial"]["spring"]
    data = mujoco.MjData(model)
    return model, data, info


def export_model_xml(path, want_dial=True, want_pad=True):
    """Save the compiled scene to MJCF XML (a tangible, inspectable asset for sim-to-real)."""
    spec = _base_spec()
    _add_bench_frame(spec)
    H.add_hand(spec)
    if want_dial:
        add_dial(spec)
    if want_pad:
        add_pad(spec)
    H.add_finger_actuators(spec)
    add_sensors(spec, want_dial=want_dial, want_pad=want_pad)
    spec.compile()
    xml = spec.to_xml()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return path
