"""The DUET bench: two fixed-base arms + a shared hinge-constrained beam, compiled to a
MuJoCo model. The beam carries a return spring (stays near level so both pads keep contact)
and NO actuator — it moves only under the two arms' contact forces (+ optional external
disturbance). Friction/spring/load are parameterizable for domain randomization.
"""
from __future__ import annotations
import numpy as np
import mujoco

PIVOT_Z = 0.18
BEAM_HALF = 0.20
BEAM_TOP = PIVOT_Z + 0.012
ARM_DX = 0.30
PRESS_SIGN = {"L": +1.0, "R": -1.0}     # mirror arms press down with opposite shoulder sign
SIDES = ("L", "R")

# servo + DOF dynamics (de-risked)
KP, KV = 6.0, 0.6
ARM_ARMATURE, ARM_DAMP = 0.01, 0.2


def _add_arm(spec, name, sign, pad_fric=1.4):
    wb = spec.worldbody
    base = wb.add_body(); base.name = f"{name}_base"; base.pos = np.array([sign * ARM_DX, 0.0, 0.43])
    bg = base.add_geom(); bg.name = f"{name}_post"; bg.type = mujoco.mjtGeom.mjGEOM_BOX
    bg.size = np.array([0.018, 0.018, 0.020]); bg.rgba = np.array([0.22, 0.24, 0.28, 1])
    sh = base.add_body(); sh.name = f"{name}_upper"
    sj = sh.add_joint(); sj.name = f"{name}_shoulder"; sj.type = mujoco.mjtJoint.mjJNT_HINGE
    sj.axis = np.array([0.0, 1.0, 0.0]); sj.range = np.array([-1.6, 1.6])
    sj.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    L1 = 0.16
    sg = sh.add_geom(); sg.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    sg.fromto = np.array([0, 0, 0, -sign * L1 * 0.7, 0, -L1 * 0.7]); sg.size = np.array([0.012, 0, 0])
    sg.rgba = np.array([0.55, 0.60, 0.68, 1])
    fa = sh.add_body(); fa.name = f"{name}_fore"; fa.pos = np.array([-sign * L1 * 0.7, 0.0, -L1 * 0.7])
    ej = fa.add_joint(); ej.name = f"{name}_elbow"; ej.type = mujoco.mjtJoint.mjJNT_HINGE
    ej.axis = np.array([0.0, 1.0, 0.0]); ej.range = np.array([-1.8, 1.8])
    ej.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    L2 = 0.12
    fg = fa.add_geom(); fg.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    fg.fromto = np.array([0, 0, 0, -sign * L2 * 0.5, 0, -L2 * 0.9]); fg.size = np.array([0.011, 0, 0])
    fg.rgba = np.array([0.55, 0.60, 0.68, 1])
    pad = fa.add_body(); pad.name = f"{name}_pad"; pad.pos = np.array([-sign * L2 * 0.5, 0.0, -L2 * 0.9])
    pg = pad.add_geom(); pg.name = f"{name}_pad_g"; pg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    pg.size = np.array([0.014, 0, 0]); pg.rgba = np.array([0.85, 0.55, 0.30, 1])
    pg.friction = np.array([pad_fric, 0.05, 0.002]); pg.condim = 4; pg.solref = np.array([0.012, 1.0])
    s = pad.add_site(); s.name = f"{name}_tip"; s.pos = np.array([0, 0, 0]); s.size = np.array([0.022, 0, 0])
    return {"shoulder": f"{name}_shoulder", "elbow": f"{name}_elbow", "pad_g": f"{name}_pad_g"}


def add_sensors(spec):
    """Declare the on-device MJCF <sensor> suite (read from data.sensordata). These are a
    real, INDEPENDENT measurement path from the manual mj_contactForce reads used by control,
    and they AGREE with it (cooperation audit check 5) -> the numbers are cross-checkable:
      - per-arm `touch`      -> each robot's fingertip/pad tactile load cell
      - beam `jointpos/vel`  -> the shared-object encoder (un-actuated beam)
      - arm `jointpos`       -> per-joint proprioception (shoulder/elbow encoders)
    """
    for name in ("L", "R"):
        s = spec.add_sensor(); s.name = f"{name}_touch"; s.type = mujoco.mjtSensor.mjSENS_TOUCH
        s.objtype = mujoco.mjtObj.mjOBJ_SITE; s.objname = f"{name}_tip"
    for jn in ("L_shoulder", "L_elbow", "R_shoulder", "R_elbow"):
        s = spec.add_sensor(); s.name = jn + "_pos"; s.type = mujoco.mjtSensor.mjSENS_JOINTPOS
        s.objtype = mujoco.mjtObj.mjOBJ_JOINT; s.objname = jn
    for nm, st in (("beam_encoder_pos", mujoco.mjtSensor.mjSENS_JOINTPOS),
                   ("beam_encoder_vel", mujoco.mjtSensor.mjSENS_JOINTVEL)):
        s = spec.add_sensor(); s.name = nm; s.type = st
        s.objtype = mujoco.mjtObj.mjOBJ_JOINT; s.objname = "beam_j"


def make_scene(spring=12.0, beam_mass=0.25, pad_fric=1.4, frame=True):
    """Build & compile the DUET scene. Returns (model, data, info)."""
    spec, info = _build_spec(spring=spring, beam_mass=beam_mass, pad_fric=pad_fric, frame=frame)
    m = spec.compile()
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm == "beam_g":
            m.geom_contype[g] = 2; m.geom_conaffinity[g] = 1     # collides with pads only
        elif nm.endswith("_pad_g"):
            m.geom_contype[g] = 1; m.geom_conaffinity[g] = 2     # collides with beam only
        else:
            m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0     # decorative
    for jid in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        dof = m.jnt_dofadr[jid]
        if nm == "beam_j":
            m.jnt_stiffness[jid] = spring; m.dof_damping[dof] = 0.08
        else:
            m.dof_armature[dof] = ARM_ARMATURE; m.dof_damping[dof] = ARM_DAMP
    data = mujoco.MjData(m)
    return m, data, info


def _build_spec(spring=12.0, beam_mass=0.25, pad_fric=1.4, frame=True):
    """Build the scene spec (shared by make_scene's compile and the MJCF export)."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.gravity = np.array([0.0, 0.0, -9.81])
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.headlight.diffuse = np.array([0.5, 0.5, 0.5])
    wb = spec.worldbody
    wb.add_light(pos=np.array([0.0, -0.4, 0.8]), dir=np.array([0, 0.4, -1.0]),
                 diffuse=np.array([0.85, 0.85, 0.85]), specular=np.array([0.2, 0.2, 0.2]))
    if frame:
        base = wb.add_geom(); base.name = "frame_base"; base.type = mujoco.mjtGeom.mjGEOM_BOX
        base.size = np.array([0.42, 0.10, 0.008]); base.pos = np.array([0, 0, 0.008])
        base.rgba = np.array([0.15, 0.16, 0.19, 1])
    post = wb.add_geom(); post.name = "post"; post.type = mujoco.mjtGeom.mjGEOM_BOX
    post.size = np.array([0.02, 0.03, PIVOT_Z / 2]); post.pos = np.array([0, 0, PIVOT_Z / 2])
    post.rgba = np.array([0.18, 0.19, 0.22, 1])
    beam = wb.add_body(); beam.name = "beam"; beam.pos = np.array([0, 0, PIVOT_Z])
    bj = beam.add_joint(); bj.name = "beam_j"; bj.type = mujoco.mjtJoint.mjJNT_HINGE
    bj.axis = np.array([0, 1, 0]); bj.range = np.array([-0.35, 0.35]); bj.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    bg = beam.add_geom(); bg.name = "beam_g"; bg.type = mujoco.mjtGeom.mjGEOM_BOX
    bg.size = np.array([BEAM_HALF, 0.03, 0.012]); bg.rgba = np.array([0.72, 0.66, 0.42, 1])
    bg.friction = np.array([1.4, 0.05, 0.002]); bg.condim = 4; bg.mass = beam_mass
    bg.solref = np.array([0.01, 1.0])
    sp = beam.add_geom(); sp.name = "beam_mark"; sp.type = mujoco.mjtGeom.mjGEOM_BOX
    sp.size = np.array([0.006, 0.031, 0.02]); sp.pos = np.array([0, 0, 0.03])
    sp.rgba = np.array([0.95, 0.5, 0.2, 1]); sp.contype = 0; sp.conaffinity = 0
    info = {"L": _add_arm(spec, "L", -1.0, pad_fric), "R": _add_arm(spec, "R", +1.0, pad_fric)}
    for jt in list(spec.joints):
        if jt.name == "beam_j":
            continue
        a = spec.add_actuator(); a.name = jt.name + "_a"; a.target = jt.name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT; a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm = np.array([KP] + [0.0] * 9); a.biasprm = np.array([0.0, -KP, -KV] + [0.0] * 7)
        a.ctrlrange = np.array(jt.range); a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    add_sensors(spec)
    return spec, info


def export_model_xml(path, **kw):
    """Save the compiled bench to MJCF (a tangible asset for sim-to-real)."""
    spec, _ = _build_spec(**kw)
    spec.compile()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(spec.to_xml())
    return path
