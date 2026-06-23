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


# --- free graspable part + the socket fixture it sits in (grasp / extract / lift / slip) -
# The part is a free rigid body (no actuator) standing in a socket whose walls constrain it
# laterally. The hand grips the exposed top and EXTRACTS it straight up — an industrial
# part-from-fixture pick. The walls/floor collide only with the part, so fingers reach in freely.
OBJ_XY = (0.052, 0.0)                     # socket centre in the finger closure zone
SOCKET_FLOOR_TOP = 0.030                   # the part rests on this; top then protrudes for the grip
SOCKET_RIM_Z = 0.056                       # socket wall top — part protrudes above this

SHAPES = {                               # half-extents / radii (metres); cartridge = standing cylinder
    "cartridge": dict(geom=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(0.012, 0.030, 0.0), half_h=0.030),
    "cube":      dict(geom=mujoco.mjtGeom.mjGEOM_BOX,      size=(0.013, 0.013, 0.030), half_h=0.030),
    "sphere":    dict(geom=mujoco.mjtGeom.mjGEOM_SPHERE,   size=(0.026, 0.0, 0.0),     half_h=0.026),
    "knob":      dict(geom=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(0.011, 0.030, 0.0),   half_h=0.030),
    "capnut":    dict(geom=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(0.011, 0.030, 0.0),   half_h=0.030),
}


def add_object(spec, name="obj", shape="cartridge", xy=OBJ_XY, cz=None, mass=0.030,
               fric=1.5, rgba=(0.20, 0.55, 0.85, 1.0)):
    """A FREE rigid part (free joint, no actuator) the hand grips and lifts out of the socket.
    It moves only under real contact — never a written qpos, never an applied force after reset.
    `mass`/`fric` are randomizable so the friction-cone margin (mu*fn vs weight) genuinely varies."""
    sh = SHAPES[shape]
    if cz is None:
        cz = SOCKET_FLOOR_TOP + sh["half_h"]   # rest on the socket floor, top protruding above the rim
    wb = spec.worldbody
    body = wb.add_body()
    body.name = f"{name}_body"
    body.pos = np.array([xy[0], xy[1], cz], float)
    fj = body.add_joint()
    fj.name = f"{name}_free"                  # NOTE: a free joint, not "_j" -> never actuated
    fj.type = mujoco.mjtJoint.mjJNT_FREE
    g = body.add_geom()
    g.name = f"{name}_g"
    g.type = sh["geom"]
    g.size = np.array(sh["size"])
    g.rgba = np.array(rgba, float)
    g.friction = np.array([fric, 0.05, 0.002])
    g.condim = 4
    g.solref = np.array([0.012, 1.0])
    g.mass = mass
    if shape in ("knob", "capnut"):           # cap the fingers hook UNDER (lift form-closure)
        cap_z = sh["half_h"] + 0.005
        cap = body.add_geom()
        cap.name = f"{name}_cap_g"
        cap.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        cap.size = np.array([0.021, 0.005, 0.0])
        cap.pos = np.array([0.0, 0.0, cap_z])                  # sits on top of the stem
        cap.rgba = np.array([rgba[0]*0.7, rgba[1]*0.7, rgba[2]*0.9, 1.0])
        cap.friction = np.array([fric, 0.05, 0.002])
        cap.condim = 4
        cap.solref = np.array([0.012, 1.0])
        cap.mass = mass * 0.5
    if shape == "capnut":                     # + radial FINS the fingers butt against (twist key)
        cap_z = sh["half_h"] + 0.005
        for k, ang in enumerate((0.0, np.pi/2, np.pi, 3*np.pi/2)):
            fin = body.add_geom()
            fin.name = f"{name}_fin{k}_g"
            fin.type = mujoco.mjtGeom.mjGEOM_BOX
            fin.size = np.array([0.018, 0.0035, 0.010])        # a radial wing at the grip height
            fin.pos = np.array([0.024*np.cos(ang), 0.024*np.sin(ang), cap_z])
            fin.quat = np.array([np.cos(ang/2), 0.0, 0.0, np.sin(ang/2)])   # yaw the wing to its spoke
            fin.rgba = np.array([rgba[0]*0.55, rgba[1]*0.55, rgba[2]*0.8, 1.0])
            fin.friction = np.array([fric, 0.05, 0.002])
            fin.condim = 4
            fin.solref = np.array([0.012, 1.0])
            fin.mass = mass * 0.05
    return {"body": f"{name}_body", "geom": f"{name}_g", "joint": f"{name}_free",
            "shape": shape, "mass": mass, "fric": fric, "rest_z": cz, "half_h": sh["half_h"]}


def add_socket(spec, name="socket", xy=OBJ_XY, floor_top=SOCKET_FLOOR_TOP,
               rim_z=SOCKET_RIM_Z, inner=0.017, wall=0.005):
    """A 4-wall + floor fixture the part stands in. Constrains the part laterally so the
    approaching fingers cannot knock it away; lifting clears the rim. Collides ONLY with the
    part (not the hand), so the fingers reach into the socket mouth freely."""
    wb = spec.worldbody
    cx, cy = xy
    off = inner + wall
    # floor the part rests on (top at floor_top)
    fl = wb.add_geom()
    fl.name = f"{name}_floor_g"
    fl.type = mujoco.mjtGeom.mjGEOM_BOX
    fl.size = np.array([inner + wall, inner + wall, floor_top / 2.0])
    fl.pos = np.array([cx, cy, floor_top / 2.0])
    fl.rgba = np.array([0.26, 0.28, 0.32, 1.0])
    fl.friction = np.array([0.9, 0.05, 0.002])
    fl.condim = 3
    wall_half = (rim_z - floor_top) / 2.0
    wall_cz = (rim_z + floor_top) / 2.0
    walls = [(("x", +off), (wall, inner + wall)), (("x", -off), (wall, inner + wall)),
             (("y", +off), (inner + wall, wall)), (("y", -off), (inner + wall, wall))]
    for i, ((ax, d), (sx, sy)) in enumerate(walls):
        g = wb.add_geom()
        g.name = f"{name}_w{i}_g"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = np.array([sx, sy, wall_half])
        g.pos = np.array([cx + (d if ax == "x" else 0.0), cy + (d if ax == "y" else 0.0), wall_cz])
        g.rgba = np.array([0.34, 0.30, 0.24, 1.0])
        g.friction = np.array([0.9, 0.05, 0.002])
        g.condim = 3
    return {"floor": f"{name}_floor_g", "rim_z": rim_z, "inner": inner, "floor_top": floor_top}


def add_catch_floor(spec, z=0.0):
    """A wide catch surface (collides only with the part) so a dropped part lands on the bench
    instead of running off to -infinity — also makes the open-loop drop visible in the demo."""
    g = spec.worldbody.add_geom()
    g.name = "catchfloor_g"
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = np.array([0.20, 0.16, 0.004])
    g.pos = np.array([0.06, 0.0, z - 0.004])
    g.rgba = np.array([0.10, 0.11, 0.13, 1.0])
    g.friction = np.array([0.9, 0.05, 0.002])
    g.condim = 3
    return {"geom": "catchfloor_g"}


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
def add_sensors(spec, want_dial=True, want_pad=False, want_object=False):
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
    # declared object pose encoder (framepos) — an independent path to the lift height that
    # must AGREE with the free-joint qpos read used by control (grasp sensor-consistency)
    if want_object:
        s = spec.add_sensor()
        s.name = "obj_pos"
        s.type = mujoco.mjtSensor.mjSENS_FRAMEPOS
        s.objtype = mujoco.mjtObj.mjOBJ_GEOM     # stem geom sits at the body origin -> framepos == qpos
        s.objname = "obj_g"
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
        elif nm.startswith("obj_"):
            ct, ca = 4, 9                              # graspable part (stem + optional cap): hand(1)+fixtures(8)
        elif nm.startswith("socket_") or nm == "catchfloor_g":
            ct, ca = 8, 4                              # fixture/floor: collides the part only
        else:
            ct, ca = 1, 6                              # hand: collides instruments(2)+graspables(4), not itself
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


def make_grasp_scene(shape="sphere", obj_kwargs=None, frame=True):
    """Build & compile a free-object grasp scene: a wrist-mounted hand + a pedestal + a free
    rigid object. Returns (model, data, info). The object carries NO actuator; it can only be
    moved by fingertip contact, and the wrist (lift+roll) is the only way to raise it."""
    spec = _base_spec()
    if frame:
        _add_bench_frame(spec)
    H.add_hand(spec, wrist=True)
    info = {}
    ok = dict(obj_kwargs or {})
    ok.setdefault("shape", shape)
    info["socket"] = add_socket(spec)
    info["catch"] = add_catch_floor(spec)
    info["object"] = add_object(spec, **ok)
    H.add_finger_actuators(spec)
    H.add_wrist_actuators(spec)
    add_sensors(spec, want_dial=False, want_pad=False, want_object=True)
    model = spec.compile()
    _assign_groups(model)
    H.tune_finger_dofs(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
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
