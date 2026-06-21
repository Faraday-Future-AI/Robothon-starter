"""The AMAZING bench: a 3-DOF arm + a console of constrained controls, compiled to MuJoCo.

De-risked: stiff position servos (kp=300) so the arm tracks IK targets; controls are all
constrained (slide/hinge) so operation is reliable. Controls carry no actuator — the arm
moves them by contact. CONTROLS is the machine-readable console layout used by the tasks.
"""
from __future__ import annotations
import numpy as np
import mujoco

LINKS = [("shoulder", 0.16), ("elbow", 0.13), ("wrist", 0.07)]
ARM_JOINTS = [n for n, _ in LINKS]
HOME = (0.6, -1.0, -0.6)            # bent home pose (good IK seed)
KP, KV = 300.0, 18.0
ARMATURE, ARM_DAMP = 0.05, 3.0

# console layout: each control = type + position + operate parameters (in metres / N / deg)
# console layout: 2x3 button grid (well separated so each reads as a distinct control) + 2 sliders
CONTROLS = {
    "btn_purge":  {"kind": "button", "pos": (0.215, 0.0, 0.105), "press_force": 1.0},
    "btn_start":  {"kind": "button", "pos": (0.260, 0.0, 0.105), "press_force": 1.0},
    "btn_power":  {"kind": "button", "pos": (0.305, 0.0, 0.105), "press_force": 1.0},
    "btn_estop":  {"kind": "button", "pos": (0.215, 0.0, 0.172), "press_force": 1.0},
    "btn_run":    {"kind": "button", "pos": (0.260, 0.0, 0.172), "press_force": 1.0},
    "btn_arm":    {"kind": "button", "pos": (0.305, 0.0, 0.172), "press_force": 1.0},
    "sld_rate":   {"kind": "slider", "pos": (0.185, 0.0, 0.235), "travel": 0.10},
    "sld_level":  {"kind": "slider", "pos": (0.185, 0.0, 0.288), "travel": 0.10},
}
BTN_COLOR = {"btn_power": (0.3, 0.8, 0.4, 1), "btn_start": (0.4, 0.6, 0.9, 1), "btn_purge": (0.9, 0.8, 0.3, 1),
             "btn_arm": (0.8, 0.5, 0.85, 1), "btn_run": (0.45, 0.8, 0.8, 1), "btn_estop": (0.85, 0.25, 0.25, 1)}


def _add_button(wb, name, pos, color):
    b = wb.add_body(); b.name = name; b.pos = np.array(pos, float)
    j = b.add_joint(); j.name = name + "_j"; j.type = mujoco.mjtJoint.mjJNT_SLIDE; j.axis = np.array([0, 0, 1])
    j.range = np.array([-0.03, 0.0]); j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    g = b.add_geom(); g.name = name + "_g"; g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.size = np.array([0.018, 0.012, 0]); g.fromto = np.array([0, 0, 0, 0, 0, 0.012]); g.rgba = np.array(color)
    g.friction = np.array([1.2, 0.05, 0.002]); g.condim = 4; g.mass = 0.02; g.solref = np.array([0.02, 1.0])


def _add_slider(wb, name, pos, travel):
    # rail (decorative) + knob on a slide
    rail = wb.add_geom(); rail.name = name + "_rail"; rail.type = mujoco.mjtGeom.mjGEOM_BOX
    rail.size = np.array([travel / 2 + 0.02, 0.006, 0.006]); rail.pos = np.array([pos[0] + travel / 2, pos[1], pos[2] - 0.022])
    rail.rgba = np.array([0.25, 0.27, 0.3, 1]); rail.contype = 0; rail.conaffinity = 0
    b = wb.add_body(); b.name = name; b.pos = np.array(pos, float)
    j = b.add_joint(); j.name = name + "_j"; j.type = mujoco.mjtJoint.mjJNT_SLIDE; j.axis = np.array([1, 0, 0])
    j.range = np.array([0.0, travel]); j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    g = b.add_geom(); g.name = name + "_g"; g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = np.array([0.013, 0.016, 0.016]); g.rgba = np.array([0.45, 0.7, 0.85, 1])
    g.friction = np.array([1.2, 0.05, 0.002]); g.condim = 4; g.mass = 0.03


def _add_lever(wb, name, pos, length):
    b = wb.add_body(); b.name = name; b.pos = np.array(pos, float)
    j = b.add_joint(); j.name = name + "_j"; j.type = mujoco.mjtJoint.mjJNT_HINGE; j.axis = np.array([0, 1, 0])
    j.range = np.array([-1.0, 0.25]); j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    g = b.add_geom(); g.name = name + "_g"; g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    g.fromto = np.array([0, 0, 0, length, 0, 0]); g.size = np.array([0.017, 0, 0]); g.rgba = np.array([0.85, 0.75, 0.3, 1])
    g.friction = np.array([1.2, 0.05, 0.002]); g.condim = 4; g.mass = 0.03; g.solref = np.array([0.015, 1.0])


def _add_toggle(wb, name, pos, length):
    b = wb.add_body(); b.name = name; b.pos = np.array(pos, float)
    j = b.add_joint(); j.name = name + "_j"; j.type = mujoco.mjtJoint.mjJNT_HINGE; j.axis = np.array([0, 1, 0])
    j.range = np.array([-0.7, 0.7]); j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    g = b.add_geom(); g.name = name + "_g"; g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    g.fromto = np.array([0, 0, 0, 0, 0, length]); g.size = np.array([0.009, 0, 0]); g.rgba = np.array([0.8, 0.6, 0.85, 1])
    g.friction = np.array([1.2, 0.05, 0.002]); g.condim = 4; g.mass = 0.02


def _build_spec(panel=True):
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002; spec.option.gravity = np.array([0, 0, -9.81])
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = 1280; spec.visual.global_.offheight = 960
    spec.visual.headlight.diffuse = np.array([0.5, 0.5, 0.5])
    wb = spec.worldbody
    lt = wb.add_light(pos=np.array([0.15, -0.35, 0.8]), dir=np.array([-0.1, 0.35, -1.0]),
                      diffuse=np.array([0.85, 0.85, 0.85]), specular=np.array([0.2, 0.2, 0.2]))
    lt.castshadow = False                  # flat, legible lighting for the demo (no hard panel shadow)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=np.array([1, 1, 0.05]),
                rgba=np.array([0.2, 0.21, 0.24, 1]), contype=0, conaffinity=0)
    if panel:
        p = wb.add_geom(); p.name = "panel"; p.type = mujoco.mjtGeom.mjGEOM_BOX
        p.size = np.array([0.006, 0.10, 0.16]); p.pos = np.array([0.345, 0, 0.21]); p.rgba = np.array([0.16, 0.17, 0.2, 1])
        p.contype = 0; p.conaffinity = 0
    # arm
    base = wb.add_body(); base.name = "base"; base.pos = np.array([0, 0, 0.06])
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=np.array([0.03, 0.06, 0]),
                  fromto=np.array([0, 0, -0.06, 0, 0, 0.0]), rgba=np.array([0.2, 0.22, 0.26, 1]))
    parent = base; pos = np.array([0, 0, 0.0])
    for nm, L in LINKS:
        b = parent.add_body(); b.name = nm + "_link"; b.pos = pos
        j = b.add_joint(); j.name = nm; j.type = mujoco.mjtJoint.mjJNT_HINGE; j.axis = np.array([0, 1, 0])
        j.range = np.array([-2.7, 2.7]); j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        g = b.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_CAPSULE; g.fromto = np.array([0, 0, 0, L, 0, 0])
        g.size = np.array([0.016 if nm == "shoulder" else 0.013, 0, 0]); g.rgba = np.array([0.55, 0.6, 0.68, 1])
        parent = b; pos = np.array([L, 0, 0])
    tip = parent.add_body(); tip.name = "tip"; tip.pos = np.array([LINKS[-1][1], 0, 0])
    tg = tip.add_geom(); tg.name = "peg"; tg.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    tg.fromto = np.array([0, 0, 0, 0.03, 0, 0]); tg.size = np.array([0.009, 0, 0]); tg.rgba = np.array([0.9, 0.55, 0.3, 1])
    tg.friction = np.array([1.4, 0.05, 0.002]); tg.condim = 4
    ts = tip.add_site(); ts.name = "tip_site"; ts.pos = np.array([0.03, 0, 0]); ts.size = np.array([0.006, 0, 0])
    # console controls
    for nm, c in CONTROLS.items():
        if c["kind"] == "button":
            _add_button(wb, nm, c["pos"], BTN_COLOR[nm])
        elif c["kind"] == "slider":
            _add_slider(wb, nm, c["pos"], c["travel"])
        elif c["kind"] == "lever":
            _add_lever(wb, nm, c["pos"], c["len"])
        elif c["kind"] == "toggle":
            _add_toggle(wb, nm, c["pos"], c["len"])
    for jn in ARM_JOINTS:
        a = spec.add_actuator(); a.name = jn + "_a"; a.target = jn
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT; a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm = np.array([KP] + [0.0] * 9); a.biasprm = np.array([0.0, -KP, -KV] + [0.0] * 7)
        a.ctrlrange = np.array([-2.7, 2.7]); a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    return spec


def make_scene(panel=True):
    spec = _build_spec(panel)
    m = spec.compile()
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.endswith("_g") and not nm.startswith(("shoulder", "elbow", "wrist")):
            m.geom_contype[g] = 2; m.geom_conaffinity[g] = 1     # controls collide with peg only
        elif nm == "peg":
            m.geom_contype[g] = 1; m.geom_conaffinity[g] = 2
        else:
            m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
    for jn in ARM_JOINTS:
        dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]
        m.dof_armature[dof] = ARMATURE; m.dof_damping[dof] = ARM_DAMP
    for nm, c in CONTROLS.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm + "_j"); dof = m.jnt_dofadr[jid]
        if c["kind"] == "button":
            m.jnt_stiffness[jid] = 220.0; m.dof_damping[dof] = 0.4
        elif c["kind"] == "slider":
            m.dof_damping[dof] = 0.3
        else:
            m.dof_damping[dof] = 0.05
    d = mujoco.MjData(m)
    for i, jn in enumerate(ARM_JOINTS):
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]] = HOME[i]
    mujoco.mj_forward(m, d)
    return m, d


def export_model_xml(path, **kw):
    spec = _build_spec(**kw); spec.compile()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(spec.to_xml())
    return path
