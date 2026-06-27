"""Build model MuJoCo bang MjSpec API (compose tu code, KHONG XML include).

Load LEAP Hand (mujoco_menagerie) -> remount giu mount goc -> them:
- workpiece CO DINH (linh kien) trong vung ngon an toi, do cung qua solref,
- touch sensor 4 dau ngon (site phu pad),
- camera-friendly lighting.
Tin hieu tactile chinh doc truc tiep qua contact force (ModelMeta.contact_force).
"""
from __future__ import annotations
import os
import numpy as np
import mujoco

from .parts import Workpiece, WORKPIECES

_HERE = os.path.dirname(os.path.abspath(__file__))
_HAND_XML = os.path.normpath(os.path.join(_HERE, "..", "vendor", "mujoco_menagerie", "leap_hand", "right_hand.xml"))

FINGERS = ["if", "mf", "rf", "th"]
# 3 ngon truoc dung de an workpiece (thumb doi dien, dung cho task pinch sau)
PRESS_FINGERS = ["if", "mf", "rf"]

# Site touch o dau ngon: (pos_local, radius) — phu CA pad (collision_1..tip) cua dot distal.
FINGERTIPS = {
    "if_ds": ((0.0, -0.024, 0.014), 0.020),
    "mf_ds": ((0.0, -0.024, 0.014), 0.020),
    "rf_ds": ((0.0, -0.024, 0.014), 0.020),
    "th_ds": ((0.0, -0.027, -0.015), 0.022),
}
TOUCH_SITES = {"if_ds": "touch_if", "mf_ds": "touch_mf", "rf_ds": "touch_rf", "th_ds": "touch_th"}

# Mount goc LEAP (fingers +x, palm mo +z). Vung ngon an = ~[0.052, 0.03, 0.16].
PALM_POS = (0.0, 0.0, 0.10)
PALM_QUAT = (0.0, 1.0, 0.0, 0.0)
WORKPIECE_POS = (0.052, 0.030, 0.160)

# Wrist roll: hinge gan vao palm, truc TRUNG truc dai cua vial (world +y), pivot DAT TAI tam vial
# -> xoay co tay = ca ban tay quay QUANH vial dang giu (ban kinh ngon ko doi -> giu tiep xuc).
WRIST_RANGE = (-0.52, 0.52)   # rad (~+-30 do)
UNCAP_WRIST_RANGE = (-0.2, 4.2)   # rad (~240 do) — du de xoay nap ra (uncap), wrist cuon quanh truc vial
CAP_FRICTIONLOSS = 0.02       # khang xoay hinge nap (mo phong ren) — wrist torque phai thang nguong nay


def _palm_local(world_pt):
    """Doi 1 diem the-gioi sang he toa do local cua palm (sau PALM_POS/PALM_QUAT)."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.array(PALM_QUAT, dtype=float))
    R = R.reshape(3, 3)
    return R.T @ (np.array(world_pt, dtype=float) - np.array(PALM_POS, dtype=float))


def _apply_workpiece_geom(g, wp):
    """Cau hinh chung geom cylinder cho vial (dung cho ca ban co dinh lan ban hinge)."""
    g.name = "workpiece"; g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.size = [0.022, 0.05, 0]
    g.quat = [0.70710678, 0.70710678, 0, 0]   # nam ngang, truc doc theo y (span hang ngon)
    g.rgba = list(wp.rgba)
    g.solref = list(wp.solref)
    g.solimp = [0.95, 0.99, 0.001, 0.5, 2]
    g.condim = 4
    g.friction = [1.2, 0.01, 0.0005]


def build_spec(workpiece: str = "rigid_block", pos_jitter=(0.0, 0.0, 0.0),
               reorient: bool = False, uncap: bool = False) -> "mujoco.MjSpec":
    """reorient=False: model goc (palm CO DINH, vial geom CO DINH) — task luc co ban, so lieu KHONG doi.
    reorient=True: them WRIST ROLL (palm hinge) + vial thanh BODY-HINGE quay quanh truc rieng
    -> tay xoay, ma sat keo vial co-rotate -> reorient vat dang giu MA giu nguyen luc (true integration).
    uncap=True: wrist roll (range rong) + vial = NAP hinge (geom 'workpiece', fingers an) tren 1 DE CO DINH
    -> tay xoay -> ma sat ngon keo NAP xoay TUONG DOI so voi de (thang frictionloss=ren) = thao nap THAT
    (cap_twist do tu d.qpos[cap_spin], khong phai lenh). Gate rieng — reorient/base KHONG doi."""
    wp = WORKPIECES[workpiece]
    spec = mujoco.MjSpec.from_file(_HAND_XML)
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.option.gravity = [0, 0, -9.81]
    palm = spec.body("palm")
    palm.pos = list(PALM_POS)
    palm.quat = list(PALM_QUAT)

    if reorient or uncap:
        # WRIST ROLL: hinge gan vao palm (palm vs world), pivot tai TAM VIAL, truc theo truc dai vial.
        wrange = UNCAP_WRIST_RANGE if uncap else WRIST_RANGE
        anchor = _palm_local(WORKPIECE_POS)
        axis = _palm_local(np.array(WORKPIECE_POS) + np.array([0, 1, 0])) - anchor
        jw = palm.add_joint()
        jw.name = "wrist_roll"; jw.type = mujoco.mjtJoint.mjJNT_HINGE
        jw.pos = anchor.tolist()
        jw.axis = (axis / np.linalg.norm(axis)).tolist()
        jw.range = list(wrange)
        a = spec.add_actuator()
        a.name = "wrist_act"; a.target = "wrist_roll"; a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        _gp = np.zeros(10); _gp[0] = 60.0; a.gainprm = _gp                 # kp firm -> giu ~0 duoi grip + dat duoc goc
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        _bp = np.zeros(10); _bp[1] = -60.0; _bp[2] = -4.0; a.biasprm = _bp  # -kp, -kv
        a.ctrlrange = list(wrange)

    wb = spec.worldbody

    # den phu cho video
    L = wb.add_light(); L.pos = [0.1, -0.2, 0.5]; L.dir = [-0.1, 0.2, -0.5]; L.diffuse = [0.5, 0.5, 0.5]

    # worktable
    t = wb.add_geom(); t.name = "worktable"; t.type = mujoco.mjtGeom.mjGEOM_BOX
    t.size = [0.25, 0.25, 0.01]; t.pos = [0.05, 0.0, -0.01]; t.rgba = [0.42, 0.45, 0.50, 1]

    px, py, pz = (np.array(WORKPIECE_POS) + np.array(pos_jitter)).tolist()
    if uncap:
        # NAP = body hinge 'cap_spin' (geom 'workpiece', fingers an) co frictionloss (ren) tren 1 DE co dinh.
        # Tay cuon -> ma sat ngon keo NAP xoay tuong doi so voi de (thang frictionloss) = thao nap THAT.
        cbody = wb.add_body(); cbody.name = "vial_cap"; cbody.pos = [px, py, pz]
        cj = cbody.add_joint(); cj.name = "cap_spin"; cj.type = mujoco.mjtJoint.mjJNT_HINGE
        cj.pos = [0, 0, 0]; cj.axis = [0, 1, 0]; cj.frictionloss = CAP_FRICTIONLOSS
        body = cbody.add_geom(); body.pos = [0, 0, 0]
        _apply_workpiece_geom(body, wp)                       # geom 'workpiece' (fingers an, doc luc nhu cu)
        base = wb.add_geom(); base.name = "vial_base"; base.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        base.size = [0.026, 0.012, 0]; base.pos = [px, py + 0.062, pz]
        base.quat = [0.70710678, 0.70710678, 0, 0]; base.rgba = [0.30, 0.32, 0.36, 1]
        base.contype = 0; base.conaffinity = 0                # tham chieu co dinh (visual), khong cham ngon
    elif reorient:
        # vial = BODY co hinge quanh truc dai rieng (world +y). CoM tren truc -> trong luc khong tao moment
        # (khong sag, khong eject — chi 1 DOF xoay). Tay xoay -> ma sat keo vial co-rotate cung goc.
        vbody = wb.add_body(); vbody.name = "vial_body"; vbody.pos = [px, py, pz]
        vj = vbody.add_joint(); vj.name = "vial_spin"; vj.type = mujoco.mjtJoint.mjJNT_HINGE
        vj.pos = [0, 0, 0]; vj.axis = [0, 1, 0]
        body = vbody.add_geom(); body.pos = [0, 0, 0]
        _apply_workpiece_geom(body, wp)
    else:
        # vial CO DINH (geom worldbody) — hanh vi goc, benchmark luc khong doi.
        body = wb.add_geom(); body.pos = [px, py, pz]
        _apply_workpiece_geom(body, wp)

    # touch sensor sites o 4 dau ngon (sphere phu pad)
    for body_name, site_name in TOUCH_SITES.items():
        pos, rad = FINGERTIPS[body_name]
        b = spec.body(body_name)
        s = b.add_site(); s.name = site_name; s.pos = list(pos)
        s.size = [rad, rad, rad]; s.type = mujoco.mjtGeom.mjGEOM_SPHERE
        s.rgba = [1, 0.3, 0.3, 0.0]

    for site_name in TOUCH_SITES.values():
        sen = spec.add_sensor()
        sen.name = "s_" + site_name
        sen.type = mujoco.mjtSensor.mjSENS_TOUCH
        sen.objtype = mujoco.mjtObj.mjOBJ_SITE
        sen.objname = site_name
    return spec


def build_model(workpiece: str = "rigid_block", pos_jitter=(0.0, 0.0, 0.0), reorient: bool = False,
                uncap: bool = False):
    spec = build_spec(workpiece, pos_jitter, reorient, uncap)
    model = spec.compile()
    return model, ModelMeta(model, WORKPIECES[workpiece])


class ModelMeta:
    """Cache id + doc tactile (contact force) cho tung ngon."""
    def __init__(self, m: "mujoco.MjModel", wp: Workpiece):
        self.m = m
        self.wp = wp
        joints = {
            "if": ["if_mcp", "if_rot", "if_pip", "if_dip"],
            "mf": ["mf_mcp", "mf_rot", "mf_pip", "mf_dip"],
            "rf": ["rf_mcp", "rf_rot", "rf_pip", "rf_dip"],
            "th": ["th_cmc", "th_axl", "th_mcp", "th_ipl"],
        }
        self.joints = joints
        self.act = {f: {j: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_act")
                        for j in js} for f, js in joints.items()}
        self.touch = {f: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "s_touch_" + f) for f in FINGERS}
        self.wp_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "workpiece")
        # wrist roll (co tay) — co the vang mat o model cu, guard None
        self.wrist_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "wrist_act")
        self.wrist_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "wrist_roll")
        self.cap_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "cap_spin")   # uncap (guard <0)
        # body distal moi ngon (de ap nhieu ngoai luc len ngon)
        self.distal_bid = {f: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f + "_ds") for f in FINGERS}
        # map geom-id -> finger (dot distal + medial moi ngon)
        body_of_finger = {"if": ["if_md", "if_ds"], "mf": ["mf_md", "mf_ds"],
                          "rf": ["rf_md", "rf_ds"], "th": ["th_px", "th_ds"]}
        self.geom_finger = {}
        for f, bodies in body_of_finger.items():
            bids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies}
            for g in range(m.ngeom):
                if m.geom_bodyid[g] in bids and m.geom_contype[g] != 0:
                    self.geom_finger[g] = f

    def wrist_angle(self, d) -> float:
        """Goc wrist roll hien tai (rad)."""
        if self.wrist_jid < 0:
            return 0.0
        return float(d.qpos[self.m.jnt_qposadr[self.wrist_jid]])

    def cap_angle(self, d) -> float:
        """Goc xoay cua NAP (cap_spin) — do THAT tu d.qpos (de co dinh = 0 -> day la goc tuong doi)."""
        if self.cap_jid < 0:
            return 0.0
        return float(d.qpos[self.m.jnt_qposadr[self.cap_jid]])

    def touch_force(self, d, f) -> float:
        return float(d.sensordata[self.m.sensor_adr[self.touch[f]]])

    def contact_force(self, d, f) -> float:
        """Tong |luc phap tuyen| contact giua ngon f va workpiece. Tactile chinh."""
        total = 0.0
        ff = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            fg = self.geom_finger.get(c.geom1) or self.geom_finger.get(c.geom2)
            if fg != f:
                continue
            other = c.geom2 if self.geom_finger.get(c.geom1) == f else c.geom1
            if other != self.wp_gid:
                continue
            mujoco.mj_contactForce(self.m, d, i, ff)
            total += float(np.linalg.norm(ff[:3]))
        return total
