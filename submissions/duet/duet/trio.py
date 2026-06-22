"""DUET trio extension — THREE robots cooperating on ONE shared un-actuated beam.

This turns DUET from a two-robot bench into an **N-robot cooperative-force platform**: a
left and right arm flank a wider shared beam while a third CENTER arm presses at the pivot.
All three run their own independent force loop on `mj_contactForce`; they are coupled only
through the shared beam, yet they distribute one load three ways, hand it off L->C->R, and
recover when one arm slips. The beam still carries NO actuator — it moves only under the
three contact forces. Everything here is ADDITIVE: the two-robot scene/control/audit/tests
are untouched; the trio lives behind `make_trio_scene()` and the `--trio` flags.

Geometry (validated): L base x=-0.30, R base x=+0.30 (pads land at +-0.133), C is an R-type
arm at base x=+0.167 so its pad lands at x=0 (the pivot). Equal-thirds load => beam level;
asymmetric shares tilt it (honest physics, reported, never scripted).
"""
from __future__ import annotations
import numpy as np
import mujoco
from . import bench as B, sensors as S

TRIO_SIDES = ("L", "C", "R")
# x position, mirror-geometry sign, and press-command sign per arm (validated for contact)
TRIO_CFG = {
    "L": {"x": -0.30, "sign": -1.0, "psign": +1.0},
    "C": {"x": +0.167, "sign": +1.0, "psign": -1.0},
    "R": {"x": +0.30, "sign": +1.0, "psign": -1.0},
}
BEAM_HALF = 0.24            # wider beam so three pads share it (2-arm beam is 0.20)
BEAM_MASS = 0.30
KF = 0.015                  # per-arm force-loop gain (same as the 2-arm bench)
SH_MAX = 1.3


def _add_arm_at(spec, name, x, sign, pad_fric=1.4):
    """A 2-DOF press arm at world-x `x`; `sign` mirrors the link geometry. Reuses the exact
    capsule/sphere/servo recipe of bench._add_arm, generalized to an arbitrary base x."""
    wb = spec.worldbody
    base = wb.add_body(); base.name = f"{name}_base"; base.pos = np.array([x, 0.0, 0.43])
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


def add_trio_sensors(spec):
    """Declared multi-modal sensor suite for the trio: 3 pad touch + beam encoder + 6 joint
    proprioception (11 sensors). Cross-validated against mj_contactForce in the trio audit."""
    for name in TRIO_SIDES:
        s = spec.add_sensor(); s.name = f"{name}_touch"; s.type = mujoco.mjtSensor.mjSENS_TOUCH
        s.objtype = mujoco.mjtObj.mjOBJ_SITE; s.objname = f"{name}_tip"
    for name in TRIO_SIDES:
        for jn in (f"{name}_shoulder", f"{name}_elbow"):
            s = spec.add_sensor(); s.name = jn + "_pos"; s.type = mujoco.mjtSensor.mjSENS_JOINTPOS
            s.objtype = mujoco.mjtObj.mjOBJ_JOINT; s.objname = jn
    for nm, st in (("beam_encoder_pos", mujoco.mjtSensor.mjSENS_JOINTPOS),
                   ("beam_encoder_vel", mujoco.mjtSensor.mjSENS_JOINTVEL)):
        s = spec.add_sensor(); s.name = nm; s.type = st
        s.objtype = mujoco.mjtObj.mjOBJ_JOINT; s.objname = "beam_j"


def _build_trio_spec(spring=12.0, beam_mass=BEAM_MASS, pad_fric=1.4, frame=True):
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
        base.size = np.array([0.46, 0.10, 0.008]); base.pos = np.array([0, 0, 0.008])
        base.rgba = np.array([0.15, 0.16, 0.19, 1])
    post = wb.add_geom(); post.name = "post"; post.type = mujoco.mjtGeom.mjGEOM_BOX
    post.size = np.array([0.02, 0.03, B.PIVOT_Z / 2]); post.pos = np.array([0, 0, B.PIVOT_Z / 2])
    post.rgba = np.array([0.18, 0.19, 0.22, 1])
    beam = wb.add_body(); beam.name = "beam"; beam.pos = np.array([0, 0, B.PIVOT_Z])
    bj = beam.add_joint(); bj.name = "beam_j"; bj.type = mujoco.mjtJoint.mjJNT_HINGE
    bj.axis = np.array([0, 1, 0]); bj.range = np.array([-0.35, 0.35]); bj.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    bg = beam.add_geom(); bg.name = "beam_g"; bg.type = mujoco.mjtGeom.mjGEOM_BOX
    bg.size = np.array([BEAM_HALF, 0.03, 0.012]); bg.rgba = np.array([0.72, 0.66, 0.42, 1])
    bg.friction = np.array([1.4, 0.05, 0.002]); bg.condim = 4; bg.mass = beam_mass
    bg.solref = np.array([0.01, 1.0])
    mk = beam.add_geom(); mk.name = "beam_mark"; mk.type = mujoco.mjtGeom.mjGEOM_BOX
    mk.size = np.array([0.006, 0.031, 0.02]); mk.pos = np.array([0, 0, 0.03])
    mk.rgba = np.array([0.95, 0.5, 0.2, 1]); mk.contype = 0; mk.conaffinity = 0
    info = {s: _add_arm_at(spec, s, TRIO_CFG[s]["x"], TRIO_CFG[s]["sign"], pad_fric) for s in TRIO_SIDES}
    for jt in list(spec.joints):
        if jt.name == "beam_j":
            continue
        a = spec.add_actuator(); a.name = jt.name + "_a"; a.target = jt.name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT; a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm = np.array([B.KP] + [0.0] * 9); a.biasprm = np.array([0.0, -B.KP, -B.KV] + [0.0] * 7)
        a.ctrlrange = np.array(jt.range); a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    add_trio_sensors(spec)
    return spec, info


def make_trio_scene(spring=12.0, beam_mass=BEAM_MASS, pad_fric=1.4, frame=True):
    """Build & compile the 3-arm trio scene. Returns (model, data, info)."""
    spec, info = _build_trio_spec(spring=spring, beam_mass=beam_mass, pad_fric=pad_fric, frame=frame)
    m = spec.compile()
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm == "beam_g":
            m.geom_contype[g] = 2; m.geom_conaffinity[g] = 1
        elif nm.endswith("_pad_g"):
            m.geom_contype[g] = 1; m.geom_conaffinity[g] = 2
        else:
            m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
    for jid in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        dof = m.jnt_dofadr[jid]
        if nm == "beam_j":
            m.jnt_stiffness[jid] = spring; m.dof_damping[dof] = 0.08
        else:
            m.dof_armature[dof] = B.ARM_ARMATURE; m.dof_damping[dof] = B.ARM_DAMP
    return m, mujoco.MjData(m), info


def export_trio_xml(path, **kw):
    """Save the compiled trio bench to MJCF (a tangible 3-arm asset)."""
    spec, _ = _build_trio_spec(**kw)
    spec.compile()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(spec.to_xml())
    return path


def minjerk(u):
    """Quintic min-jerk time-scaling (zero vel/accel at endpoints) — smooth share transfers."""
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class TrioController:
    """Three independent per-arm force loops coupled only through the shared beam."""
    def __init__(self, model, data, info):
        self.m = model
        self.d = data
        self.info = info
        self.act = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a): a for a in range(model.nu)}
        self.sh = {s: 0.2 for s in TRIO_SIDES}

    def _apply(self):
        for s in TRIO_SIDES:
            self.d.ctrl[self.act[self.info[s]["shoulder"] + "_a"]] = self.sh[s] * TRIO_CFG[s]["psign"]
            self.d.ctrl[self.act[self.info[s]["elbow"] + "_a"]] = 0.0

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
        return self

    def force(self, side):
        return S.arm_force(self.m, self.d, self.info, side)

    def forces(self):
        return {s: self.force(s) for s in TRIO_SIDES}

    def beam_deg(self):
        return S.beam_deg(self.m, self.d)

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.sh = {s: 0.2 for s in TRIO_SIDES}
        return self

    # --- core: drive each of the three arms toward its own force target -----------------
    def coregulate3(self, targets, steps=900, record=None):
        for t in range(steps):
            for s in TRIO_SIDES:
                self.sh[s] = float(np.clip(self.sh[s] + KF * (targets[s] - self.force(s)), 0.0, SH_MAX))
            self._apply()
            self.step(1)
            if record is not None and t % 5 == 0:
                f = self.forces()
                record.append((t * self.m.opt.timestep, f["L"], f["C"], f["R"], self.beam_deg()))
        f = self.forces()
        return {"FL": f["L"], "FC": f["C"], "FR": f["R"], "total": sum(f.values()), "beam_deg": self.beam_deg()}

    def settle(self, total=9.0, steps=500):
        return self.coregulate3({s: total / 3 for s in TRIO_SIDES}, steps)

    # --- N-robot cooperation skills -----------------------------------------------------
    def share3(self, total, ratios=(1 / 3, 1 / 3, 1 / 3), steps=900):
        """Distribute `total` N across the three robots by `ratios` (L, C, R; sum->1)."""
        r = np.array(ratios, float); r = r / r.sum()
        tgt = {"L": total * r[0], "C": total * r[1], "R": total * r[2]}
        out = self.coregulate3(tgt, steps)
        tot = out["total"]
        out.update({"target_total": total, "target_ratios": [round(x, 3) for x in r],
                    "shares": {s: round(out["F" + s] / (tot + 1e-9), 3) for s in TRIO_SIDES}})
        return out

    def relay_handoff(self, total, settle_steps=300, n_steps=6, record=None, smooth=True, coordinated=True):
        """Traveling-wave handoff L -> C -> R: the whole load passes across all three robots in
        two min-jerk stages while the beam is held. A genuinely N-robot maneuver.
        `coordinated`=False is the ablation: the RECEIVING arm does not take up the load, so the
        total collapses (the releasing arm lets go with no one to catch)."""
        self.coregulate3({"L": total, "C": 0.0, "R": 0.0}, 600)
        beam0 = self.beam_deg()
        traj = []
        def leg(a, b, frac):                                  # load fraction frac on `b`, (1-frac) on `a`
            tgt = {"L": 0.0, "C": 0.0, "R": 0.0}
            tgt[a] = total * (1.0 - frac); tgt[b] = total * frac if coordinated else 0.0
            self.coregulate3(tgt, settle_steps, record=record)
            f = self.forces()
            traj.append({"on": b, "frac": round(frac, 3), "FL": round(f["L"], 3), "FC": round(f["C"], 3),
                         "FR": round(f["R"], 3), "total": round(sum(f.values()), 3),
                         "beam_deg": round(self.beam_deg(), 3)})
        for k in range(1, n_steps + 1):                       # L -> C
            leg("L", "C", minjerk(k / n_steps) if smooth else k / n_steps)
        for k in range(1, n_steps + 1):                       # C -> R
            leg("C", "R", minjerk(k / n_steps) if smooth else k / n_steps)
        drift = max(abs(p["beam_deg"] - beam0) for p in traj)
        return {"total": total, "trajectory": traj, "beam_drift_deg": drift, "start_beam_deg": beam0,
                "min_total_held_N": round(min(p["total"] for p in traj), 3), "coordinated": coordinated}

    def consolidate(self, total, settle_steps=300, n_steps=6):
        """Pair<->center transfer: load flows from the L+R PAIR onto the CENTER robot while L=R
        stays symmetric, so the beam stays LEVEL the whole time (drift near zero) — a uniquely
        3-robot move (the 2-arm bench cannot keep level while shifting load)."""
        self.coregulate3({"L": total / 2, "C": 0.0, "R": total / 2}, 500)
        beam0 = self.beam_deg(); worst = 0.0
        for k in range(1, n_steps + 1):
            f = minjerk(k / n_steps)
            self.coregulate3({"L": total * (1 - f) / 2, "C": total * f, "R": total * (1 - f) / 2}, settle_steps)
            worst = max(worst, abs(self.beam_deg() - beam0))
        return {"total": total, "center_final_N": round(self.force("C"), 3),
                "beam_drift_deg": round(worst, 3), "start_beam_deg": beam0}

    def co_contraction3(self, total, steps=1000):
        """High shared load split three ways — beyond a 2-robot pair's per-arm clamp."""
        return self.share3(total, (1 / 3, 1 / 3, 1 / 3), steps)

    def slip_recovery3(self, slip_side="L", total=9.0, hold=300, slip=350, recover=600):
        """One arm's grip slips; the OTHER TWO take up the load to hold the beam, then the
        slipped arm re-engages and the even thirds are restored."""
        others = [s for s in TRIO_SIDES if s != slip_side]
        self.coregulate3({s: total / 3 for s in TRIO_SIDES}, hold)
        beam0 = self.beam_deg(); worst = 0.0
        for _ in range(slip):
            self.sh[slip_side] = float(np.clip(self.sh[slip_side] - KF * 3.0 * self.force(slip_side), 0.0, SH_MAX))
            for o in others:
                self.sh[o] = float(np.clip(self.sh[o] + KF * (total / 2 - self.force(o)), 0.0, SH_MAX))
            self._apply(); self.step(1)
            worst = max(worst, abs(self.beam_deg() - beam0))
        partners = sum(self.force(o) for o in others)
        for _ in range(recover):
            for s in TRIO_SIDES:
                self.sh[s] = float(np.clip(self.sh[s] + KF * (total / 3 - self.force(s)), 0.0, SH_MAX))
            self._apply(); self.step(1)
            worst = max(worst, abs(self.beam_deg() - beam0))
        f = self.forces(); tot = sum(f.values())
        return {"slip_side": slip_side, "total": total, "partners_force_during_slip": round(partners, 3),
                "max_beam_excursion_deg": round(worst, 3),
                "recovered_shares": {s: round(f[s] / (tot + 1e-9), 3) for s in TRIO_SIDES},
                "recovered_share_err": round(max(abs(f[s] / (tot + 1e-9) - 1 / 3) for s in TRIO_SIDES), 4)}
