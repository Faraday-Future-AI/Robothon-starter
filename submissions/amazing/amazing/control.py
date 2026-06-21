"""AMAZING control: damped-least-squares IK + minimum-jerk Cartesian moves take the peg to a
console control, which is then operated and verified on a measured signal. The same
`reach`/`operate` primitives back both the autonomous mission and the teleop interface.
"""
from __future__ import annotations
import numpy as np
import mujoco
from . import model as M


def minjerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class AmazingController:
    def __init__(self, model, data):
        self.m = model
        self.d = data
        self.ik_d = mujoco.MjData(model)             # scratch data for IK (never touches live sim)
        self.tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip_site")
        self.peg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "peg")
        self.act = {jn: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn + "_a") for jn in M.ARM_JOINTS}
        self.qadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in M.ARM_JOINTS]
        self.dofs = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in M.ARM_JOINTS]
        self._peak = 0.0
        self.render_cb = None          # demo hook: called every step (for frame capture)
        self._dist = None              # (body_id, force_vec) external disturbance applied each step
        self.wrist_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist_link")

    # --- sensors ----------------------------------------------------------------------
    def tip_xz(self):
        return self.d.site_xpos[self.tip][[0, 2]].copy()

    def force_on(self, geom):
        gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, geom)
        ff = np.zeros(6); tot = 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if gid in (c.geom1, c.geom2) and self.peg in (c.geom1, c.geom2):
                mujoco.mj_contactForce(self.m, self.d, i, ff); tot += float(np.linalg.norm(ff[:3]))
        return tot

    def ctrl_qpos(self, name):
        jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name + "_j")
        return float(self.d.qpos[self.m.jnt_qposadr[jid]])

    # --- IK + min-jerk reach ----------------------------------------------------------
    def ik(self, target_xz, iters=160):
        q = np.array([self.d.qpos[a] for a in self.qadr], float)
        if np.linalg.norm(q) < 0.2:
            q = np.array(M.HOME, float)
        for _ in range(iters):
            for i, a in enumerate(self.qadr):
                self.ik_d.qpos[a] = q[i]
            mujoco.mj_forward(self.m, self.ik_d)
            err = np.array(target_xz) - self.ik_d.site_xpos[self.tip][[0, 2]]
            if np.linalg.norm(err) < 1e-4:
                break
            J = np.zeros((3, self.m.nv)); mujoco.mj_jacSite(self.m, self.ik_d, J, None, self.tip)
            Jr = J[[0, 2]][:, self.dofs]
            q = q + 0.5 * (Jr.T @ np.linalg.solve(Jr @ Jr.T + 1e-4 * np.eye(2), err))
        return q

    def _drive(self, q, steps, watch=None, record=None):
        for _ in range(steps):
            for i, jn in enumerate(M.ARM_JOINTS):
                self.d.ctrl[self.act[jn]] = q[i]
            if self._dist is not None:                 # external disturbance on the wrist
                self.d.xfrc_applied[self._dist[0], :3] = self._dist[1]
            mujoco.mj_step(self.m, self.d)
            if watch:
                self._peak = max(self._peak, self.force_on(watch))
            if record is not None:
                t = self.tip_xz(); record.append((round(t[0], 4), round(t[1], 4)))
            if self.render_cb is not None:
                self.render_cb()

    def reach(self, target_xz, seconds=0.6, settle=140, watch=None, record=None):
        """Minimum-jerk Cartesian move of the peg from its current (x,z) to target_xz."""
        start = self.tip_xz()
        nf = max(2, int(seconds / self.m.opt.timestep / 4))
        for k in range(nf):
            interp = start + minjerk(k / nf) * (np.array(target_xz) - start)
            self._drive(self.ik(interp), 4, watch=watch, record=record)
        self._drive(self.ik(target_xz), settle, watch=watch, record=record)
        return self.tip_xz()

    # --- operate each control type ----------------------------------------------------
    def operate_button(self, name, record=None):
        p = M.CONTROLS[name]["pos"]
        self.reach((p[0], p[2] + 0.09), 0.5, record=record)        # approach above
        self._peak = 0.0
        self.reach((p[0], p[2] + 0.003), 0.4, settle=250, watch=name + "_g", record=record)  # press
        depth = -self.ctrl_qpos(name)
        self.reach((p[0], p[2] + 0.09), 0.35, record=record)        # release
        return {"peak_force": self._peak, "depth_mm": depth * 1000}

    def operate_slider(self, name, target_frac, record=None):
        p = M.CONTROLS[name]["pos"]; travel = M.CONTROLS[name]["travel"]
        self.reach((p[0] - 0.04, p[2] + 0.05), 0.5, record=record)
        self.reach((p[0] - 0.025, p[2]), 0.35, record=record)        # behind the knob, at its height
        # peg contacts the knob's -x face; offset so the knob CENTRE lands on the target
        tx = p[0] + travel * target_frac - 0.022
        self.reach((tx, p[2]), 0.6, settle=260, record=record)       # push knob to target
        self.reach((tx + 0.012, p[2] + 0.06), 0.3, record=record)
        return {"pos_frac": self.ctrl_qpos(name) / travel}

    def operate_lever(self, name, record=None):
        p = M.CONTROLS[name]["pos"]; L = M.CONTROLS[name]["len"]
        ex = p[0] + L * 0.55                                         # mid-bar, straight-down press
        self.reach((ex, p[2] + 0.12), 0.4, record=record)           # directly above the bar
        for zt in (p[2] + 0.01, p[2] - 0.03, p[2] - 0.07):          # press down in stages (no tunnelling)
            self.reach((ex, zt), 0.3, settle=120, record=record)
        ang = np.degrees(self.ctrl_qpos(name))
        self.reach((ex, p[2] + 0.12), 0.3, record=record)
        return {"angle_deg": ang}

    def operate_toggle(self, name, to_sign=+1, record=None):
        p = M.CONTROLS[name]["pos"]; L = M.CONTROLS[name]["len"]
        topz = p[2] + L
        self.reach((p[0] - to_sign * 0.05, topz + 0.02), 0.5, record=record)
        self.reach((p[0] + to_sign * 0.04, topz), 0.5, settle=200, record=record)  # push the top sideways
        ang = np.degrees(self.ctrl_qpos(name))
        self.reach((p[0], topz + 0.06), 0.3, record=record)
        return {"angle_deg": ang}

    def operate(self, name, record=None, **kw):
        k = M.CONTROLS[name]["kind"]
        if k == "button":
            return self.operate_button(name, record=record)
        if k == "slider":
            return self.operate_slider(name, kw.get("target_frac", 0.7), record=record)
        if k == "lever":
            return self.operate_lever(name, record=record)
        if k == "toggle":
            return self.operate_toggle(name, kw.get("to_sign", 1), record=record)

    # --- error / disturbance recovery -------------------------------------------------
    def operate_under_disturbance(self, name, dist_N=2.5, record=None):
        """Operate a button while an EXTERNAL lateral force shoves the wrist — the closed loop
        compensates and still lands the press (grip-under-disturbance, the top-entry theme)."""
        self._dist = (self.wrist_bid, np.array([dist_N, 0.0, -dist_N]))
        r = self.operate_button(name, record=record)
        self._dist = None
        self.d.xfrc_applied[self.wrist_bid] = 0.0
        return {**r, "disturbance_N": dist_N}

    def operate_with_retry(self, name, gate, max_tries=3, record=None):
        """Operate; if the measured outcome misses the gate, RE-APPROACH and retry (closed-loop
        error recovery). Returns the result + how many tries it took."""
        for attempt in range(1, max_tries + 1):
            r = self.operate(name, record=record)
            val = r.get("peak_force", r.get("pos_frac", 0.0))
            if val >= gate:
                return {**r, "tries": attempt}
        return {**r, "tries": max_tries}
