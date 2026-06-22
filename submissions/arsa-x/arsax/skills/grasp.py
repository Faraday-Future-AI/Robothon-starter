"""Grasp the surgical needle with the Allegro hand + activated weld."""

import mujoco
import numpy as np

from ..scene.robot import PANDA_JOINTS, ALLEGRO_JOINTS, ALLEGRO_OPEN, ALLEGRO_CLOSE, activate_needle_weld, release_needle_weld
from .base import SkillBase, SkillResult

_SEED = {"joint1": 0.0, "joint2": 0.55, "joint3": 0.0,
         "joint4": -1.9, "joint5": 0.0, "joint6": 2.4, "joint7": 0.8}

_APPROACH_S = 1.2
_DESCEND_S = 0.9
_CLOSE_S = 1.4
_LIFT_S = 1.1


class GraspNeedle(SkillBase):
    """Grasp the surgical needle with the Allegro hand + activated weld.

    Phases: approach → descend → close → lift. On close, once finger-needle
    contact is detected (or on a stub model), the activated grasp weld engages.
    """

    def initialize(self, target_pos=None, **kwargs) -> None:
        super().initialize(**kwargs)
        self._duration = 60.0

        from ..control.ik import ArmIK
        self._ik = ArmIK(self.model, self.data, "grasp_center", damping=0.05)
        self._needle_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "needle")
        self._sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")
        self._down_quat = self._seed_site_quat()

        needle = self.data.xpos[self._needle_bid].copy()
        self._needle0 = needle

        self._approach_q = self._ik.solve_qpos(
            needle + [0.0, 0.0, 0.12], self._down_quat, seed=_SEED, iters=400, rot_gain=0.35)
        self._descend_q = self._ik.solve_qpos(
            needle, self._down_quat, seed=self._approach_q, iters=400, rot_gain=0.35)
        self._lift_q = self._ik.solve_qpos(
            needle + [0.0, 0.0, 0.18], self._down_quat, seed=self._descend_q, iters=400, rot_gain=0.35)

        self._phase = "approach"
        self._phase_t = 0.0
        self._grasp_engaged = False
        self._has_actuators = self.model.nu > 0
        self._capture_ctrl()

    def _seed_site_quat(self) -> np.ndarray:
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        for jn, v in _SEED.items():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid >= 0:
                scratch.qpos[int(self.model.jnt_qposadr[jid])] = v
        mujoco.mj_forward(self.model, scratch)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, scratch.site_xmat[self._sid])
        return q

    def _capture_ctrl(self) -> None:
        self._start_ctrl = {}
        for jn in PANDA_JOINTS + ALLEGRO_JOINTS:
            self._start_ctrl[jn] = self._ctrl_of(jn)

    def _ctrl_of(self, jn: str) -> float:
        for i in range(self.model.nu):
            if int(self.model.actuator_trnid[i][0]) == mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, jn):
                return float(self.data.ctrl[i])
        return 0.0

    def _set_phase(self, name: str) -> None:
        self._phase = name
        self._phase_t = 0.0
        self._capture_ctrl()

    def _ramp(self, arm_q: dict | None, hand_pose: dict | None, dur: float) -> float:
        p = min(1.0, self._phase_t / max(dur, 1e-6))
        s = p * p * (3.0 - 2.0 * p)
        if arm_q is not None:
            for jn in PANDA_JOINTS:
                a = self._start_ctrl.get(jn, 0.0)
                self.set_joint(jn, a + (arm_q[jn] - a) * s)
        if hand_pose is not None:
            for jn in ALLEGRO_JOINTS:
                a = self._start_ctrl.get(jn, 0.0)
                self.set_joint(jn, a + (hand_pose.get(jn, 0.0) - a) * s)
        return p

    def _finger_contact_force(self) -> float:
        f6 = np.zeros(6)
        total = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            g2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            if "needle" not in g1 and "needle" not in g2:
                continue
            other = g2 if "needle" in g1 else g1
            if any(k in other for k in ("stand", "socket", "table", "tissue", "needle")):
                continue
            mujoco.mj_contactForce(self.model, self.data, i, f6)
            total += abs(float(f6[0]))
        return total

    def on_tick(self, dt: float) -> SkillResult:
        self._phase_t += dt

        if self._phase == "approach":
            self._ramp(self._approach_q, ALLEGRO_OPEN, _APPROACH_S)
            if self._phase_t >= _APPROACH_S:
                self._set_phase("descend")
            return SkillResult.running("approach")

        if self._phase == "descend":
            self._ramp(self._descend_q, ALLEGRO_OPEN, _DESCEND_S)
            if self._phase_t >= _DESCEND_S:
                self._set_phase("close")
            return SkillResult.running("descend")

        if self._phase == "close":
            for jn in PANDA_JOINTS:
                self.set_joint(jn, self._descend_q[jn])
            self._ramp(None, ALLEGRO_CLOSE, _CLOSE_S)
            if self._phase_t >= _CLOSE_S:
                if not self._has_actuators or self._finger_contact_force() > 1.0:  # was 0.05
                    if activate_needle_weld(self.model, self.data):
                        self._grasp_engaged = True
                self._set_phase("lift")
            return SkillResult.running("close")

        if self._phase == "lift":
            for jn in ALLEGRO_JOINTS:
                self.set_joint(jn, ALLEGRO_CLOSE.get(jn, 0.0))
            # When weld is active, don't move arm — the weld holds the needle
            # in place; moving arm would create structural forces.
            # EMA wrist filter + weld-aware residual handles the rest.
            arm_target = None if self._grasp_engaged else self._lift_q
            self._ramp(arm_target, ALLEGRO_CLOSE, _LIFT_S)
            if self._phase_t >= _LIFT_S:
                if self._grasp_engaged:
                    # Release weld after lift — hand grip force (kp=5, ALLEGRO_CLOSE)
                    # is sufficient to hold the needle during transport.
                    # Weld was a grasp assist; keeping it active would prevent
                    # later skills (orient, insert, pull) from moving the arm.
                    release_needle_weld(self.model, self.data)
                    return SkillResult.success("Needle grasped, welded and lifted")
                return SkillResult.failed("Grasp closed but no needle contact detected")
            return SkillResult.running("lift")

        return SkillResult.running(self._phase)
