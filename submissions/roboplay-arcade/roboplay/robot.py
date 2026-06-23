"""Panda arm wrapper: damped-least-squares IK + position-servo motion primitives.

The menagerie Panda is driven by joint position servos (ctrl = target angle) for the
7 arm joints and a single tendon actuator for the parallel gripper. So control is:
solve IK for a Cartesian goal -> command the joint targets -> let the servos track.
This is the same closed-loop-on-measured-state philosophy the rest of the project uses:
every primitive returns only after the *measured* sim state reaches its goal (or times out).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import mujoco

from . import scene


@dataclass
class StepLog:
    """Per-step snapshot used by the demo recorder."""
    t: float
    tcp: np.ndarray


class Robot:
    def __init__(self, model: "mujoco.MjModel", data: "mujoco.MjData" | None = None):
        self.m = model
        self.d = data if data is not None else mujoco.MjData(model)
        self.tcp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.arm_qadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]
                         for j in scene.ARM_JOINTS]
        self.arm_dof = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]
                        for j in scene.ARM_JOINTS]
        self.arm_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
                        for a in scene.ARM_ACTS]
        self.grip_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, scene.GRIPPER_ACT)
        self._jlo = model.jnt_range[[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                                     for j in scene.ARM_JOINTS], 0]
        self._jhi = model.jnt_range[[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                                     for j in scene.ARM_JOINTS], 1]
        self.substeps = 10                  # sim steps per control tick (-> 50 Hz control)
        self.on_step = None                 # optional callback(robot) each control tick
        self.t = 0.0

    # --- state -----------------------------------------------------------------
    def reset(self, qpos_arm=None):
        mujoco.mj_resetData(self.m, self.d)
        q = scene.HOME_QPOS if qpos_arm is None else np.asarray(qpos_arm)
        self.d.qpos[self.arm_qadr] = q
        self.d.ctrl[self.arm_act] = q
        self.d.ctrl[self.grip_act] = scene.GRIPPER_OPEN
        mujoco.mj_forward(self.m, self.d)
        self.t = 0.0

    @property
    def arm_q(self) -> np.ndarray:
        return self.d.qpos[self.arm_qadr].copy()

    def tcp_pos(self) -> np.ndarray:
        return self.d.site_xpos[self.tcp_sid].copy()

    def tcp_mat(self) -> np.ndarray:
        return self.d.site_xmat[self.tcp_sid].reshape(3, 3).copy()

    def tcp_vel(self) -> np.ndarray:
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self.tcp_sid, v, 0)
        return v[3:]                        # linear part, world frame

    # --- low level -------------------------------------------------------------
    def step(self, n: int = 1):
        for _ in range(n):
            for _ in range(self.substeps):
                mujoco.mj_step(self.m, self.d)
            self.t += self.substeps * self.m.opt.timestep
            if self.on_step is not None:
                self.on_step(self)

    def set_arm_target(self, q):
        self.d.ctrl[self.arm_act] = np.clip(q, self._jlo, self._jhi)

    def gripper(self, opened: bool):
        self.d.ctrl[self.grip_act] = scene.GRIPPER_OPEN if opened else scene.GRIPPER_CLOSE

    def finger_gap(self) -> float:
        """Sum of both finger openings (0 closed .. 0.08 fully open)."""
        adr = [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)]
               for j in ("finger_joint1", "finger_joint2")]
        return float(self.d.qpos[adr[0]] + self.d.qpos[adr[1]])

    def grip_to_force(self, obj_body, target_N, gain=12.0, tol=0.12, settle_ticks=8,
                      max_ticks=140, max_step=7.0, approach_step=16.0, open_loop=False,
                      force_noise=None):
        """Closed-loop grip-FORCE regulator: modulate the gripper tendon ctrl so the
        MEASURED contact force on `obj_body` (mj_contactForce) tracks `target_N`.
        Grip force rises as ctrl falls, so ctrl -= gain * (target - measured); the per-tick
        change is rate-limited to `max_step` so the jaws close gently and don't overshoot
        (a slam spikes the transient force well past the target and would crack a fragile part).
        `open_loop` = the ablation arm: slam fully closed (max squeeze), no feedback.
        `force_noise` = (sigma_N, rng): Gaussian noise added ONLY to the value the CONTROLLER
        reads for its error term (a noisy force sensor); the returned peak and the contact gate
        use the TRUE force, so a noisier sensor degrades regulation honestly (the textbook
        noisy-estimate-vs-true-plant setup used for the domain-randomization robustness sweep).
        Returns the measured final/peak force, settle time, and tracking RMSE."""
        from . import measure as M
        dt = self.substeps * self.m.opt.timestep
        sigma, rng = force_noise if force_noise else (0.0, None)
        if open_loop:
            self.d.ctrl[self.grip_act] = scene.GRIPPER_CLOSE       # blind maximum squeeze
            peak = 0.0
            for _ in range(max_ticks):
                self.step(1)
                peak = max(peak, M.grasp_force(self.m, self.d, obj_body))
            return {"final_N": round(M.grasp_force(self.m, self.d, obj_body), 3),
                    "peak_N": round(peak, 3), "settle_s": None, "rmse_N": None}
        errs = []
        peak = 0.0
        settled_at = None
        consec = 0
        for tick in range(max_ticks):
            f_true = M.grasp_force(self.m, self.d, obj_body)
            peak = max(peak, f_true)                  # peak/crack always on the TRUE plant force
            f = f_true + (rng.normal(0.0, sigma) if sigma else 0.0)   # noisy value the loop regulates on
            err = target_N - f
            if f_true < 0.1:
                step = approach_step                 # not in contact yet: close gently to find it
            else:
                step = float(np.clip(gain * err, -max_step, max_step))   # in contact: rate-limited
            errs.append(err)
            self.d.ctrl[self.grip_act] = float(
                np.clip(self.d.ctrl[self.grip_act] - step, 0.0, scene.GRIPPER_OPEN))
            self.step(1)
            if f_true >= 0.1 and abs(err) < tol:     # only count "settled" once gripping
                consec += 1
                if consec >= settle_ticks and settled_at is None:
                    settled_at = tick
            else:
                consec = 0
        tail = errs[-30:] if len(errs) >= 30 else errs
        rmse = float(np.sqrt(np.mean([e * e for e in tail]))) if tail else 0.0
        return {"final_N": round(M.grasp_force(self.m, self.d, obj_body), 3),
                "peak_N": round(peak, 3),
                "settle_s": round(settled_at * dt, 2) if settled_at is not None else None,
                "rmse_N": round(rmse, 3)}

    def grip_track(self, obj_body, schedule, seg_ticks=45, gain=12.0, max_step=7.0):
        """Hold an already-grasped object and step the force SETPOINT through `schedule`
        (a list of target newtons), regulating on the measured mj_contactForce each tick and
        recording commanded vs measured force. Returns the trace plus per-segment settle time
        and steady-state RMSE and the whole-schedule tracking RMSE — the stepped-setpoint
        force-tracking benchmark the dexterous-hand entries report."""
        from . import measure as M
        dt = self.substeps * self.m.opt.timestep
        t, cmd, meas, segments = [], [], [], []
        tick = 0
        for target in schedule:
            seg, settled, consec = [], None, 0
            for k in range(seg_ticks):
                f = M.grasp_force(self.m, self.d, obj_body)
                step = float(np.clip(gain * (target - f), -max_step, max_step))
                self.d.ctrl[self.grip_act] = float(
                    np.clip(self.d.ctrl[self.grip_act] - step, 0.0, scene.GRIPPER_OPEN))
                self.step(1)
                fm = M.grasp_force(self.m, self.d, obj_body)
                t.append(round(tick * dt, 3)); cmd.append(target); meas.append(round(fm, 4))
                seg.append(fm)
                if abs(target - fm) < 0.1:
                    consec += 1
                    if consec >= 6 and settled is None:
                        settled = k
                else:
                    consec = 0
                tick += 1
            tail = seg[len(seg) // 2:]                     # steady-state = 2nd half of the segment
            segments.append({
                "target_N": target,
                "settle_s": round(settled * dt, 2) if settled is not None else None,
                "rmse_N": round(float(np.sqrt(np.mean([(target - x) ** 2 for x in tail]))), 4),
            })
        overall = float(np.sqrt(np.mean([(c - m) ** 2 for c, m in zip(cmd, meas)])))
        return {"t": t, "cmd": cmd, "meas": meas, "segments": segments,
                "overall_rmse_N": round(overall, 4)}

    # --- inverse kinematics ----------------------------------------------------
    def ik(self, target_pos, point_down=True, q_init=None, iters=160, tol=1.5e-3):
        """Damped-least-squares IK on a scratch MjData (does not disturb the sim).

        Solves for the 7 arm joints so the TCP reaches `target_pos`; if `point_down`
        the gripper z-axis is driven to face straight down (-z world) too.
        Returns (q, reached_bool).
        """
        d = mujoco.MjData(self.m)
        q = self.arm_q.copy() if q_init is None else np.asarray(q_init, float).copy()
        d.qpos[self.arm_qadr] = q
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        down = np.array([0.0, 0.0, -1.0])
        reached = False
        for _ in range(iters):
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            cur = d.site_xpos[self.tcp_sid]
            R = d.site_xmat[self.tcp_sid].reshape(3, 3)
            e_pos = np.asarray(target_pos) - cur
            if point_down:
                e_rot = np.cross(R[:, 2], down)     # align tool z with world -z
                err = np.concatenate([e_pos, 0.6 * e_rot])
            else:
                err = e_pos
            if np.linalg.norm(e_pos) < tol and (not point_down or np.linalg.norm(e_rot) < 0.03):
                reached = True
                break
            mujoco.mj_jacSite(self.m, d, jacp, jacr, self.tcp_sid)
            J = jacp[:, self.arm_dof] if not point_down else np.vstack(
                [jacp[:, self.arm_dof], jacr[:, self.arm_dof]])
            lam = 0.08
            JT = J.T
            dq = JT @ np.linalg.solve(J @ JT + (lam ** 2) * np.eye(J.shape[0]), err)
            dq = np.clip(dq, -0.3, 0.3)
            q = np.clip(q + dq, self._jlo, self._jhi)
            d.qpos[self.arm_qadr] = q
        return q, reached

    # --- motion primitives (closed on measured TCP) ----------------------------
    def move_to(self, target_pos, point_down=True, settle=120, reach_tol=8e-3):
        """Command IK target and step until the measured TCP arrives (or `settle` ticks)."""
        q, ok = self.ik(target_pos, point_down=point_down, q_init=self.arm_q)
        if not ok:
            return False
        self.set_arm_target(q)
        for _ in range(settle):
            self.step(1)
            if np.linalg.norm(self.tcp_pos() - np.asarray(target_pos)) < reach_tol:
                return True
        return np.linalg.norm(self.tcp_pos() - np.asarray(target_pos)) < reach_tol * 2

    def hold(self, ticks: int):
        for _ in range(ticks):
            self.step(1)

    def swipe(self, target, ticks: int, point_down=True):
        """Command a target and step WITHOUT settling — the TCP is still moving when
        it arrives, so it strikes whatever is in the way with real momentum.
        Used for putts and bowling rolls. Returns the TCP speed reached."""
        q, _ = self.ik(target, point_down=point_down, q_init=self.arm_q)
        self.set_arm_target(q)
        self.step(ticks)
        return float(np.linalg.norm(self.tcp_vel()))

    def pick(self, pos, approach=0.12, close_ticks=40, lift_h=0.16):
        """Top-down grasp at `pos`: open, descend, close, lift. Returns finger gap
        after lifting (a non-trivial gap means something is held)."""
        pos = np.asarray(pos, float)
        self.gripper(True)
        self.move_to(pos + [0, 0, approach], settle=130)
        self.move_to(pos, settle=120, reach_tol=6e-3)
        self.gripper(False)
        self.hold(close_ticks)
        self.move_to(pos + [0, 0, lift_h], settle=140)
        return self.finger_gap()

    def place(self, pos, approach=0.14, open_ticks=25, lift_h=0.16):
        """Top-down place at `pos`: move above, descend, open, lift away."""
        pos = np.asarray(pos, float)
        self.move_to(pos + [0, 0, approach], settle=140)
        self.move_to(pos, settle=130, reach_tol=6e-3)
        self.gripper(True)
        self.hold(open_ticks)
        self.move_to(pos + [0, 0, lift_h], settle=130)
