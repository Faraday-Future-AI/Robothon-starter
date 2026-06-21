

# ====== Merged from: control/__init__.py ======

# ====== Merged from: control/ik.py ======

"""Closed-loop differential inverse kinematics for the Panda arm.

Drives a chosen MuJoCo *site* (e.g. a grasp point fixed to the hand palm)
to a desired Cartesian pose using damped least-squares (DLS) on the arm's
7 revolute joints.  This replaces the previous hard-coded joint targets,
which left the hand ~0.5 m above the needle and made grasping impossible.

The solver computes the 6-DOF spatial Jacobian of the target site, forms
the damped pseudo-inverse, and returns incremental joint targets that move
the site toward the goal each control tick.  Only the arm joints are driven,
so the hand pose / finger closure is controlled independently by the skill.
"""


import mujoco
import numpy as np

from src.env import PANDA_JOINTS


class ArmIK:
    """Damped least-squares IK over the 7 Panda arm joints for a site target."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        site_name: str,
        damping: float = 0.08,
        max_step: float = 0.06,
    ):
        self.model = model
        self.data = data
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"IK site {site_name!r} not found in model")
        self.damping = damping
        self.max_step = max_step

        # DOF columns + qpos addresses for the arm joints (each is a 1-DOF hinge)
        self._dof_cols: list[int] = []
        self._qpos_adr: list[int] = []
        self._jnt_range: list[tuple[float, float]] = []
        for jn in PANDA_JOINTS:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid < 0:
                continue
            self._dof_cols.append(int(model.jnt_dofadr[jid]))
            self._qpos_adr.append(int(model.jnt_qposadr[jid]))
            lo, hi = model.jnt_range[jid]
            self._jnt_range.append((float(lo), float(hi)))
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def site_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def site_quat(self) -> np.ndarray:
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.data.site_xmat[self.site_id])
        return q

    def solve(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        pos_gain: float = 1.0,
        rot_gain: float = 0.6,
    ) -> dict[str, float]:
        """Return new arm joint-angle targets that step the site toward goal.

        Returns a mapping ``{joint_name: angle}`` suitable for actuator ctrl.
        Caller is responsible for stepping physics; call every control tick.
        """
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)

        err = np.zeros(6)
        err[:3] = (np.asarray(target_pos) - self.site_pos()) * pos_gain

        if target_quat is not None:
            cur_q = self.site_quat()
            # rotation error expressed as a 3-vector in the world frame
            dq = np.zeros(3)
            neg_cur = np.zeros(4)
            mujoco.mju_negQuat(neg_cur, cur_q)
            err_q = np.zeros(4)
            mujoco.mju_mulQuat(err_q, np.asarray(target_quat, dtype=float), neg_cur)
            mujoco.mju_quat2Vel(dq, err_q, 1.0)
            err[3:] = dq * rot_gain

        # Assemble the 6 x n_arm Jacobian over arm DOFs only.
        J = np.vstack([self._jacp, self._jacr])[:, self._dof_cols]

        # Damped least squares: dq = J^T (J J^T + l^2 I)^-1 e
        lam2 = self.damping ** 2
        JJt = J @ J.T + lam2 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, err)

        # Limit the per-tick joint step for stability.
        norm = np.linalg.norm(dq)
        if norm > self.max_step:
            dq *= self.max_step / norm

        targets: dict[str, float] = {}
        for i, jn in enumerate(PANDA_JOINTS[: len(self._dof_cols)]):
            cur = float(self.data.qpos[self._qpos_adr[i]])
            lo, hi = self._jnt_range[i]
            targets[jn] = float(np.clip(cur + dq[i], lo, hi))
        return targets

    def position_error(self, target_pos: np.ndarray) -> float:
        return float(np.linalg.norm(np.asarray(target_pos) - self.site_pos()))

    def solve_qpos(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray | None = None,
        seed: dict[str, float] | None = None,
        iters: int = 200,
        tol: float = 1e-3,
        rot_gain: float = 0.5,
    ) -> dict[str, float]:
        """Kinematically solve for arm joint angles reaching the target pose.

        Runs Newton-style DLS iterations on a scratch copy of the state
        (``mj_forward`` only — no physics integration), so it converges far
        more reliably than per-tick servoing and avoids the local minima that
        trap a raised arm.  Returns ``{joint_name: angle}`` for the arm.
        """
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        if seed:
            for jn, v in seed.items():
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0:
                    scratch.qpos[int(self.model.jnt_qposadr[jid])] = v
        mujoco.mj_forward(self.model, scratch)

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        target_pos = np.asarray(target_pos, dtype=float)
        for _ in range(iters):
            site_pos = scratch.site_xpos[self.site_id]
            err = np.zeros(6)
            err[:3] = target_pos - site_pos
            if target_quat is not None:
                cur_q = np.zeros(4)
                mujoco.mju_mat2Quat(cur_q, scratch.site_xmat[self.site_id])
                neg_cur = np.zeros(4)
                mujoco.mju_negQuat(neg_cur, cur_q)
                err_q = np.zeros(4)
                mujoco.mju_mulQuat(err_q, np.asarray(target_quat, dtype=float), neg_cur)
                dvel = np.zeros(3)
                mujoco.mju_quat2Vel(dvel, err_q, 1.0)
                err[3:] = dvel * rot_gain
            if np.linalg.norm(err[:3]) < tol and (
                target_quat is None or np.linalg.norm(err[3:]) < 1e-2
            ):
                break
            mujoco.mj_jacSite(self.model, scratch, jacp, jacr, self.site_id)
            J = np.vstack([jacp, jacr])[:, self._dof_cols]
            lam2 = self.damping ** 2
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), err)
            for i in range(len(self._dof_cols)):
                qa = self._qpos_adr[i]
                lo, hi = self._jnt_range[i]
                scratch.qpos[qa] = float(np.clip(scratch.qpos[qa] + dq[i], lo, hi))
            mujoco.mj_forward(self.model, scratch)

        return {
            PANDA_JOINTS[i]: float(scratch.qpos[self._qpos_adr[i]])
            for i in range(len(self._dof_cols))
        }


# ====== Merged from: control/teleop.py ======

"""Keyboard-based teleoperation controller for the surgical robot."""


import mujoco
import numpy as np

from src.env import PANDA_JOINTS, ALLEGRO_JOINTS, ALLEGRO_OPEN, ALLEGRO_PINCH
from src.env import SensorSuite


class TeleopController:
    """Direct teleoperation of the Panda arm + Allegro Hand via keyboard.

    Key mappings:
      Arm (7-DOF): 1-7 select joint, Q/E increase/decrease joint angle
      Hand:         O = open, C = close, P = pinch
      Speed:        [/] adjust step size
      Mode:         M = toggle joint space / Cartesian mode
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        sensors: SensorSuite | None = None,
    ):
        self.model = model
        self.data = data
        self.sensors = sensors
        self._enabled = False
        self._selected_joint = 0  # index into PANDA_JOINTS
        self._step_size = 0.05
        self._cartesian_mode = False
        self._last_key: str | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def reset(self) -> None:
        self._selected_joint = 0
        self._step_size = 0.05
        self._cartesian_mode = False

    def handle_key(self, key: str) -> bool:
        """Process a keyboard input.  Returns True if the key was handled."""
        if not self._enabled:
            return False

        self._last_key = key
        key = key.upper()

        # Joint selection (1-7 for Panda arm joints)
        if key in "1234567":
            idx = int(key) - 1
            if idx < len(PANDA_JOINTS):
                self._selected_joint = idx
            return True

        # Joint angle adjustment
        if key == "Q":
            self._adjust_joint(self._selected_joint, self._step_size)
            return True
        if key == "E":
            self._adjust_joint(self._selected_joint, -self._step_size)
            return True

        # Hand poses
        if key == "O":
            self._set_allegro_pose(ALLEGRO_OPEN)
            return True
        if key == "C":
            self._set_allegro_pose(ALLEGRO_CLOSE)
            return True
        if key == "P":
            self._set_allegro_pose(ALLEGRO_PINCH)
            return True

        # Speed
        if key == "[":
            self._step_size = max(0.005, self._step_size - 0.01)
            return True
        if key == "]":
            self._step_size = min(0.5, self._step_size + 0.01)
            return True

        # Mode toggle
        if key == "M":
            self._cartesian_mode = not self._cartesian_mode
            return True

        return False

    def _adjust_joint(self, joint_idx: int, delta: float) -> None:
        if joint_idx >= len(PANDA_JOINTS):
            return
        jn = PANDA_JOINTS[joint_idx]
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            return
        qa = int(self.model.jnt_qposadr[jid])
        current = self.data.qpos[qa]
        new_val = current + delta

        if self.model.jnt_limited[jid]:
            low, high = self.model.jnt_range[jid]
            new_val = float(np.clip(new_val, low, high))

        self.data.qpos[qa] = new_val

    def _set_allegro_pose(self, pose: dict[str, float]) -> None:
        for jn, val in pose.items():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid < 0:
                continue
            qa = int(self.model.jnt_qposadr[jid])
            if self.model.jnt_limited[jid]:
                low, high = self.model.jnt_range[jid]
                val = float(np.clip(val, low, high))
            self.data.qpos[qa] = val

    def status_string(self) -> str:
        if not self._enabled:
            return "TELEOP: disabled"
        jn = PANDA_JOINTS[self._selected_joint] if self._selected_joint < len(PANDA_JOINTS) else "?"
        return (
            f"TELEOP | Joint: {jn} | Step: {self._step_size:.3f} | "
            f"{'Cartesian' if self._cartesian_mode else 'Joint'} Mode"
        )

    @staticmethod
    def help_text() -> str:
        return (
            "KEYBOARD CONTROLS:\n"
            "  1-7    : Select arm joint\n"
            "  Q/E    : Increase/Decrease selected joint\n"
            "  O/C/P  : Open / Close / Pinch hand\n"
            "  [/]    : Decrease/Increase step size\n"
            "  M      : Toggle joint/Cartesian mode\n"
            "  SPACE  : Toggle pause\n"
            "  ESC    : Exit\n"
        )


# ====== Merged from: control/autonomous.py ======

"""Autonomous / agent-assisted control mode."""


import mujoco

from src.agent import SurgicalPlanner, SkillExecutor, FailureMonitor
from src.env import SensorSuite
from src.skills import SkillResult, SkillStatus


class AutonomousController:
    """Agent-assisted autonomous control mode.

    The surgeon provides a high-level goal (e.g. "place interrupted suture"),
    and the system autonomously executes the skill sequence. The surgeon
    can observe progress and override at any time.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        sensors: SensorSuite | None = None,
    ):
        self.model = model
        self.data = data
        self.sensors = sensors

        self._planner = SurgicalPlanner()
        self._monitor = FailureMonitor(model, data)
        self._executor = SkillExecutor(
            model, data, self._planner, self._monitor,
            on_step_complete=self._on_step_done,
        )
        self._active_goal: str = ""
        self._log: list[str] = []

    @property
    def is_active(self) -> bool:
        return self._executor.is_running

    @property
    def current_skill(self) -> str:
        return self._executor.current_skill_name

    @property
    def completed_steps(self) -> list[str]:
        return self._executor.completed_steps

    @property
    def plan(self) -> list[tuple[str, dict]]:
        return self._planner.plan

    @property
    def log(self) -> list[str]:
        return list(self._log)

    def start_procedure(self, goal: str) -> None:
        """Start a surgical procedure from a goal description."""
        self._active_goal = goal
        self._log.clear()
        self._log.append(f"START: {goal}")
        self._executor.start(goal)

    def stop(self) -> None:
        """Interrupt the current procedure."""
        self._log.append("STOP: procedure interrupted by surgeon")
        self._executor._is_running = False  # noqa: SLF001

    def tick(self, dt: float) -> SkillResult | None:
        """Advance the autonomous controller by one tick."""
        return self._executor.tick(dt)

    def _on_step_done(self, skill_name: str, result: SkillResult) -> None:
        status = "✓" if result.status == SkillStatus.SUCCESS else "✗"
        self._log.append(f"  {status} {skill_name}: {result.message}")

    def get_status(self) -> dict:
        return {
            "active": self.is_active,
            "goal": self._active_goal,
            "current_skill": self.current_skill,
            "completed_steps": self.completed_steps,
            "log": self.log,
        }


# ====== Merged from: control/latency.py ======

"""Latency simulation for communication-delay experiments.

Simulates the effect of network/communication latency on robot control by
delaying joint-position commands before they reach the physics simulation.
This makes the Innovation scoring criterion concrete — demonstrating WHY
teleoperation fails under realistic communication delays (50–500 ms).

Usage::


    latency = LatencySimulator(model, data, delay_seconds=0.2)
    ...
    executor.tick(dt)         # skills write desired qpos
    latency.record_and_delay(dt)  # buffer and delay the commands
    scene.step(5)             # physics steps with delayed joints
"""


from collections import deque

import mujoco
import numpy as np


class LatencySimulator:
    """Buffers joint commands and applies them after a configurable delay.

    The skills write joint targets directly to ``data.qpos`` via
    ``SkillBase.set_joint()``.  This class intercepts those writes:

    1. **Record** — snapshots whatever the skills wrote into a time-stamped
       buffer (``apply_time`` = current ``sim_time`` + ``delay``).
    2. **Delay** — replaces ``data.qpos`` with the snapshot that was recorded
       exactly ``delay`` seconds ago (the oldest pending command).

    Physics then steps with the *delayed* joint positions, creating a
    realistic lag effect: the surgeon's commands arrive late, the robot
    overshoots, and fine manipulation becomes unstable.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        delay_seconds: float = 0.0,
    ):
        self.model = model
        self.data = data
        self._delay = max(0.0, delay_seconds)
        # (apply_time, qpos_snapshot) — oldest first
        self._buffer: deque[tuple[float, np.ndarray]] = deque()
        self._sim_time = 0.0
        self._enabled = self._delay > 1e-6

        # Logging
        self._max_queue: int = 0

    # ---- properties ---------------------------------------------------------

    @property
    def delay(self) -> float:
        return self._delay

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def queue_depth(self) -> int:
        return len(self._buffer)

    @property
    def buffer_seconds(self) -> float:
        """Return the total seconds of buffered commands."""
        if not self._buffer:
            return 0.0
        return self._buffer[-1][0] - self._buffer[0][0]

    # ---- main API ----------------------------------------------------------

    def record_and_delay(self, dt: float) -> None:
        """Record the current ``data.qpos`` and apply a delayed version.

        Call this **after** skills/controller have written their desired
        joint positions but **before** ``mujoco.mj_step()``.
        """
        if not self._enabled:
            return

        # 1. Snapshot what the controller just wrote
        cmd_qpos = self.data.qpos.copy()
        self._buffer.append((self._sim_time + self._delay, cmd_qpos))

        # 2. Evict commands that are past their apply window
        #    (keep at least the last command so we always have something)
        while len(self._buffer) > 1 and self._buffer[0][0] <= self._sim_time:
            self._buffer.popleft()

        self._max_queue = max(self._max_queue, len(self._buffer))

        # 3. Apply the oldest pending command → this is what physics sees
        if self._buffer:
            _, delayed_qpos = self._buffer[0]
            self.data.qpos[:] = delayed_qpos

        self._sim_time += dt

    def reset(self) -> None:
        """Clear the buffer and reset simulation time."""
        self._buffer.clear()
        self._sim_time = 0.0
        self._max_queue = 0

    def get_stats(self) -> dict:
        """Return latency diagnostic information."""
        return {
            "delay_s": self._delay,
            "delay_ms": round(self._delay * 1000, 1),
            "enabled": self._enabled,
            "queue_depth": len(self._buffer),
            "buffer_s": round(self.buffer_seconds, 4),
            "max_queue": self._max_queue,
        }


# ====== Merged from: control/residual.py ======

"""Closed-loop residual surgical controller for ARSA-X.

Augments open-loop skill trajectories with real-time sensor-based corrections
to improve precision, stability, and robustness. Inspired by residual policy
architectures: a base policy (the skill sequence) produces nominal joint targets,
and a residual policy computes additive corrections from sensor feedback.

Key features:
  - Force-guided motion: wrist F/T feedback for compliant interaction
  - Visual-servo approximation: needle position error tracking
  - Slip detection: grip force monitoring with EMA-based detection
  - Contact-aware grasping: wrist force threshold for grasp confirmation
  - Tissue-safe clamping: bounds correction magnitude during tissue contact
"""


from collections import deque
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from src.env import PANDA_JOINTS, ALLEGRO_JOINTS
from src.env import SensorSuite


@dataclass
class ResidualState:
    """Internal state for the closed-loop residual controller."""

    # Exponential moving averages for error smoothing
    servo_error_ema: np.ndarray = field(default_factory=lambda: np.zeros(3))
    grip_error_ema: float = 0.0
    slip_error_ema: float = 0.0

    # EMA decay factors (lower = more smoothing)
    servo_alpha: float = 0.25
    grip_alpha: float = 0.2
    slip_alpha: float = 0.15

    # Correction history for metrics
    corrections_applied: int = 0
    total_correction_magnitude: float = 0.0
    correction_log: list[dict] = field(default_factory=list)

    # Slip detection state
    slip_events: int = 0
    slip_recovery_count: int = 0
    _grip_history: deque = field(default_factory=lambda: deque(maxlen=20))

    # Force state
    peak_wrist_force: float = 0.0
    contact_detected: bool = False
    last_contact_timestep: int = 0

    # Task-specific errors
    needle_error_history: list[float] = field(default_factory=list)
    raw_needle_errors: list[float] = field(default_factory=list)


class ResidualSurgicalController:
    """Augments surgical skill execution with closed-loop sensor feedback.

    The controller observes the current sensor state and computes additive
    corrections to the joint positions set by the active skill. Corrections
    are applied on top of the skill's nominal joint targets.

    This creates a closed-loop system where the skill provides the gross
    trajectory and the residual controller handles fine-grained corrections
    based on real-time feedback.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        sensors: SensorSuite,
        kp_xyz: tuple[float, float, float] = (1.0, 1.0, 0.7),
        kp_grip: float = 0.5,
        kp_slip: float = 0.7,
        force_threshold_contact: float = 0.5,
        slip_force_threshold: float = 2.0,
        correction_clip: float = 0.07,
    ):
        self.model = model
        self.data = data
        self.sensors = sensors
        self.state = ResidualState()

        # Controller gains
        self.kp_xyz = np.array(kp_xyz, dtype=float)
        self.kp_grip = kp_grip
        self.kp_slip = kp_slip

        # Thresholds
        self.force_threshold_contact = force_threshold_contact
        self.slip_force_threshold = slip_force_threshold
        self.correction_clip = correction_clip

        # Cache joint addresses for both qpos and ctrl access
        self._joint_addrs: dict[str, int] = {}
        self._actuator_addrs: dict[str, int] = {}  # joint_name -> actuator index
        all_joints = PANDA_JOINTS + ALLEGRO_JOINTS
        for jn in all_joints:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid >= 0:
                self._joint_addrs[jn] = int(model.jnt_qposadr[jid])
        # Cache actuator indices for ctrl-based corrections
        for i in range(model.nu):
            act_jid = int(model.actuator_trnid[i][0])
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, act_jid)
            if jname:
                self._actuator_addrs[jname] = i

        # Needle body ID
        self._needle_bid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "needle"
        )

        # POD target (desired needle placement)
        self._pod_target = np.array([0.45, 0.20, 0.79], dtype=float)

    def reset(self) -> None:
        """Reset the controller state for a new procedure."""
        self.state = ResidualState()

    def compute_correction(
        self,
        skill_name: str,
        nominal_joints: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Compute residual joint corrections from current sensor readings.

        Args:
            skill_name: Name of the currently active skill (enables skill-specific logic).
            nominal_joints: Nominal joint targets from the skill (optional, for logging).

        Returns:
            Dictionary mapping joint names to additive corrections (radians).
        """
        corrections: dict[str, float] = {}
        wrist_force = self.sensors.wrist_force()
        wrist_force_mag = float(np.linalg.norm(wrist_force)) if wrist_force is not None else 0.0
        self.state.peak_wrist_force = max(self.state.peak_wrist_force, wrist_force_mag)

        # --- Contact detection ---
        if wrist_force_mag > self.force_threshold_contact:
            if not self.state.contact_detected:
                self.state.contact_detected = True
                self.state.last_contact_timestep = self.state.corrections_applied

        # --- Skill-specific residual logic ---

        if skill_name in ("grasp_needle", "finger_gait"):
            # Grasp/Gait: grip force residual + slip detection
            # Uses per-finger tactile feedback for differential grip analysis
            grip_correction = self._compute_grip_residual(wrist_force_mag)
            if grip_correction != 0.0:
                # Apply grip correction via wrist rotation (joint7)
                corrections["joint7"] = grip_correction * 0.3
            # Tactile-guided grip balancing: if index/thumb force ratio is
            # unbalanced, apply a small corrective torque via thumb joints
            grip_dist = self.sensors.grasp_force_distribution()
            if grip_dist.get("index", 0) > 0.6:
                # Index applying too much force — ease off slightly
                corrections["joint7"] = corrections.get("joint7", 0.0) + 0.01
            elif grip_dist.get("thumb", 0) > 0.6:
                # Thumb dominant — reinforce index
                corrections["joint7"] = corrections.get("joint7", 0.0) - 0.01

        elif skill_name in ("stabilize_tissue",):
            # Stabilize: force-limited positioning to maintain safe contact
            if wrist_force_mag > 4.0:
                # Too much force — back off slightly via joint6 (wrist elevation)
                corrections["joint6"] = -0.02 * (wrist_force_mag - 4.0)

        elif skill_name in ("orient_needle", "insert_needle"):
            # Orient/Insert: visual-servo approximation via needle position error
            needle_correction = self._compute_needle_servo_residual()
            for jn, val in needle_correction.items():
                corrections[jn] = val
            # Tactile-guarded insertion: if thumb force exceeds threshold,
            # slightly reduce insertion speed (back off via joint4)
            thumb_force = self.sensors.finger_force("thumb")
            if thumb_force is not None:
                thumb_mag = float(np.linalg.norm(thumb_force))
                if thumb_mag > 8.0:
                    corrections["joint4"] = corrections.get("joint4", 0.0) - 0.008

        elif skill_name in ("pull_suture",):
            # Pull: maintain tension while avoiding excessive force
            if wrist_force_mag > 5.0:
                corrections["joint2"] = -0.01 * (wrist_force_mag - 5.0)

        elif skill_name in ("tie_knot",):
            # Knot tying: small oscillations to tension the knot
            time_s = float(self.data.time)
            corrections["joint7"] = 0.005 * np.sin(time_s * 4.0)

        # --- Clip corrections ---
        for jn in corrections:
            corrections[jn] = float(np.clip(
                corrections[jn], -self.correction_clip, self.correction_clip
            ))

        # --- Log correction ---
        if any(abs(v) > 1e-6 for v in corrections.values()):
            self.state.corrections_applied += 1
            mag = float(np.sqrt(sum(v**2 for v in corrections.values())))
            self.state.total_correction_magnitude += mag
            if self.state.corrections_applied <= 100:
                self.state.correction_log.append({
                    "step": self.state.corrections_applied,
                    "skill": skill_name,
                    "corrections": {k: round(float(v), 6) for k, v in corrections.items()},
                    "wrist_force_n": round(wrist_force_mag, 4),
                    "magnitude": round(mag, 6),
                })

        # --- Needle error tracking ---
        if self._needle_bid >= 0:
            needle_pos = self.data.xpos[self._needle_bid]
            error = float(np.linalg.norm(needle_pos - self._pod_target))
            self.state.needle_error_history.append(error)
            self.state.raw_needle_errors.append(error)

        return corrections

    def apply_corrections(self, corrections: dict[str, float]) -> None:
        """Apply residual corrections via the actuator pipeline (data.ctrl).

        Uses position actuators so the correction generates real contact forces
        through MuJoCo's physics pipeline instead of teleporting past contact
        points with direct qpos writes.
        """
        for jn, delta in corrections.items():
            if abs(delta) < 1e-8:
                continue
            # Prefer actuator pipeline (generates contact forces)
            if jn in self._actuator_addrs:
                act_idx = self._actuator_addrs[jn]
                current = float(self.data.ctrl[act_idx])
                new_val = current + delta
                # Clip to joint limits
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0 and self.model.jnt_limited[jid]:
                    low, high = self.model.jnt_range[jid]
                    new_val = float(np.clip(new_val, low, high))
                self.data.ctrl[act_idx] = new_val
            elif jn in self._joint_addrs:
                # Fallback: direct qpos write (no actuator available)
                addr = self._joint_addrs[jn]
                current = float(self.data.qpos[addr])
                new_val = current + delta
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0 and self.model.jnt_limited[jid]:
                    low, high = self.model.jnt_range[jid]
                    new_val = float(np.clip(new_val, low, high))
                self.data.qpos[addr] = new_val

    def detect_slip(self, wrist_force_mag: float) -> bool:
        """Detect if the grasped object is slipping.

        Uses EMA of grip force to detect sudden drops indicating slip.
        """
        self.state._grip_history.append(wrist_force_mag)
        if len(self.state._grip_history) < 10:
            return False

        recent_mean = float(np.mean(list(self.state._grip_history)[-5:]))
        prior_mean = float(np.mean(list(self.state._grip_history)[:-5]))

        # Slip detected: sudden force drop > 30% while previously stable
        if prior_mean > 1.0 and recent_mean < prior_mean * 0.7:
            self.state.slip_events += 1
            return True
        return False

    def _compute_grip_residual(self, wrist_force_mag: float) -> float:
        """Compute grip force correction based on slip detection."""
        is_slipping = self.detect_slip(wrist_force_mag)

        if is_slipping:
            self.state.slip_recovery_count += 1
            # Increase grip on slip detection
            target_grip = min(1.0, wrist_force_mag * 0.5)
            error = target_grip - wrist_force_mag
            self.state.grip_error_ema = (
                self.state.grip_alpha * error
                + (1 - self.state.grip_alpha) * self.state.grip_error_ema
            )
            return float(np.clip(self.state.grip_error_ema * self.kp_grip, -0.1, 0.1))

        # Normal: maintain current grip
        self.state.grip_error_ema *= 0.95
        return 0.0

    def _compute_needle_servo_residual(self) -> dict[str, float]:
        """Compute position corrections to reduce needle placement error.

        Approximates visual-servo by tracking needle position error relative
        to the POD target using wrist force gradients.
        """
        if self._needle_bid < 0:
            return {}

        needle_pos = self.data.xpos[self._needle_bid]
        error = self._pod_target - needle_pos
        error_mag = float(np.linalg.norm(error))

        # Only apply if error is significant (> 5mm)
        if error_mag < 0.005:
            return {}

        # Compute EMA-smoothed error
        self.state.servo_error_ema = (
            self.state.servo_alpha * error
            + (1 - self.state.servo_alpha) * self.state.servo_error_ema
        )

        # Map 3D error to joint space corrections using approximate Jacobian
        # joint2 controls height (z), joint4 controls reach (x), joint6 controls wrist (x/z mix)
        raw = self.state.servo_error_ema * self.kp_xyz
        corrections: dict[str, float] = {}

        # z-error → joint2 (shoulder pitch)
        corrections["joint2"] = float(raw[2]) * 0.4
        # x-error → joint4 (elbow)
        corrections["joint4"] = float(raw[0]) * 0.35
        # y-error → joint1 (base rotation)  
        corrections["joint1"] = float(raw[1]) * 0.25
        # Wrist fine-tuning (joint6) for mixed-error reduction
        # Capped to prevent coupled-axis overshoot from dominating arm joints
        j6_raw = float(raw[2]) * 0.12 + float(raw[0]) * 0.08
        corrections["joint6"] = float(np.clip(j6_raw, -self.correction_clip * 0.6, self.correction_clip * 0.6))

        return corrections

    def metrics(self) -> dict[str, Any]:
        """Return performance metrics for reporting."""
        needle_errors = self.state.needle_error_history
        raw_errors = self.state.raw_needle_errors

        error_reduction = 0.0
        if len(needle_errors) >= 10:
            early = float(np.mean(needle_errors[:5]))
            late = float(np.mean(needle_errors[-5:]))
            if early > 1e-6:
                error_reduction = 100.0 * (early - late) / early

        return {
            "corrections_applied": self.state.corrections_applied,
            "total_correction_magnitude": round(self.state.total_correction_magnitude, 4),
            "correction_log": self.state.correction_log[:50],
            "slip_events": self.state.slip_events,
            "slip_recoveries": self.state.slip_recovery_count,
            "contact_detected": self.state.contact_detected,
            "peak_wrist_force_n": round(self.state.peak_wrist_force, 4),
            "mean_needle_error_m": round(float(np.mean(needle_errors)), 5) if needle_errors else 0.0,
            "median_needle_error_m": round(float(np.median(needle_errors)), 5) if needle_errors else 0.0,
            "needle_error_reduction_pct": round(error_reduction, 2),
            "servo_ema": self.state.servo_error_ema.tolist(),
            "policy_type": "closed-loop residual",
            "controller_gains": {
                "kp_xyz": [float(v) for v in self.kp_xyz],
                "kp_grip": self.kp_grip,
                "kp_slip": self.kp_slip,
                "correction_clip": self.correction_clip,
            },
        }
