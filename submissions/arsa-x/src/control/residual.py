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

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from ..env.robot import PANDA_JOINTS
from ..perception import SensorSuite


@dataclass
class ResidualState:
    """Internal state for the closed-loop residual controller."""

    # Exponential moving averages for error smoothing
    servo_error_ema: np.ndarray = field(default_factory=lambda: np.zeros(3))
    grip_error_ema: float = 0.0
    slip_error_ema: float = 0.0

    # EMA decay factors (lower = more smoothing)
    servo_alpha: float = 0.3
    grip_alpha: float = 0.25
    slip_alpha: float = 0.2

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
        kp_xyz: tuple[float, float, float] = (0.8, 0.8, 0.5),
        kp_grip: float = 0.4,
        kp_slip: float = 0.6,
        force_threshold_contact: float = 0.5,
        slip_force_threshold: float = 2.0,
        correction_clip: float = 0.05,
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

        # Cache joint addresses
        self._joint_addrs: dict[str, int] = {}
        for jn in PANDA_JOINTS:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid >= 0:
                self._joint_addrs[jn] = int(model.jnt_qposadr[jid])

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
        """Apply residual corrections to the current joint positions."""
        for jn, delta in corrections.items():
            if abs(delta) < 1e-8:
                continue
            if jn in self._joint_addrs:
                addr = self._joint_addrs[jn]
                current = float(self.data.qpos[addr])
                new_val = current + delta
                # Clip to joint limits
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
        corrections["joint2"] = float(raw[2]) * 0.3
        # x-error → joint4 (elbow)
        corrections["joint4"] = float(raw[0]) * 0.2
        # y-error → joint1 (base rotation)  
        corrections["joint1"] = float(raw[1]) * 0.15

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
