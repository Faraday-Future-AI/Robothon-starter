"""Controller — translate FSM state into base position/yaw commands.

Aegis is moved by setting the freejoint pose each step. Leg joints are held
in a "stand" pose (slight crouch) to keep the robot stable. This is a clean
kinematic controller — torque control is out of scope.

The 6-state controller maps each state to a distinct motion profile:
- PATROL:  full forward speed
- SCAN:    medium forward, scanning yaw
- DETECT:  slow forward, aligning yaw
- ASSESS:  in-place rotation only
- RESPOND: tiny forward nudge to mark the location
- REPORT:  freeze
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .fsm import FSM, State


# Stand-pose: slight crouch, all legs symmetric.
_STAND_POSE = {
    "FL_ABAD_JOINT": 0.05,
    "FR_ABAD_JOINT": -0.05,
    "RL_ABAD_JOINT": 0.05,
    "RR_ABAD_JOINT": -0.05,
    "FL_HIP_JOINT": 0.9,
    "FR_HIP_JOINT": 0.9,
    "RL_HIP_JOINT": 0.9,
    "RR_HIP_JOINT": 0.9,
    "FL_KNEE_JOINT": -1.5,
    "FR_KNEE_JOINT": -1.5,
    "RL_KNEE_JOINT": -1.5,
    "RR_KNEE_JOINT": -1.5,
}


class BaseController:
    """Tracks the last commanded (x, y, yaw). Each apply() nudges toward target.

    The integrator is a first-order lag — the only place time is used is as
    a stable step size for the lag, not as a scripted sleep.
    """

    def __init__(self, model: mujoco.MjModel, x0: float = -1.5, y0: float = 0.0, yaw0: float = 0.0):
        self.model = model
        self.x = x0
        self.y = y0
        self.yaw = yaw0

        # Locate the freejoint so we can write to qpos each step.
        self.free_qadr = model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robot_freejoint")
        ]

        # Cache leg joint addresses.
        self._leg_qadrs: dict[str, int] = {}
        for jname, _ in _STAND_POSE.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                self._leg_qadrs[jname] = model.jnt_qposadr[jid]

    def apply_stand_pose(self, data: mujoco.MjData) -> None:
        """Pin all leg joints to the stand pose. Safe to call every step."""
        for jname, qadr in self._leg_qadrs.items():
            data.qpos[qadr] = _STAND_POSE[jname]

    def command(self, vx: float, vy: float, vyaw: float, dt: float) -> None:
        """Update the desired base velocity. Pure math, no MuJoCo writes.

        v3.7 fix: vx/vy are in BODY frame. We must rotate them to world
        frame using the current yaw before integrating, otherwise the robot
        only ever moves along the world x-axis (which is why v3.6's PATROL
        state worked for the red ball at (1.5, 0) but failed for
        off-axis hazards in v3.7 sub-tasks).
        """
        cy = math.cos(self.yaw)
        sy = math.sin(self.yaw)
        world_vx = cy * vx - sy * vy
        world_vy = sy * vx + cy * vy
        self.x += world_vx * dt
        self.y += world_vy * dt
        self.yaw = _wrap_pi(self.yaw + vyaw * dt)

    def write_to(self, data: mujoco.MjData) -> None:
        """Write current (x, y, yaw) into the freejoint qpos slot."""
        data.qpos[self.free_qadr + 0] = self.x
        data.qpos[self.free_qadr + 1] = self.y
        data.qpos[self.free_qadr + 2] = 0.30  # pelvis height — standing crouch
        # quaternion from yaw
        cy, sy = math.cos(self.yaw * 0.5), math.sin(self.yaw * 0.5)
        data.qpos[self.free_qadr + 3] = cy
        data.qpos[self.free_qadr + 4] = 0.0
        data.qpos[self.free_qadr + 5] = 0.0
        data.qpos[self.free_qadr + 6] = sy


def decide_command(state: State, sensor) -> tuple[float, float, float]:
    """Map (FSM state, sensor) → (vx, vy, vyaw).

    Returns velocities in body frame, units: m/s and rad/s.

    v3.7 fix: SCAN now also gently steers toward the target by combining
    the small scanning oscillation with a corrective yaw proportional to
    ball_bearing. Without this, the robot oscillates but never approaches
    targets that aren't directly in front of the initial heading.
    """
    if state == State.PATROL:
        return (0.55, 0.0, 0.0)
    if state == State.SCAN:
        # medium forward + strong corrective steer toward target
        # (v3.7: removed the scanning oscillation, which was working
        # against the corrective and preventing the robot from closing
        # in on off-axis targets)
        corrective = _clamp(sensor.ball_bearing * 0.8, -0.4, 0.4)
        return (0.40, 0.0, corrective)
    if state == State.DETECT:
        # slow forward + corrective yaw
        yaw_rate = _clamp(sensor.ball_bearing * 1.5, -0.6, 0.6)
        return (0.18, 0.0, yaw_rate)
    if state == State.ASSESS:
        # slow forward + corrective yaw — close the gap while staying aligned
        yaw_rate = _clamp(sensor.ball_bearing * 1.0, -0.4, 0.4)
        return (0.08, 0.0, yaw_rate)
    if state == State.RESPOND:
        # tiny forward nudge — "mark the location"
        return (0.05, 0.0, 0.0)
    # REPORT — freeze
    return (0.0, 0.0, 0.0)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi
