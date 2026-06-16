"""Closed-loop in-hand reorientation controller for the LEAP hand.

Pipeline (a small state machine):

    SETTLE  -> let the object drop into the finger cage
    GRASP   -> close each finger independently until contact force is sensed
    REORIENT-> spin the object about the world +z axis to a target yaw, using
               operational-space (Jacobian) fingertip control with periodic
               finger-gaiting regrasps
    HOLD     -> freeze the grasp and (optionally) apply a perturbation to test
               grip stability

The controller is pure feedback: every actuator target is derived from sensed
object pose/velocity and per-finger contact forces. There are no scripted joint
trajectories — contrast the starter demos, which replay a fixed pose animation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import mujoco
import numpy as np

from .hand import FINGERS, HandModel


class Phase(str, Enum):
    SETTLE = "settle"
    GRASP = "grasp"
    REORIENT = "reorient"
    HOLD = "hold"
    DONE = "done"


# Pre-grasp pose: fingers slightly bent to form an open cage above the palm,
# thumb swung in to oppose. (joint name -> target angle, rad)
PRE_GRASP: dict[str, float] = {
    "if_mcp": 0.0, "if_rot": 0.0, "if_pip": 0.15, "if_dip": 0.15,
    "mf_mcp": 0.0, "mf_rot": 0.0, "mf_pip": 0.15, "mf_dip": 0.15,
    "rf_mcp": 0.0, "rf_rot": 0.0, "rf_pip": 0.15, "rf_dip": 0.15,
    "th_cmc": 1.3, "th_axl": 0.2, "th_mcp": 0.3, "th_ipl": 0.3,
}

# Per-control-step flexion increments used to close each finger during GRASP.
# Small so the grip creeps shut and the contact-force check can halt each
# finger the instant it presses on the object.
CLOSE_DIR: dict[str, dict[str, float]] = {
    "index": {"if_mcp": 0.0008, "if_pip": 0.0030, "if_dip": 0.0020},
    "middle": {"mf_mcp": 0.0, "mf_pip": 0.0030, "mf_dip": 0.0020},
    "ring": {"rf_mcp": -0.0005, "rf_pip": 0.0030, "rf_dip": 0.0020},
    "thumb": {"th_cmc": 0.0005, "th_mcp": 0.0032, "th_ipl": 0.0022},
}


@dataclass
class Config:
    target_yaw_deg: float = 10.0          # commanded reorientation about +z
    yaw_tol_deg: float = 4.0              # success tolerance
    settle_steps: int = 250
    grasp_steps: int = 900
    reorient_steps: int = 2500
    hold_steps: int = 600
    contact_force_thresh: float = 0.6     # N, "finger is touching"
    grasp_force_target: float = 8.0       # N, desired per-finger grip (traction)
    # reorient gains (PD on object yaw -> commanded spin rate)
    yaw_kp: float = 2.2                   # object-yaw error -> spin rate
    yaw_kd: float = 0.25                  # damping on object spin (kills overshoot)
    spin_rate_max: float = 1.5            # rad/s cap on commanded object spin
    radial_gain: float = 0.015            # inward/outward grip-regulation rate (m/s)
    drive_gain: float = 3.0               # lead factor on joint targets vs soft actuators
    dls_damping: float = 0.02             # damped-least-squares lambda
    gait_travel_cap_deg: float = 40.0     # per-finger tangential travel before regrasp
    perturb: bool = True                  # apply a lateral shove during HOLD (grip-stability test)
    perturb_force: float = 1.5            # N, lateral shove during HOLD (~3.4x object weight)


def _wrap(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class StepLog:
    t: float
    phase: str
    yaw_deg: float
    yaw_err_deg: float
    obj_z: float
    contacts: dict[str, float]
    n_contact: int


@dataclass
class Controller:
    hand: HandModel
    cfg: Config = field(default_factory=Config)

    def __post_init__(self) -> None:
        self.model = self.hand.model
        self.dt = float(self.model.opt.timestep)
        self.phase = Phase.SETTLE
        self.step_in_phase = 0
        self.ctrl_target: dict[str, float] = dict(PRE_GRASP)
        self.frozen: dict[str, bool] = {f: False for f in FINGERS}
        self.grasp_fingers: list[str] = []
        self.start_yaw = 0.0
        self.target_yaw = 0.0
        # per-finger accumulated *actual* object rotation (rad) since last regrasp
        self.gait_travel: dict[str, float] = {f: 0.0 for f in FINGERS}
        self.prev_yaw: float | None = None
        self.regrasping: dict[str, int] = {f: 0 for f in FINGERS}  # >0 = lifting countdown
        self.perturbing = False
        self.log: list[StepLog] = []

    # -- low level ---------------------------------------------------------
    def _apply_targets(self, data: mujoco.MjData) -> None:
        for finger, joints in FINGERS.items():
            for k, j in enumerate(joints):
                if j in self.ctrl_target:
                    aid = self.hand.finger_act[finger][k]
                    lo, hi = self.model.actuator_ctrlrange[aid]
                    data.ctrl[aid] = float(np.clip(self.ctrl_target[j], lo, hi))

    def reset(self, data: mujoco.MjData) -> None:
        mujoco.mj_resetData(self.model, data)
        for finger, joints in FINGERS.items():
            for k, j in enumerate(joints):
                if j in PRE_GRASP:
                    data.qpos[self.hand.finger_qadr[finger][k]] = PRE_GRASP[j]
        self._apply_targets(data)
        mujoco.mj_forward(self.model, data)
        self.target_yaw = np.deg2rad(self.cfg.target_yaw_deg)

    # -- phases ------------------------------------------------------------
    def _do_grasp(self, data: mujoco.MjData) -> None:
        contacts = self.hand.fingertip_contacts(data)
        for finger, deltas in CLOSE_DIR.items():
            if contacts[finger] >= self.cfg.grasp_force_target:
                self.frozen[finger] = True
            if not self.frozen[finger]:
                for j, d in deltas.items():
                    self.ctrl_target[j] = self.ctrl_target.get(j, 0.0) + d

    def _finger_drive(self, data: mujoco.MjData, finger: str,
                      v_des: np.ndarray, *, lead: float | None = None) -> None:
        """Map a desired fingertip world velocity to joint-target increments."""
        jac = self.hand.tip_jacobian(data, finger)              # 3x4
        lam = self.cfg.dls_damping
        jjt = jac @ jac.T + lam * np.eye(3)
        gain = self.cfg.drive_gain if lead is None else lead
        dq = jac.T @ np.linalg.solve(jjt, v_des) * self.dt * gain
        joints = FINGERS[finger]
        for k, j in enumerate(joints):
            aid = self.hand.finger_act[finger][k]
            lo, hi = self.model.actuator_ctrlrange[aid]
            self.ctrl_target[j] = float(np.clip(self.ctrl_target[j] + dq[k], lo, hi))

    def _do_reorient(self, data: mujoco.MjData, *, gait: bool = True,
                     amplify: float | None = None) -> None:
        amp = self.cfg.drive_gain if amplify is None else amplify
        yaw = self.hand.obj_yaw(data)
        err = _wrap(self.target_yaw - yaw)
        # PD law: proportional pull to target, derivative term damps momentum so
        # the object eases onto the setpoint instead of spinning past it.
        spin = float(np.clip(self.cfg.yaw_kp * err
                             - self.cfg.yaw_kd * self.hand.obj_angvel_z(data),
                             -self.cfg.spin_rate_max, self.cfg.spin_rate_max))
        center = self.hand.obj_pos(data)
        zaxis = np.array([0.0, 0.0, 1.0])
        contacts = self.hand.fingertip_contacts(data)

        # Accumulate *actual* object rotation since the last step. Basing the
        # gait trigger on real rotation (not commanded spin) avoids regrasping
        # before the fingers have actually moved the object.
        if self.prev_yaw is None:
            self.prev_yaw = yaw
        d_yaw = abs(_wrap(yaw - self.prev_yaw))
        self.prev_yaw = yaw

        # Gaiting is strictly one finger at a time: the others must keep the
        # object, so a finger may only release if none is currently regrasping.
        active = next((f for f in self.grasp_fingers if self.regrasping[f] > 0), None)
        if not gait:
            for f in self.grasp_fingers:
                self.regrasping[f] = 0
            active = None
        elif active is None:
            for finger in self.grasp_fingers:
                if self.gait_travel[finger] > np.deg2rad(self.cfg.gait_travel_cap_deg):
                    self.regrasping[finger] = 70  # ~0.14s lift/reposition window
                    self.gait_travel[finger] = 0.0
                    active = finger
                    break

        # When one finger is repositioning, the holders grip firmer to not drop it.
        hold_target = self.cfg.grasp_force_target * (1.3 if active is not None else 1.0)

        for finger in self.grasp_fingers:
            tip = self.hand.tip_pos(data, finger)
            r = tip - center
            if self.regrasping[finger] > 0:
                # Two-stage regrasp: first lift clear of the object (so we don't
                # drag it backward), then swing back against the spin. Re-presses
                # on its own via grip regulation once the window ends.
                self.regrasping[finger] -= 1
                lifting = self.regrasping[finger] > 35   # first half = pure lift
                if lifting:
                    v = zaxis * 0.10
                else:
                    back = -np.sign(spin) * np.cross(zaxis, r)
                    v = 0.4 * back + zaxis * 0.04
                self._finger_drive(data, finger, v, lead=1.0)
                continue

            tangential = spin * np.cross(zaxis, r)        # drive object about +z
            r_xy = r.copy(); r_xy[2] = 0.0
            n = np.linalg.norm(r_xy)
            r_hat = r_xy / n if n > 1e-6 else np.zeros(3)
            # Grip-force regulation: push in while under-gripping, back off when
            # over-gripping. Firm enough for traction, never crushing.
            force_err = hold_target - contacts[finger]
            radial = -self.cfg.radial_gain * np.tanh(force_err) * r_hat
            # the finger that just handed off doesn't drive rotation until re-seated
            drive = tangential if active is None or finger != active else np.zeros(3)
            # Amplify only the rotation drive (overcomes the soft position
            # actuators); leave grip regulation un-amplified so it never crushes.
            self._finger_drive(data, finger, drive * amp + radial, lead=1.0)
            # Advance the gait clock by commanded spin, but only while the object
            # is actually rotating (d_yaw gate) — this stops a stalled finger from
            # regrasping prematurely and dragging the object backward.
            if active is None and d_yaw > 1e-4:
                self.gait_travel[finger] += abs(spin) * self.dt

    # -- main step ---------------------------------------------------------
    def step(self, data: mujoco.MjData) -> None:
        if self.phase is Phase.SETTLE:
            if self.step_in_phase >= self.cfg.settle_steps:
                self._enter(Phase.GRASP, data)
        elif self.phase is Phase.GRASP:
            self._do_grasp(data)
            done = all(self.frozen.values()) or self.step_in_phase >= self.cfg.grasp_steps
            if done:
                self.grasp_fingers = [f for f, v in
                                      self.hand.fingertip_contacts(data).items()
                                      if v >= self.cfg.contact_force_thresh]
                self.start_yaw = self.hand.obj_yaw(data)
                self._enter(Phase.REORIENT, data)
        elif self.phase is Phase.REORIENT:
            self._do_reorient(data)
            yaw_err = abs(_wrap(self.target_yaw - self.hand.obj_yaw(data)))
            settled = abs(self.hand.obj_angvel_z(data)) < 0.4  # rad/s
            if (yaw_err < np.deg2rad(self.cfg.yaw_tol_deg) and settled) or \
                    self.step_in_phase >= self.cfg.reorient_steps:
                self._enter(Phase.HOLD, data)
        elif self.phase is Phase.HOLD:
            # Freeze the grasp (joint targets held at their reached values) and
            # let the firm grip keep the object static. Open-loop is the most
            # robust hold here — active re-regulation can re-excite a spin.
            obj_body = self.model.geom_bodyid[self.hand.obj_geom]
            self.perturbing = (self.cfg.perturb
                               and self.cfg.hold_steps // 4 <= self.step_in_phase
                               < self.cfg.hold_steps // 2)
            if self.perturbing:
                data.xfrc_applied[obj_body, 0] = self.cfg.perturb_force
            else:
                data.xfrc_applied[obj_body, :] = 0.0
            if self.step_in_phase >= self.cfg.hold_steps:
                self.phase = Phase.DONE

        self._apply_targets(data)
        mujoco.mj_step(self.model, data)
        self.step_in_phase += 1
        self._record(data)

    def _enter(self, phase: Phase, data: mujoco.MjData) -> None:
        self.phase = phase
        self.step_in_phase = 0

    def _record(self, data: mujoco.MjData) -> None:
        contacts = self.hand.fingertip_contacts(data)
        yaw = np.rad2deg(self.hand.obj_yaw(data))
        err = np.rad2deg(_wrap(self.target_yaw - self.hand.obj_yaw(data)))
        self.log.append(StepLog(
            t=round(len(self.log) * self.dt, 4),
            phase=self.phase.value,
            yaw_deg=round(float(yaw), 2),
            yaw_err_deg=round(float(err), 2),
            obj_z=round(float(self.hand.obj_pos(data)[2]), 4),
            contacts={k: round(v, 2) for k, v in contacts.items()},
            n_contact=int(sum(v >= self.cfg.contact_force_thresh for v in contacts.values())),
        ))

    @property
    def done(self) -> bool:
        return self.phase is Phase.DONE
