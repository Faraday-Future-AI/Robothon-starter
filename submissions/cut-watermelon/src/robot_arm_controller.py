"""
RobotArmController — 5-phase sensor-adaptive trajectory for the FF Master right arm.

Phase     Trigger to next                            Action
APPROACH  t >= approach_dur                          HOME → approach_end (fast, smoothstep)
ALIGN     blade-WM dist < contact_dist_m OR          approach_end → strike (slow, sensor-adaptive)
          elapsed >= pre_contact_dur
CONTACT   notify_cut() called externally             fast push to STRIKE pose
SLICE     elapsed >= slice_dur                       STRIKE → slice_target (follow-through cut)
RETRACT   elapsed >= retract_dur                     slice_target → retract pose
DONE      —                                          hold retract pose

ctrl indices map to scene_robot.xml actuators:
  ctrl[0]  act_rsp  right_shoulder_pitch
  ctrl[1]  act_rsr  right_shoulder_roll
  ctrl[2]  act_rsy  right_shoulder_yaw
  ctrl[3]  act_re   right_elbow
  ctrl[4]  act_rw   right_wrist_yaw
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class ArmConfig:
    # Joint-angle poses [sp, sr, sy, el, wr]
    home:         list = field(default_factory=lambda: [-1.20, 0.0, 0.0, -1.00, 0.0])
    approach_end: list = field(default_factory=lambda: [-0.70, 0.0, 0.0, -0.65, 0.0])
    strike:       list = field(default_factory=lambda: [ 0.50, 0.0, 0.0, -0.08, 0.0])
    slice_arc:    list = field(default_factory=lambda: [ 0.58, 0.0, 0.0, -0.04, 0.0])
    slice_target: list = field(default_factory=lambda: [ 0.40, 0.0, 0.0, -0.16, 0.0])
    retract:      list = field(default_factory=lambda: [-0.70, 0.0, 0.0, -0.80, 0.0])

    # Phase durations (s)
    approach_dur:    float = 1.5
    pre_contact_dur: float = 2.0
    penetrate_dur:   float = 0.80
    slice_dur:       float = 0.35
    retract_delay:   float = 0.15
    retract_dur:     float = 1.50
    reposition2_dur: float = 2.0   # retract → home while half is placed

    # Adaptive threshold: blade-to-target distance (m) that triggers CONTACT/CONTACT2
    contact_dist_m: float = 0.13


def _smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a, b, alpha: float) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a + float(np.clip(alpha, 0.0, 1.0)) * (b - a)


class RobotArmController:
    """
    Returns ctrl[0:5] for the 5 right-arm position actuators.

    Pass live sensordata blade_xyz / wm_xyz to ctrl_target() for adaptive
    ALIGN → CONTACT transition; omit them to fall back to timeout.
    Call notify_cut(t) when the cut fires to trigger the RETRACT phase.
    """

    def __init__(self, cfg: ArmConfig | None = None):
        self._cfg = cfg or ArmConfig()
        self._phase = "APPROACH"
        self._phase_start = 0.0
        self._pre_alpha = 0.0    # smoothstep alpha when ALIGN → CONTACT fires
        self.min_blade_dist = float("inf")
        self._slice_start = None   # absolute time when SLICE begins
        self._retract_start = None  # absolute time when RETRACT begins

    # ------------------------------------------------------------------
    @property
    def phase(self) -> str:
        return self._phase

    def reset(self):
        self._phase = "APPROACH"
        self._phase_start = 0.0
        self._pre_alpha = 0.0
        self.min_blade_dist = float("inf")
        self._slice_start = None
        self._retract_start = None
        self._contact2_alpha = 0.0
        self._slice2_start = None
        self._retract2_start = None

    def notify_cut(self, t: float):
        if self._phase in ("APPROACH", "ALIGN", "CONTACT"):
            self._slice_start = t
            self._phase = "SLICE"

    def notify_reposition(self, t: float):
        """Call when first DONE is reached; starts the second-cut sequence."""
        if self._phase == "DONE":
            self._phase = "REPOSITION2"
            self._phase_start = t

    def notify_cut2(self, t: float):
        """Call when second cut fires; starts SLICE2 follow-through."""
        if self._phase in ("APPROACH2", "ALIGN2", "CONTACT2"):
            self._slice2_start = t
            self._phase = "SLICE2"

    # ------------------------------------------------------------------
    def ctrl_target(
        self,
        t: float,
        blade_xyz: np.ndarray | None = None,
        wm_xyz: np.ndarray | None = None,
        wrist_q: float = 0.0,
    ) -> np.ndarray:
        """
        Returns a length-5 array of joint-angle targets at simulation time t.
        blade_xyz / wm_xyz: optional 3-vectors from sensordata (framepos).
        wrist_q: current wrist yaw angle (from data.qpos); used for contact compliance.

        Wrist yaw (ctrl[4]) is driven as an active DOF:
          APPROACH  — ramps 0 → 0.07 rad (pre-alignment tilt)
          ALIGN     — holds at 0.07 rad (blade oriented toward WM)
          CONTACT   — target = wrist_q → zero spring, pure damping (compliant following)
          SLICE     — gentle 0.04 rad follow-through target
          RETRACT   — fades back to 0
        """
        cfg = self._cfg

        if self._phase == "APPROACH":
            elapsed = t - self._phase_start
            alpha = _smoothstep(elapsed / cfg.approach_dur)
            if elapsed >= cfg.approach_dur:
                self._phase = "ALIGN"
                self._phase_start = t
                self._pre_alpha = 0.0
            target = _lerp(cfg.home, cfg.approach_end, alpha)
            target[4] = 0.07 * alpha  # wrist pre-aligns during approach
            return target

        if self._phase == "ALIGN":
            elapsed = t - self._phase_start
            alpha = _smoothstep(elapsed / cfg.pre_contact_dur)
            self._pre_alpha = alpha

            if blade_xyz is not None and wm_xyz is not None:
                dist = float(np.linalg.norm(blade_xyz - wm_xyz))
                self.min_blade_dist = min(self.min_blade_dist, dist)
                proximity_trigger = dist < cfg.contact_dist_m
            else:
                proximity_trigger = False

            timeout_trigger = elapsed >= cfg.pre_contact_dur
            if proximity_trigger or timeout_trigger:
                self._phase = "CONTACT"
                self._phase_start = t

            target = _lerp(cfg.approach_end, cfg.strike, alpha)
            target[4] = 0.07  # hold blade-alignment angle
            return target

        if self._phase == "CONTACT":
            elapsed = t - self._phase_start
            extra = _smoothstep(elapsed / cfg.penetrate_dur)
            alpha = self._pre_alpha + (1.0 - self._pre_alpha) * extra
            if blade_xyz is not None and wm_xyz is not None:
                dist = float(np.linalg.norm(blade_xyz - wm_xyz))
                self.min_blade_dist = min(self.min_blade_dist, dist)
            target = _lerp(cfg.approach_end, cfg.strike, min(alpha, 1.0))
            target[4] = wrist_q  # compliant: zero spring, wrist follows contact forces
            return target

        if self._phase == "SLICE":
            if self._slice_start is None:
                self._slice_start = t
            elapsed = t - self._slice_start
            u = _smoothstep(elapsed / cfg.slice_dur)
            if elapsed >= cfg.slice_dur:
                self._retract_start = t + cfg.retract_delay
                self._phase = "RETRACT"
            p0 = np.asarray(cfg.strike,       float)
            p1 = np.asarray(cfg.slice_arc,    float)
            p2 = np.asarray(cfg.slice_target, float)
            target = (1 - u)**2 * p0 + 2 * (1 - u) * u * p1 + u**2 * p2
            target[4] = 0.04  # gentle follow-through wrist target
            return target

        if self._phase == "RETRACT":
            if self._retract_start is None:
                self._retract_start = t
            elapsed = t - self._retract_start
            if elapsed < 0:
                target = np.array(cfg.slice_target, dtype=float)
                target[4] = 0.04
                return target
            alpha = _smoothstep(elapsed / cfg.retract_dur)
            if elapsed >= cfg.retract_dur:
                self._phase = "DONE"
            target = _lerp(cfg.slice_target, cfg.retract, alpha)
            target[4] = 0.04 * (1.0 - alpha)  # fade wrist back to 0
            return target

        # REPOSITION2: arm lifts back to HOME while the half is being placed on table
        if self._phase == "REPOSITION2":
            elapsed = t - self._phase_start
            alpha = _smoothstep(elapsed / cfg.reposition2_dur)
            if elapsed >= cfg.reposition2_dur:
                self._phase = "APPROACH2"
                self._phase_start = t
                self._contact2_alpha = 0.0
            target = _lerp(cfg.retract, cfg.home, alpha)
            target[4] = 0.04 * (1.0 - alpha)
            return target

        # APPROACH2: same sweep as first APPROACH (HOME → approach_end)
        if self._phase == "APPROACH2":
            elapsed = t - self._phase_start
            alpha = _smoothstep(elapsed / cfg.approach_dur)
            if elapsed >= cfg.approach_dur:
                self._phase = "ALIGN2"
                self._phase_start = t
                self._contact2_alpha = 0.0
            target = _lerp(cfg.home, cfg.approach_end, alpha)
            target[4] = 0.07 * alpha
            return target

        # ALIGN2: slow advance toward half — sensor-adaptive trigger
        if self._phase == "ALIGN2":
            elapsed = t - self._phase_start
            alpha = _smoothstep(elapsed / cfg.pre_contact_dur)
            self._contact2_alpha = alpha
            if blade_xyz is not None and wm_xyz is not None:
                proximity_trigger = float(np.linalg.norm(blade_xyz - wm_xyz)) < cfg.contact_dist_m
            else:
                proximity_trigger = False
            if proximity_trigger or elapsed >= cfg.pre_contact_dur:
                self._phase = "CONTACT2"
                self._phase_start = t
            target = _lerp(cfg.approach_end, cfg.strike, alpha)
            target[4] = 0.07
            return target

        # CONTACT2: fast push to strike (same compliance as CONTACT)
        if self._phase == "CONTACT2":
            elapsed = t - self._phase_start
            extra = _smoothstep(elapsed / cfg.penetrate_dur)
            alpha = self._contact2_alpha + (1.0 - self._contact2_alpha) * extra
            target = _lerp(cfg.approach_end, cfg.strike, min(alpha, 1.0))
            target[4] = wrist_q
            return target

        # SLICE2: Bezier follow-through
        if self._phase == "SLICE2":
            if self._slice2_start is None:
                self._slice2_start = t
            elapsed = t - self._slice2_start
            u = _smoothstep(elapsed / cfg.slice_dur)
            if elapsed >= cfg.slice_dur:
                self._retract2_start = t + cfg.retract_delay
                self._phase = "RETRACT2"
            p0 = np.asarray(cfg.strike,       float)
            p1 = np.asarray(cfg.slice_arc,    float)
            p2 = np.asarray(cfg.slice_target, float)
            target = (1 - u)**2 * p0 + 2 * (1 - u) * u * p1 + u**2 * p2
            target[4] = 0.04
            return target

        # RETRACT2: return to retract pose
        if self._phase == "RETRACT2":
            if self._retract2_start is None:
                self._retract2_start = t
            elapsed = t - self._retract2_start
            if elapsed < 0:
                target = np.array(cfg.slice_target, dtype=float)
                target[4] = 0.04
                return target
            alpha = _smoothstep(elapsed / cfg.retract_dur)
            if elapsed >= cfg.retract_dur:
                self._phase = "DONE2"
            target = _lerp(cfg.slice_target, cfg.retract, alpha)
            target[4] = 0.04 * (1.0 - alpha)
            return target

        # DONE / DONE2
        target = np.array(cfg.retract, dtype=float)
        target[4] = 0.0
        return target
