"""Fault detection from sensors alone.

The monitor is given the phase the plan thinks it is in, and the cell's SENSED
channels: fingertip touch, wrist force, joint angles, joint velocities, and the
torque the controller actually commanded. It is never given the fault injector's
state, the part poses, or anything else from the TRUTH side of cell.py. If it
were, "detection rate" would just be a readback.

Each detector needs its evidence to persist before it fires. That is not
politeness — a single-sample trigger on a contact spike would fire on every
normal grasp, and the false-alarm column is where that shows up.

  lost_payload   both pads unload while the plan believes it is carrying
  jam            axial force sustained, depth stopped, AND the tool still well
                 short of the depth it was commanded to reach
  degraded_joint a joint's command pinned at its ceiling while the tool lags

`false_alarms` counts anything raised in an episode where no fault was injected.
That number is reported next to the detection rate, because a detector that
fires constantly would otherwise look perfect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Alarm:
    kind: str
    at: float
    evidence: str


@dataclass
class Thresholds:
    #: Pads must both fall below this to count as empty (N).
    empty_pad: float = 0.6
    #: ...for this long (s). One frame of unloading happens on any regrasp.
    empty_for: float = 0.20
    #: Axial resistance that counts as being stopped (N).
    jam_force: float = 14.0
    #: ...sustained this long with less than `jam_progress` of descent (s, m).
    jam_for: float = 0.60
    jam_progress: float = 0.004
    #: ...and still this far short of the commanded depth (m). Without this a
    #: SUCCESSFUL insertion trips the detector: the part bottoms out, the descent
    #: stops, force rises, and "stopped under load" is exactly the signature. The
    #: distance to the commanded target is plan knowledge, not simulator truth.
    jam_short_of_target: float = 0.020
    #: Fraction of a window a joint must spend saturated to look degraded.
    sat_fraction: float = 0.55
    sat_window: float = 0.80
    #: ...and the tool has to actually be losing the pose by this much (m).
    lag: float = 0.012


class Monitor:
    def __init__(self, episode, thresholds: Thresholds | None = None):
        self.ep = episode
        self.cell = episode.cell
        self.arm = episode.arm
        self.th = thresholds or Thresholds()
        self.alarms: list[Alarm] = []
        self.enabled = True
        #: The plan tells the monitor what it BELIEVES, which is the only thing a
        #: real supervisor has: an expectation to be violated.
        self.expect_carrying = False
        self.expect_descending = False
        #: Depth the current descent was told to reach, if any.
        self.expect_target_z: float | None = None

        self._empty_since: float | None = None
        self._jam_since: float | None = None
        self._jam_ref_z: float | None = None
        self._sat_hist: list[tuple[float, np.ndarray]] = []
        self._cooldown_until = -1.0

    # ------------------------------------------------------------------ helpers

    def reset_expectations(self, carrying: bool = False, descending: bool = False,
                           target_z: float | None = None) -> None:
        self.expect_carrying = carrying
        self.expect_descending = descending
        self.expect_target_z = target_z
        self._empty_since = None
        self._jam_since = None
        self._jam_ref_z = None
        self._sat_hist.clear()

    def _raise(self, kind: str, evidence: str) -> Alarm:
        alarm = Alarm(kind=kind, at=float(self.cell.data.time), evidence=evidence)
        self.alarms.append(alarm)
        # A short cooldown stops one event from producing a burst of alarms.
        self._cooldown_until = alarm.at + 1.5
        return alarm

    @property
    def latest(self) -> Alarm | None:
        return self.alarms[-1] if self.alarms else None

    # --------------------------------------------------------------------- step

    def update(self, phase: str) -> Alarm | None:
        if not self.enabled:
            return None
        c = self.cell
        now = float(c.data.time)
        if now < self._cooldown_until:
            return None
        th = self.th

        # ---- payload lost ----
        if self.expect_carrying:
            touch = c.touch
            if float(np.max(touch)) < th.empty_pad:
                self._empty_since = self._empty_since if self._empty_since is not None else now
                if now - self._empty_since > th.empty_for:
                    self._empty_since = None
                    return self._raise(
                        "lost_payload",
                        f"both pads under {th.empty_pad} N for {th.empty_for:.2f} s",
                    )
            else:
                self._empty_since = None

        # ---- jammed on the way in ----
        if self.expect_descending:
            z = float(c.tcp_pos[2])
            force = self.arm.contact_magnitude
            if force > th.jam_force:
                if self._jam_since is None:
                    self._jam_since, self._jam_ref_z = now, z
                elif now - self._jam_since > th.jam_for:
                    short = (
                        self.expect_target_z is not None
                        and (z - self.expect_target_z) > th.jam_short_of_target
                    )
                    if (self._jam_ref_z - z) < th.jam_progress and short:
                        self._jam_since = None
                        return self._raise(
                            "jam",
                            f"{force:.0f} N for {th.jam_for:.1f} s with "
                            f"{(self._jam_ref_z - z) * 1000:.1f} mm of travel, "
                            f"{(z - self.expect_target_z) * 1000:.0f} mm short",
                        )
                    self._jam_since, self._jam_ref_z = now, z
            else:
                self._jam_since = None

        # ---- a joint losing authority ----
        self._sat_hist.append((now, self.arm.saturated.copy()))
        while self._sat_hist and now - self._sat_hist[0][0] > th.sat_window:
            self._sat_hist.pop(0)
        if len(self._sat_hist) > 50:
            frac = np.mean([s for _, s in self._sat_hist], axis=0)
            worst = int(np.argmax(frac))
            if frac[worst] > th.sat_fraction:
                lag = float(np.linalg.norm(self.arm.last_wrench[:3])) / max(
                    float(self.arm.gains.kp_pos[0]), 1.0
                )
                if lag > th.lag:
                    self._sat_hist.clear()
                    return self._raise(
                        "degraded_joint",
                        f"j{worst+1} saturated {frac[worst]*100:.0f}% of "
                        f"{th.sat_window:.1f} s, tool lagging {lag*1000:.0f} mm",
                    )
        return None
