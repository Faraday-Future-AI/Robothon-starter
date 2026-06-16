"""
SwingController: three-phase trajectory for the pendulum blade arm.

  Phase 1 – hold   : arm stays at home angle while the scene settles.
  Phase 2 – swing  : smooth ramp (smoothstep) from home to strike angle.
  Phase 3 – done   : arm holds at strike angle.

All angles are in radians internally; helper class methods accept degrees.
"""
import numpy as np


class SwingController:
    def __init__(
        self,
        home_deg: float = 80.0,
        strike_deg: float = -45.0,
        hold_duration: float = 0.8,
        swing_duration: float = 1.8,
    ):
        self.home_rad   = np.radians(home_deg)
        self.strike_rad = np.radians(strike_deg)
        self.t_hold     = hold_duration
        self.t_swing    = swing_duration

    # ------------------------------------------------------------------
    def ctrl_target(self, t: float) -> float:
        """Return desired j_swing angle (radians) at simulation time t."""
        if t < self.t_hold:
            return self.home_rad

        frac = min(1.0, (t - self.t_hold) / self.t_swing)
        frac = frac * frac * (3.0 - 2.0 * frac)   # smoothstep

        return self.home_rad + frac * (self.strike_rad - self.home_rad)

    def phase_label(self, t: float) -> str:
        if t < self.t_hold:
            return "HOLD"
        if t < self.t_hold + self.t_swing:
            return "SWING"
        return "DONE"
