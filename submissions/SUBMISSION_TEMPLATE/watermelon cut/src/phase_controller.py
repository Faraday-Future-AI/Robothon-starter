"""
PhaseController: sensor-driven 2-DoF controller for PrecisionCutBench.

State machine: ALIGN → HOLD → SWING → DONE

Lateral alignment correction
  blade_pos sensor gives blade TIP world x, which includes the arm angle offset
  and is NOT a valid alignment error signal.

  Correct signal: j_lateral - wm_x
    j_lateral  = data.qpos[qa_lat]   (carriage slide position)
    wm_x       = sensordata[wm_pos][0]  (watermelon world x from framepos sensor)

  The act_lateral position actuator (kp=350, kv=25) is directly commanded to
  wm_x, which drives j_lateral → wm_x with natural PD damping.

Controls:
  ctrl[0] = act_swing target angle (rad)
  ctrl[1] = act_lateral target offset (m)  ← commanded to wm_x during ALIGN/HOLD
"""
import numpy as np
import mujoco

ALIGN_TOL         = 0.008   # m — |j_lateral - wm_x| to declare aligned
ALIGN_SETTLE_TIME = 0.12    # s — must stay within tolerance this long

HOLD_DURATION     = 0.25    # s — vibration settle before swing

GATE_LAT_TOL   = 0.012     # m — gate: |j_lateral - wm_x|
GATE_SPEED_MIN = 0.40      # m/s
GATE_SPEED_MAX = 3.50      # m/s
GATE_FORCE_MIN = 1.0       # N  (touch sensor at first contact step)


class PhaseController:
    ALIGN, HOLD, SWING, DONE = range(4)
    _NAMES = ['ALIGN', 'HOLD', 'SWING', 'DONE']

    def __init__(self, model: mujoco.MjModel,
                 home_deg: float = 80.0,
                 strike_deg: float = -45.0,
                 swing_duration: float = 1.8):

        self.home_rad   = np.radians(home_deg)
        self.strike_rad = np.radians(strike_deg)
        self.swing_dur  = swing_duration

        self._phase          = self.ALIGN
        self._phase_start    = None
        self._align_ok_since = None
        self._hold_lat_cmd   = 0.0   # frozen target set when entering HOLD/SWING

        # Sensor address table
        def sid(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)

        self._adr_touch   = model.sensor_adr[sid('blade_touch')]
        self._adr_vel     = model.sensor_adr[sid('blade_vel')]
        self._adr_wm_p    = model.sensor_adr[sid('wm_pos')]     # wm_center world pos

        # j_lateral qpos address — used as the alignment feedback signal
        jlat = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'j_lateral')
        self._qa_lat = model.jnt_qposadr[jlat]

        self.last_gate: dict = {}

    # ------------------------------------------------------------------

    def _wm_x(self, data: mujoco.MjData) -> float:
        """Watermelon world x from framepos sensor."""
        return float(data.sensordata[self._adr_wm_p])

    def read_gate(self, data: mujoco.MjData) -> dict:
        """
        Evaluate all gate conditions.
        lateral_err = j_lateral - wm_x  (carriage alignment, NOT blade_tip offset)
        """
        j_lat       = float(data.qpos[self._qa_lat])
        wm_x        = self._wm_x(data)
        lat_err     = j_lat - wm_x

        blade_v     = data.sensordata[self._adr_vel : self._adr_vel + 3]
        blade_speed = float(np.linalg.norm(blade_v))
        touch       = float(data.sensordata[self._adr_touch])

        lat_ok   = abs(lat_err) < GATE_LAT_TOL
        speed_ok = GATE_SPEED_MIN <= blade_speed <= GATE_SPEED_MAX
        force_ok = touch > GATE_FORCE_MIN

        return {
            'lateral_err': lat_err,
            'blade_speed': blade_speed,
            'touch_force': touch,
            'lat_ok':    lat_ok,
            'speed_ok':  speed_ok,
            'force_ok':  force_ok,
            'gate_pass': lat_ok and speed_ok and force_ok,
            'phase':     self._NAMES[self._phase],
        }

    # ------------------------------------------------------------------

    def ctrl(self, t: float, data: mujoco.MjData) -> np.ndarray:
        """Return ctrl = [swing_cmd, lateral_cmd]."""
        gate = self.read_gate(data)
        self.last_gate = gate

        wm_x  = self._wm_x(data)
        j_lat = float(data.qpos[self._qa_lat])

        if self._phase_start is None:
            self._phase_start = t

        if self._phase == self.ALIGN:
            # Command carriage to wm_x — position actuator (kp=350) handles PD
            lat_cmd = float(np.clip(wm_x, -0.12, 0.12))

            lat_err = abs(j_lat - wm_x)
            if lat_err < ALIGN_TOL:
                if self._align_ok_since is None:
                    self._align_ok_since = t
                elif t - self._align_ok_since >= ALIGN_SETTLE_TIME:
                    # Capture target NOW — HOLD/SWING will command this fixed value
                    self._hold_lat_cmd = float(np.clip(wm_x, -0.12, 0.12))
                    self._phase = self.HOLD
                    self._phase_start = t
            else:
                self._align_ok_since = None

            return np.array([self.home_rad, lat_cmd])

        elif self._phase == self.HOLD:
            if t - self._phase_start >= HOLD_DURATION:
                self._phase = self.SWING
                self._phase_start = t
            return np.array([self.home_rad, self._hold_lat_cmd])

        elif self._phase == self.SWING:
            # Keep commanding the stored target — actuator (kp=350) actively resists
            # pendulum centripetal/Coriolis forces that would otherwise drift the carriage
            frac = min(1.0, (t - self._phase_start) / self.swing_dur)
            frac = frac * frac * (3.0 - 2.0 * frac)
            swing_cmd = self.home_rad + frac * (self.strike_rad - self.home_rad)
            if frac >= 1.0:
                self._phase = self.DONE
            return np.array([swing_cmd, self._hold_lat_cmd])

        else:  # DONE
            return np.array([self.strike_rad, self._hold_lat_cmd])

    @property
    def phase_name(self) -> str:
        return self._NAMES[self._phase]
