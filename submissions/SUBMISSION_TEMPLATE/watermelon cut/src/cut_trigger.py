"""
CutTrigger: monitors blade↔watermelon contact and performs a one-shot cut.

On first blade contact:
  1. Whole watermelon geom hidden and physics-disabled; body sunk underground.
  2. Each half teleported to ±offset from cut position with:
       - Fixed lateral separation velocity (symmetric, left/right)
       - Blade tangential speed scalar used to enhance separation strength
       - Fixed upward arc velocity (independent of blade_vz)
       - Opposing y-axis angular velocity (tumbling spin)
  3. Red flesh face geoms revealed on each half.
  4. Blade collision disabled so it passes through cleanly.

Tuning knobs — most impact on "fly feel":
  _SEPARATE_SPEED  base lateral separation (m/s); primary split control
  _UP_SPEED        fixed upward launch (m/s); controls arc height
  _BLADE_ENHANCE   scales how much blade tangential speed boosts separation (0–1)
  _SPIN_SPEED      tumbling angular velocity around y-axis (rad/s)
"""
import mujoco
import numpy as np

# ── Tuning parameters ─────────────────────────────────────────────────
_HALF_OFFSET_X  = 0.075   # lateral offset at teleport (m); >0.065 prevents overlap
_ARM_LENGTH     = 0.80    # pendulum arm length (m) — matches scene.xml
_SEPARATE_SPEED = 0.350   # base lateral separation (m/s); condim=6 rolling friction stops halves
_UP_SPEED       = 0.26    # fixed upward launch (m/s); minimal arc near table surface
_BLADE_ENHANCE  = 0.009   # blade tangential contribution; negligible boost
_SPIN_SPEED     = 0.25    # tumbling angular velocity (rad/s); slow, barely visible rock


class CutTrigger:
    def __init__(self, model: mujoco.MjModel):
        def gid(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        def bid(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        def jid(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

        self._g_blade       = gid('blade_geom')
        self._g_whole       = gid('wm_whole')
        self._g_left        = gid('wm_left')
        self._g_right       = gid('wm_right')
        self._g_left_rind   = gid('wm_left_rind')
        self._g_right_rind  = gid('wm_right_rind')
        self._g_left_face   = gid('wm_left_face')
        self._g_right_face  = gid('wm_right_face')
        self._g_left_seeds  = [gid(f'wm_left_seed{i}')  for i in range(1, 6)]
        self._g_right_seeds = [gid(f'wm_right_seed{i}') for i in range(1, 6)]

        self._b_wm = bid('watermelon')

        j_wm    = jid('wm_free')
        j_left  = jid('wm_L_free')
        j_right = jid('wm_R_free')
        j_swing = jid('j_swing')

        self._qa_whole = model.jnt_qposadr[j_wm]
        self._qa_left  = model.jnt_qposadr[j_left]
        self._qa_right = model.jnt_qposadr[j_right]
        self._qa_swing = model.jnt_qposadr[j_swing]   # hinge angle (rad)

        self._dv_whole = model.jnt_dofadr[j_wm]
        self._dv_left  = model.jnt_dofadr[j_left]
        self._dv_right = model.jnt_dofadr[j_right]
        self._dv_swing = model.jnt_dofadr[j_swing]    # hinge angular velocity (rad/s)

        # Sensor + joint addresses for gate evaluation
        def sid(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)

        self._adr_touch = model.sensor_adr[sid('blade_touch')]
        self._adr_vel   = model.sensor_adr[sid('blade_vel')]
        self._adr_wm_p  = model.sensor_adr[sid('wm_pos')]

        # j_lateral qpos: lateral error = j_lateral - wm_x (same metric as PhaseController)
        j_lat = jid('j_lateral')
        self._qa_lat = model.jnt_qposadr[j_lat]

        # Equality constraint (weld) — released at cut time so halves move freely.
        # -1 if scene.xml has no weld (safe to check).
        eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, 'wm_weld')
        self._eq_weld = int(eq_id)

        # Actuator-force sensors (P4) — indices are -1 if absent.
        _sf = sid('swing_frc')
        _lf = sid('lateral_frc')
        self._adr_sfrc = int(model.sensor_adr[_sf]) if _sf >= 0 else -1
        self._adr_lfrc = int(model.sensor_adr[_lf]) if _lf >= 0 else -1

        self.cut_done  = False
        self.cut_time  = None
        self.cut_gate  = {}   # gate readings captured at cut moment

    # ------------------------------------------------------------------
    def _read_gate(self, data: mujoco.MjData) -> dict:
        """
        Evaluate cut gate at moment of blade-watermelon contact.

        lateral_err = j_lateral - wm_x
          Carriage position vs watermelon x — same metric PhaseController uses.
          After successful ALIGN: j_lateral ≈ wm_x → |lateral_err| < 0.012 m.
        """
        j_lat       = float(data.qpos[self._qa_lat])
        wm_x        = float(data.sensordata[self._adr_wm_p])   # framepos x component
        blade_v     = data.sensordata[self._adr_vel : self._adr_vel + 3]
        touch       = float(data.sensordata[self._adr_touch])

        lat_err     = j_lat - wm_x
        blade_speed = float(np.linalg.norm(blade_v))

        lat_ok   = abs(lat_err) < 0.012
        speed_ok = 0.40 <= blade_speed <= 3.50
        force_ok = touch > 0.0   # display only; touch sensor at t=0 contact step ≈ 0 before solver warmup

        return {
            'lateral_err': lat_err,
            'blade_speed': blade_speed,
            'touch_force': touch,
            'lat_ok':    lat_ok,
            'speed_ok':  speed_ok,
            'force_ok':  force_ok,
            'gate_pass': lat_ok and speed_ok,   # force shown but not gating
        }

    def check_and_cut(self, model: mujoco.MjModel,
                      data: mujoco.MjData) -> bool:
        """Call every step AFTER mj_step. Returns True once on the cut step."""
        if self.cut_done:
            return False
        for i in range(data.ncon):
            c = data.contact[i]
            pair = (c.geom1, c.geom2)
            if self._g_blade in pair and self._g_whole in pair:
                gate = self._read_gate(data)
                self.cut_gate = gate
                self._perform_cut(model, data)
                return True
        return False

    # ------------------------------------------------------------------
    def _perform_cut(self, model: mujoco.MjModel,
                     data: mujoco.MjData) -> None:
        self.cut_done = True
        self.cut_time = float(data.time)

        # Release weld constraint so the watermelon body moves freely.
        # mj_resetDataKeyframe re-enables it for the next episode.
        if self._eq_weld >= 0:
            data.eq_active[self._eq_weld] = 0

        # Watermelon centre at impact (world frame)
        cx, cy, cz = data.xpos[self._b_wm].copy()

        # ── Blade tangential speed (scalar, always ≥ 0) ───────────────
        # j_swing rotates around y-axis; arm length = _ARM_LENGTH.
        # x-direction component of blade tip speed = |omega| * L * |cos(theta)|.
        # Using absolute values so the sign of omega or theta never flips
        # the lateral separation direction or the upward component.
        omega     = float(data.qvel[self._dv_swing])
        theta     = float(data.qpos[self._qa_swing])
        blade_lat = abs(omega) * _ARM_LENGTH * abs(np.cos(theta))

        # ── Velocity components ───────────────────────────────────────
        # lateral: fixed base separation + blade-speed enhancement (both sides equal)
        # vz:      fixed upward arc, completely independent of blade direction
        # spin:    opposing y-axis tumble so each half rotates away from the cut
        lateral = _SEPARATE_SPEED + _BLADE_ENHANCE * blade_lat
        vz      = _UP_SPEED

        # 1. Disable the whole watermelon (visual + physics)
        model.geom_rgba[self._g_whole, 3]     = 0.0
        model.geom_contype[self._g_whole]     = 0
        model.geom_conaffinity[self._g_whole] = 0
        qa = self._qa_whole
        data.qpos[qa:qa+3]   = [cx, cy, -10.0]
        data.qpos[qa+3:qa+7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[self._dv_whole:self._dv_whole+6] = 0.0

        # 2. Left half: slightly higher arc, small +y drift
        #    wx/wz kept near-zero — large values alter table contact friction
        self._place_half(data, self._qa_left,  self._dv_left,
                         cx - _HALF_OFFSET_X, cy, cz,
                         vx=-lateral, vy=+0.012, vz=vz + 0.022,
                         wx=+0.025, wy=+_SPIN_SPEED, wz=+0.018)

        # 3. Right half: slightly flatter arc, small -y drift
        self._place_half(data, self._qa_right, self._dv_right,
                         cx + _HALF_OFFSET_X, cy, cz,
                         vx=+lateral, vy=-0.009, vz=vz - 0.014,
                         wx=-0.018, wy=-_SPIN_SPEED, wz=-0.012)

        # 4. Reveal half ellipsoid visual shells (collision comes from _col cylinder geoms)
        for g in (self._g_left, self._g_right):
            model.geom_rgba[g, 3] = 1.0

        # 5. Reveal cut-face layers (visual only): rind ring, flesh disk, seed dots
        for g in (self._g_left_rind, self._g_right_rind,
                  self._g_left_face, self._g_right_face):
            model.geom_rgba[g, 3] = 1.0
        for g in self._g_left_seeds + self._g_right_seeds:
            model.geom_rgba[g, 3] = 1.0

        # 6. Disable blade collision — without this the still-swinging blade
        #    pushes both halves in the same direction and ruins the separation.
        model.geom_contype[self._g_blade]     = 0
        model.geom_conaffinity[self._g_blade] = 0

    # ------------------------------------------------------------------
    @staticmethod
    def _place_half(data: mujoco.MjData,
                    qa: int, dv: int,
                    x: float, y: float, z: float,
                    vx: float, vy: float, vz: float,
                    wx: float, wy: float, wz: float) -> None:
        data.qpos[qa:qa+3]   = [x, y, z]
        data.qpos[qa+3:qa+7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[dv:dv+3]   = [vx, vy, vz]
        data.qvel[dv+3:dv+6] = [wx, wy, wz]
