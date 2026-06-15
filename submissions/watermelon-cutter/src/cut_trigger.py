"""
CutTrigger: monitors blade↔watermelon contact and performs a one-shot cut.

Simplified model (MVP):
  - Whole watermelon is an ellipsoid with size=(0.12, 0.09, 0.09).
  - Each half is a pre-placed smaller ellipsoid (size_x=0.065, parked at z=-5).
  - On first blade contact:
      1. Whole geom → invisible + no collision, body moved underground.
      2. Each half teleported to ±0.07 m offset in x from cut position.
      3. Each half given a small separating x-velocity so the halves fly apart.
      4. Halves → visible + collision enabled.
  The halves then fall and slide under normal MuJoCo gravity.

Caller must invoke mujoco.mj_forward(model, data) after check_and_cut()
returns True, so xpos reflects the new qpos before the next v.sync().
"""
import mujoco
import numpy as np

# Lateral offset between the two half-ellipsoid centres at cut time (m).
# The half x-semi-axis is 0.065, so +/-0.07 places the flat faces at x=0.
_HALF_OFFSET_X = 0.07

# Initial separating speed given to each half (m/s, outward in x).
_SEPARATE_SPEED = 1.5


class CutTrigger:
    def __init__(self, model: mujoco.MjModel):
        def gid(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        def bid(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        def jid(name):
            return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

        self._g_blade = gid('blade_geom')
        self._g_whole = gid('wm_whole')
        self._g_left  = gid('wm_left')
        self._g_right = gid('wm_right')

        self._b_wm    = bid('watermelon')

        # qpos address (7 per freejoint: xyz + wxyz quaternion)
        self._qa_whole = model.jnt_qposadr[jid('wm_free')]
        self._qa_left  = model.jnt_qposadr[jid('wm_L_free')]
        self._qa_right = model.jnt_qposadr[jid('wm_R_free')]

        # qvel address (6 per freejoint: lin_vel + ang_vel)
        self._dv_whole = model.jnt_dofadr[jid('wm_free')]
        self._dv_left  = model.jnt_dofadr[jid('wm_L_free')]
        self._dv_right = model.jnt_dofadr[jid('wm_R_free')]

        self.cut_done = False
        self.cut_time = None

    # ------------------------------------------------------------------
    def check_and_cut(self, model: mujoco.MjModel,
                      data: mujoco.MjData) -> bool:
        """
        Call every step AFTER mj_step (so data.contact is current).
        Returns True the single step the cut is triggered, False otherwise.
        """
        if self.cut_done:
            return False

        for i in range(data.ncon):
            c = data.contact[i]
            pair = (c.geom1, c.geom2)
            if self._g_blade in pair and self._g_whole in pair:
                self._perform_cut(model, data)
                return True
        return False

    # ------------------------------------------------------------------
    def _perform_cut(self, model: mujoco.MjModel,
                     data: mujoco.MjData) -> None:
        self.cut_done = True
        self.cut_time = float(data.time)

        # Current watermelon centre (world frame)
        wm_pos = data.xpos[self._b_wm].copy()
        cx, cy, cz = wm_pos

        # 1. Disable the whole watermelon (visual + physics)
        model.geom_rgba[self._g_whole, 3] = 0.0
        model.geom_contype[self._g_whole]    = 0
        model.geom_conaffinity[self._g_whole] = 0
        # Sink the body underground so stale velocity doesn't cause visible artefacts
        qa = self._qa_whole
        data.qpos[qa:qa+3]   = [cx, cy, -10.0]
        data.qpos[qa+3:qa+7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[self._dv_whole:self._dv_whole+6] = 0.0

        # 2. Teleport and initialise left half
        self._place_half(data, self._qa_left, self._dv_left,
                         cx - _HALF_OFFSET_X, cy, cz,
                         vx=-_SEPARATE_SPEED)

        # 3. Teleport and initialise right half
        self._place_half(data, self._qa_right, self._dv_right,
                         cx + _HALF_OFFSET_X, cy, cz,
                         vx=+_SEPARATE_SPEED)

        # 4. Make halves visible and collideable
        for gid in (self._g_left, self._g_right):
            model.geom_rgba[gid, 3]    = 1.0
            model.geom_contype[gid]    = 1
            model.geom_conaffinity[gid] = 1

        # 5. Disable blade collision — root-cause fix.
        #    After the cut the blade continues swinging; without this it would
        #    push both halves in the same direction and ruin the separation effect.
        model.geom_contype[self._g_blade]    = 0
        model.geom_conaffinity[self._g_blade] = 0

    # ------------------------------------------------------------------
    @staticmethod
    def _place_half(data: mujoco.MjData,
                    qa: int, dv: int,
                    x: float, y: float, z: float,
                    vx: float) -> None:
        data.qpos[qa:qa+3]   = [x, y, z]
        data.qpos[qa+3:qa+7] = [1.0, 0.0, 0.0, 0.0]   # no rotation
        data.qvel[dv:dv+3]   = [vx, 0.0, 0.0]          # separating push
        data.qvel[dv+3:dv+6] = [0.0, 0.0, 0.0]
