"""
CutTriggerRobot — contact detection + weld-based placement for the FF Master robot.

After each cut the pieces are positioned by UPDATING the equality-weld reference
rather than releasing them to free-body physics.  This guarantees they stay on
the table regardless of any collision or friction subtleties.

First cut  : wm_whole → wm_half_L (Y−0.11 m) + wm_half_R (Y+0.11 m), both welded.
Reposition : wm_L_weld reference animated back to WM centre (handled by the caller).
Second cut : wm_half_L → wm_quarter_A (Y−0.065 m) + wm_quarter_B (Y−0.200 m),
             both welded at quarter resting height (table_z + sphere_r).
"""

import mujoco
import numpy as np

_TABLE_Z   = 0.550   # table top surface z (from scene_robot.xml)
_HALF_R    = 0.090   # half-watermelon collision sphere radius
_QUARTER_R = 0.065   # quarter collision sphere radius
_HALF_REST = _TABLE_Z + _HALF_R      # 0.640 m — half sphere centre resting on table
_QTR_REST  = _TABLE_Z + _QUARTER_R  # 0.615 m — quarter sphere centre resting on table


def _id(model, obj_type, name):
    return mujoco.mj_name2id(model, obj_type, name)


class CutTriggerRobot:
    """
    Monitors blade_edge_trigger ↔ wm_whole contact.
    On first hit  : hides whole WM, welds both halves to their table positions.
    On second hit : hides left half, welds both quarters to their table positions.
    All pieces are pinned by weld constraints — they cannot fall through the table.
    """

    def __init__(self, model, data):
        geom = mujoco.mjtObj.mjOBJ_GEOM
        body = mujoco.mjtObj.mjOBJ_BODY
        eq   = mujoco.mjtObj.mjOBJ_EQUALITY

        self._blade_edge_id = _id(model, geom, "blade_edge_trigger")
        self._blade_geom_id = _id(model, geom, "blade_geom")

        self._wm_id      = _id(model, geom, "wm_whole")
        self._wm_vis_id  = _id(model, geom, "wm_vis")
        self._wm_stem_id = _id(model, geom, "wm_stem")

        self._L_col  = _id(model, geom, "wm_left_col")
        self._L_skin = [_id(model, geom, n) for n in (
            "wm_left",
            "wm_left_green", "wm_left_pith", "wm_left_face", "wm_left_core",
            "wm_left_seed1", "wm_left_seed2", "wm_left_seed3", "wm_left_seed4",
            "wm_left_seed5", "wm_left_seed6", "wm_left_seed7",
        )]

        self._R_col  = _id(model, geom, "wm_right_col")
        self._R_skin = [_id(model, geom, n) for n in (
            "wm_right",
            "wm_right_green", "wm_right_pith", "wm_right_face", "wm_right_core",
            "wm_right_seed1", "wm_right_seed2", "wm_right_seed3", "wm_right_seed4",
            "wm_right_seed5", "wm_right_seed6", "wm_right_seed7",
        )]

        body_L = _id(model, body, "wm_half_L")
        body_R = _id(model, body, "wm_half_R")
        body_W = _id(model, body, "watermelon")
        jnt_L  = model.body_jntadr[body_L]
        jnt_R  = model.body_jntadr[body_R]
        jnt_W  = model.body_jntadr[body_W]
        self._qa_L = model.jnt_qposadr[jnt_L]
        self._qa_R = model.jnt_qposadr[jnt_R]
        self._qa_W = model.jnt_qposadr[jnt_W]
        self._qv_L = model.jnt_dofadr[jnt_L]
        self._qv_R = model.jnt_dofadr[jnt_R]

        self._eq_wm  = _id(model, eq, "wm_weld")
        self._eq_L   = _id(model, eq, "wm_L_weld")
        self._eq_R   = _id(model, eq, "wm_R_weld")
        self._eq_qA  = _id(model, eq, "wm_qA_weld")
        self._eq_qB  = _id(model, eq, "wm_qB_weld")

        # Parking/initial weld references — restored on reset()
        self._eq_L_base  = model.eq_data[self._eq_L,  3:6].copy()
        self._eq_R_base  = model.eq_data[self._eq_R,  3:6].copy()
        self._eq_qA_base = model.eq_data[self._eq_qA, 3:6].copy()
        self._eq_qB_base = model.eq_data[self._eq_qB, 3:6].copy()

        body_qA = _id(model, body, "wm_quarter_A")
        body_qB = _id(model, body, "wm_quarter_B")
        jnt_qA  = model.body_jntadr[body_qA]
        jnt_qB  = model.body_jntadr[body_qB]
        self._qa_qA = model.jnt_qposadr[jnt_qA]
        self._qa_qB = model.jnt_qposadr[jnt_qB]
        self._qv_qA = model.jnt_dofadr[jnt_qA]
        self._qv_qB = model.jnt_dofadr[jnt_qB]

        self._qA_col  = _id(model, geom, "wm_qA_col")
        self._qA_skin = [_id(model, geom, n) for n in (
            "wm_qA_skin",
            "wm_qA_face1_green", "wm_qA_face1_pith", "wm_qA_face1_flesh", "wm_qA_face1_core",
            "wm_qA_face2_green", "wm_qA_face2_pith", "wm_qA_face2_flesh", "wm_qA_face2_core",
            "wm_qA_seed1", "wm_qA_seed2", "wm_qA_seed3",
        )]
        self._qB_col  = _id(model, geom, "wm_qB_col")
        self._qB_skin = [_id(model, geom, n) for n in (
            "wm_qB_skin",
            "wm_qB_face1_green", "wm_qB_face1_pith", "wm_qB_face1_flesh", "wm_qB_face1_core",
            "wm_qB_face2_green", "wm_qB_face2_pith", "wm_qB_face2_flesh", "wm_qB_face2_core",
            "wm_qB_seed1", "wm_qB_seed2", "wm_qB_seed3",
        )]

        sn = mujoco.mjtObj.mjOBJ_SENSOR
        self._adr_wm_p = model.sensor_adr[_id(model, sn, "wm_pos")]

        self._cut_fired  = False
        self._cut2_fired = False

    @property
    def cut_fired(self):  return self._cut_fired

    @property
    def cut2_fired(self): return self._cut2_fired

    # ------------------------------------------------------------------
    def _weld_body(self, model, data, eq_id, qa, qv, pos):
        """Pin a freejoint body to world position `pos` via its weld constraint."""
        p = np.asarray(pos, float)
        model.eq_data[eq_id, 3:6]  = p
        model.eq_data[eq_id, 6:10] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[qa:qa + 3]  = p
        data.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[qv:qv + 6]  = 0.0
        data.eq_active[eq_id] = 1   # keep weld ACTIVE — body cannot fall

    def _in_contact(self, model, data):
        for ci in range(data.ncon):
            c = data.contact[ci]
            if (c.geom1 == self._blade_edge_id and c.geom2 == self._wm_id) or \
               (c.geom2 == self._blade_edge_id and c.geom1 == self._wm_id):
                return True
        return False

    def step(self, model, data):
        if self._cut_fired or not self._in_contact(model, data):
            return False
        self._fire_cut(model, data)
        return True

    def _fire_cut(self, model, data):
        sd   = data.sensordata
        wm_x = float(sd[self._adr_wm_p])
        wm_y = float(sd[self._adr_wm_p + 1])

        # Hide whole watermelon
        model.geom_rgba[self._wm_vis_id,  3] = 0.0
        model.geom_rgba[self._wm_stem_id, 3] = 0.0
        model.geom_contype[self._wm_id]    = 0
        model.geom_conaffinity[self._wm_id] = 0

        # Disable blade (no more contact with whole WM)
        model.geom_contype[self._blade_geom_id]    = 0
        model.geom_conaffinity[self._blade_geom_id] = 0
        model.geom_contype[self._blade_edge_id]    = 0
        model.geom_conaffinity[self._blade_edge_id] = 0

        # Release whole-WM weld only; half welds stay active at new positions
        data.eq_active[self._eq_wm] = 0

        # Left half stays at the WM cutting position (robot will cut it in-place).
        # Right half separates to +Y so both halves are visible.
        # 0.185 m > 2*0.090 m radius → no sphere overlap; right extent stays on table.
        self._weld_body(model, data, self._eq_L, self._qa_L, self._qv_L,
                        [wm_x, wm_y, _HALF_REST])
        self._weld_body(model, data, self._eq_R, self._qa_R, self._qv_R,
                        [wm_x, wm_y + 0.185, _HALF_REST])

        for gid in self._L_skin: model.geom_rgba[gid, 3] = 1.0
        for gid in self._R_skin: model.geom_rgba[gid, 3] = 1.0

        mujoco.mj_forward(model, data)
        self._cut_fired = True

    def prepare_second_cut(self, model):
        """Re-enable blade so second cut can trigger."""
        model.geom_contype[self._blade_geom_id]    = 1
        model.geom_conaffinity[self._blade_geom_id] = 1
        model.geom_contype[self._blade_edge_id]    = 1
        model.geom_conaffinity[self._blade_edge_id] = 1

    def step2(self, model, data):
        if self._cut2_fired:
            return False
        for ci in range(data.ncon):
            c = data.contact[ci]
            if (c.geom1 == self._blade_edge_id and c.geom2 == self._L_col) or \
               (c.geom2 == self._blade_edge_id and c.geom1 == self._L_col):
                self._fire_cut2(model, data)
                return True
        return False

    def _fire_cut2(self, model, data):
        hx = float(data.qpos[self._qa_L])
        hy = float(data.qpos[self._qa_L + 1])

        # Hide left half (weld disabled after hiding)
        for gid in self._L_skin: model.geom_rgba[gid, 3] = 0.0
        model.geom_contype[self._L_col]    = 0
        model.geom_conaffinity[self._L_col] = 0
        data.eq_active[self._eq_L] = 0

        # Disable blade
        model.geom_contype[self._blade_geom_id]    = 0
        model.geom_conaffinity[self._blade_geom_id] = 0
        model.geom_contype[self._blade_edge_id]    = 0
        model.geom_conaffinity[self._blade_edge_id] = 0

        # Quarters separate ±Y (both sides of the blade).
        # qA → +Y 0.030 m (just clear of right half at hy+0.185, gap=0 mm in sphere space).
        # qB → -Y 0.110 m (away from right half, clear of table edge).
        self._weld_body(model, data, self._eq_qA, self._qa_qA, self._qv_qA,
                        [hx, hy + 0.030, _QTR_REST])
        self._weld_body(model, data, self._eq_qB, self._qa_qB, self._qv_qB,
                        [hx, hy - 0.110, _QTR_REST])

        for gid in self._qA_skin: model.geom_rgba[gid, 3] = 1.0
        model.geom_contype[self._qA_col]    = 1
        model.geom_conaffinity[self._qA_col] = 1

        for gid in self._qB_skin: model.geom_rgba[gid, 3] = 1.0
        model.geom_contype[self._qB_col]    = 1
        model.geom_conaffinity[self._qB_col] = 1

        mujoco.mj_forward(model, data)
        self._cut2_fired = True

    def reset(self, model, data):
        """Restore all model/data mutations. Call before mj_resetDataKeyframe."""
        model.geom_rgba[self._wm_vis_id,  3] = 1.0
        model.geom_rgba[self._wm_stem_id, 3] = 1.0
        model.geom_contype[self._wm_id]    = 1
        model.geom_conaffinity[self._wm_id] = 1

        model.geom_contype[self._blade_geom_id]    = 1
        model.geom_conaffinity[self._blade_geom_id] = 1
        model.geom_contype[self._blade_edge_id]    = 1
        model.geom_conaffinity[self._blade_edge_id] = 1

        for gid in self._L_skin: model.geom_rgba[gid, 3] = 0.0
        for gid in self._R_skin: model.geom_rgba[gid, 3] = 0.0

        model.geom_contype[self._L_col]    = 1
        model.geom_conaffinity[self._L_col] = 1

        for gid in self._qA_skin: model.geom_rgba[gid, 3] = 0.0
        model.geom_contype[self._qA_col]    = 0
        model.geom_conaffinity[self._qA_col] = 0
        for gid in self._qB_skin: model.geom_rgba[gid, 3] = 0.0
        model.geom_contype[self._qB_col]    = 0
        model.geom_conaffinity[self._qB_col] = 0

        # Restore weld eq_data to original parking positions
        for eq_id, base in (
            (self._eq_L,  self._eq_L_base),
            (self._eq_R,  self._eq_R_base),
            (self._eq_qA, self._eq_qA_base),
            (self._eq_qB, self._eq_qB_base),
        ):
            model.eq_data[eq_id, 3:6]  = base
            model.eq_data[eq_id, 6:10] = [1.0, 0.0, 0.0, 0.0]

        data.eq_active[self._eq_wm] = 1
        data.eq_active[self._eq_L]  = 1
        data.eq_active[self._eq_R]  = 1
        data.eq_active[self._eq_qA] = 1
        data.eq_active[self._eq_qB] = 1

        self._cut_fired  = False
        self._cut2_fired = False
