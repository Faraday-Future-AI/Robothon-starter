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

# Quarter body = Rx(-40°) * Rz(+20°):
#   Rz(+20°) aligns face2 (body −Y) with the horizontal camera direction.
#   Rx(−40°) then tilts the top of the piece AWAY from camera so face2 ends up
#   pointing 37° above horizontal — the piece "lies on its curved rind" with the
#   large flesh face tilted upward toward the camera, exactly like the reference photo.
#
# After compound rotation:
#   face2 normal → world (0.342, −0.720, 0.604) → 66% toward camera  (flesh face visible)
#   skin bottom  → world (0, −0.643, −0.766)     → 74% toward camera  (curved rind at bottom)
#   skin top     → world (0, +0.643, +0.766)     → faces away          (hidden behind piece)
#
# Hamilton product  q = Rx(−40°) * Rz(+20°):
_QTR_QUAT       = np.array([0.9254, -0.3368, 0.0594, 0.1631])
# Rz(180°): body −X (right-half flesh face) → world +X (toward camera)
_RIGHT_HALF_QUAT = np.array([0.0, 0.0, 0.0, 1.0])

# Work-integral cut trigger: accumulated F×v×dt must reach threshold before cut fires.
# At typical contact (F≈260 N, v≈0.08 m/s, dt=0.002 s): ~48 steps ≈ 0.10 s to fire.
_CUT_WORK_THRESHOLD = 2.0   # N·m (joules)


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
            # face1 layers excluded: at body +X → after rotation appears 6cm to camera's
            # right as a separate floating disc, not overlapping with face2.
            # face2_green excluded: full 360° ring overrides the skin D-shape effect.
            # The skin ellipsoid (Z=0.050, only covers lower arc) provides green rind
            # at the outer/bottom edge only → D-shape appearance.
            "wm_qA_skin",
            "wm_qA_face2_pith", "wm_qA_face2_flesh", "wm_qA_face2_core",
            "wm_qA_seed1", "wm_qA_seed2", "wm_qA_seed3",
        )]
        self._qB_col  = _id(model, geom, "wm_qB_col")
        self._qB_skin = [_id(model, geom, n) for n in (
            "wm_qB_skin",
            "wm_qB_face2_pith", "wm_qB_face2_flesh", "wm_qB_face2_core",
            "wm_qB_seed1", "wm_qB_seed2", "wm_qB_seed3",
        )]

        sn = mujoco.mjtObj.mjOBJ_SENSOR
        self._adr_wm_p = model.sensor_adr[_id(model, sn, "wm_pos")]

        self._cut_fired  = False
        self._cut2_fired = False
        self._cut_work1  = 0.0   # accumulated F×v×dt toward first cut
        self._cut_work2  = 0.0   # accumulated F×v×dt toward second cut

    @property
    def cut_fired(self):  return self._cut_fired

    @property
    def cut2_fired(self): return self._cut2_fired

    @property
    def cut_work_pct(self) -> float:
        """Fraction of work threshold reached for first cut (0–1)."""
        return float(np.clip(self._cut_work1 / _CUT_WORK_THRESHOLD, 0.0, 1.0))

    @property
    def cut_work2_pct(self) -> float:
        """Fraction of work threshold reached for second cut (0–1)."""
        return float(np.clip(self._cut_work2 / _CUT_WORK_THRESHOLD, 0.0, 1.0))

    # ------------------------------------------------------------------
    def _weld_body(self, model, data, eq_id, qa, qv, pos, quat=None):
        """Pin a freejoint body to world position `pos` (and optional `quat`) via weld."""
        p = np.asarray(pos, float)
        q = np.asarray(quat, float) if quat is not None else np.array([1.0, 0.0, 0.0, 0.0])
        model.eq_data[eq_id, 3:6]  = p
        model.eq_data[eq_id, 6:10] = q
        data.qpos[qa:qa + 3]  = p
        data.qpos[qa + 3:qa + 7] = q
        data.qvel[qv:qv + 6]  = 0.0
        data.eq_active[eq_id] = 1   # keep weld ACTIVE — body cannot fall

    def _in_contact(self, model, data):
        for ci in range(data.ncon):
            c = data.contact[ci]
            if (c.geom1 == self._blade_edge_id and c.geom2 == self._wm_id) or \
               (c.geom2 == self._blade_edge_id and c.geom1 == self._wm_id):
                return True
        return False

    def step(self, model, data,
             touch_N: float = 0.0, blade_speed_ms: float = 0.0) -> bool:
        """Accumulate cutting work (F×v×dt); fire when threshold reached."""
        if self._cut_fired:
            return False
        if not self._in_contact(model, data):
            return False
        self._cut_work1 += touch_N * blade_speed_ms * float(model.opt.timestep)
        if self._cut_work1 < _CUT_WORK_THRESHOLD:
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
        # Right half starts at the same position as left (separation animated externally).
        self._split1_L_final = np.array([wm_x, wm_y, _HALF_REST])
        self._split1_R_start = np.array([wm_x, wm_y, _HALF_REST])
        self._split1_R_final = np.array([wm_x, wm_y + 0.185, _HALF_REST])
        self._weld_body(model, data, self._eq_L, self._qa_L, self._qv_L,
                        self._split1_L_final)
        # Place R at same centre as L first; record_robot_video.py will animate it
        self._weld_body(model, data, self._eq_R, self._qa_R, self._qv_R,
                        self._split1_R_start, quat=_RIGHT_HALF_QUAT)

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

    def step2(self, model, data,
              touch_N: float = 0.0, blade_speed_ms: float = 0.0) -> bool:
        """Accumulate cutting work for second cut; fire when threshold reached."""
        if self._cut2_fired:
            return False
        in_contact2 = any(
            (c.geom1 == self._blade_edge_id and c.geom2 == self._L_col) or
            (c.geom2 == self._blade_edge_id and c.geom1 == self._L_col)
            for c in (data.contact[ci] for ci in range(data.ncon))
        )
        if not in_contact2:
            return False
        self._cut_work2 += touch_N * blade_speed_ms * float(model.opt.timestep)
        if self._cut_work2 < _CUT_WORK_THRESHOLD:
            return False
        self._fire_cut2(model, data)
        return True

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

        # Store animation start/end for the quarter-B separation (animated externally)
        self._split2_qA_final = np.array([hx - 0.09, hy - 0.04, _QTR_REST])
        self._split2_qB_start = np.array([hx, hy, _QTR_REST])
        self._split2_qB_final = np.array([hx + 0.09, hy - 0.04, _QTR_REST])
        # Quarters spread side-by-side in X (camera left↔right), both pulled −0.04 m
        # toward camera (−Y) relative to the half.  X spread of ±0.09 m gives 0.18 m
        # centre-to-centre gap (> 2×0.065 radius → no sphere overlap), and each piece
        # stays well within the table surface.
        self._weld_body(model, data, self._eq_qA, self._qa_qA, self._qv_qA,
                        self._split2_qA_final, quat=_QTR_QUAT)
        # qB starts at the centre (same as qA); animated to final by record_robot_video.py
        self._weld_body(model, data, self._eq_qB, self._qa_qB, self._qv_qB,
                        self._split2_qB_start, quat=_QTR_QUAT)

        for gid in self._qA_skin: model.geom_rgba[gid, 3] = 1.0
        model.geom_contype[self._qA_col]    = 1
        model.geom_conaffinity[self._qA_col] = 1

        for gid in self._qB_skin: model.geom_rgba[gid, 3] = 1.0
        model.geom_contype[self._qB_col]    = 1
        model.geom_conaffinity[self._qB_col] = 1

        mujoco.mj_forward(model, data)
        self._cut2_fired = True

    def set_R_weld_pos(self, model, data, pos) -> None:
        """Animate right-half weld during cut1 split (call each render frame)."""
        p = np.asarray(pos, float)
        model.eq_data[self._eq_R, 3:6] = p
        data.qpos[self._qa_R:self._qa_R + 3] = p
        data.qvel[self._qv_R:self._qv_R + 6] = 0.0

    def set_qB_weld_pos(self, model, data, pos) -> None:
        """Animate quarter-B weld during cut2 split (call each render frame)."""
        p = np.asarray(pos, float)
        model.eq_data[self._eq_qB, 3:6]  = p
        data.qpos[self._qa_qB:self._qa_qB + 3]     = p
        data.qpos[self._qa_qB + 3:self._qa_qB + 7] = _QTR_QUAT
        data.qvel[self._qv_qB:self._qv_qB + 6]     = 0.0

    def get_qA_pos(self, data) -> np.ndarray:
        """Current wm_quarter_A world position (from qpos)."""
        return data.qpos[self._qa_qA:self._qa_qA + 3].copy()

    def set_qA_weld_pos(self, model, data, pos, quat=None) -> None:
        """Teleport wm_quarter_A weld reference to pos (for smooth plate animation)."""
        p = np.asarray(pos, float)
        q = np.asarray(quat if quat is not None else _QTR_QUAT, float)
        model.eq_data[self._eq_qA, 3:6]  = p
        model.eq_data[self._eq_qA, 6:10] = q
        data.qpos[self._qa_qA:self._qa_qA + 3]     = p
        data.qpos[self._qa_qA + 3:self._qa_qA + 7] = q
        data.qvel[self._qv_qA:self._qv_qA + 6]     = 0.0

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
        model.geom_contype[self._R_col]    = 1
        model.geom_conaffinity[self._R_col] = 1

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
        self._cut_work1  = 0.0
        self._cut_work2  = 0.0
