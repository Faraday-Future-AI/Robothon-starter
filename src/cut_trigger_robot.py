"""
CutTriggerRobot — contact detection for the FF Master robot knife demo.

Three semantic fixes vs the previous version:
  1. blade_edge_trigger (not blade_geom) is the contact sensor — cut only fires
     when the actual blade EDGE touches wm_whole, not the spine or flat face.
  2. At cut time the knife's world orientation is read from data.xmat so the
     WM halves are placed/oriented along the real cutting plane rather than a
     hardcoded world-X split.
  3. Separation velocity follows the same dynamic cutting direction.
"""

import mujoco
import numpy as np

_SEPARATE_SPEED = 0.02   # m/s lateral drift along the cut normal
_UP_SPEED       = 0.04   # m/s tiny vertical nudge so halves land cleanly


def _id(model, obj_type, name):
    return mujoco.mj_name2id(model, obj_type, name)


def _x_align_quat(target_x: np.ndarray) -> np.ndarray:
    """Quaternion [w, x, y, z] that rotates local +x onto target_x (unit vec)."""
    src = np.array([1.0, 0.0, 0.0])
    tgt = np.asarray(target_x, float)
    dot  = float(np.clip(np.dot(src, tgt), -1.0, 1.0))
    cross = np.cross(src, tgt)
    cn = float(np.linalg.norm(cross))
    if cn < 1e-6:
        # parallel or anti-parallel
        return np.array([1.0, 0.0, 0.0, 0.0]) if dot > 0 else np.array([0.0, 0.0, 1.0, 0.0])
    w   = float(np.sqrt(max(0.0, (1.0 + dot) * 0.5)))
    xyz = cross / (2.0 * w) if w > 1e-6 else cross * 0.5
    q   = np.array([w, xyz[0], xyz[1], xyz[2]])
    return q / float(np.linalg.norm(q))


class CutTriggerRobot:
    """
    Monitors blade_edge_trigger ↔ wm_whole contact (edge-only detection).
    On first hit: reads knife world orientation → places the two half-watermelons
    so their cut faces match the knife's actual cutting plane, hides the whole WM,
    releases the weld, and disables blade collision.
    """

    def __init__(self, model, data):
        geom = mujoco.mjtObj.mjOBJ_GEOM
        body = mujoco.mjtObj.mjOBJ_BODY
        eq   = mujoco.mjtObj.mjOBJ_EQUALITY

        # blade_edge_trigger: the ONLY geom that can fire the cut
        self._blade_edge_id = _id(model, geom, "blade_edge_trigger")
        # blade_geom: disabled on cut so it doesn't push halves
        self._blade_geom_id = _id(model, geom, "blade_geom")

        self._wm_id      = _id(model, geom, "wm_whole")
        self._wm_vis_id  = _id(model, geom, "wm_vis")
        self._wm_stem_id = _id(model, geom, "wm_stem")

        # knife_body id for reading world orientation at cut time
        self._knife_body_id = mujoco.mj_name2id(model, body, "knife_body")

        # wm_half_L geoms — 4-layer cut face + 7 seeds
        self._L_col  = _id(model, geom, "wm_left_col")
        self._L_skin = [
            _id(model, geom, n) for n in (
                "wm_left",
                "wm_left_green", "wm_left_pith", "wm_left_face", "wm_left_core",
                "wm_left_seed1", "wm_left_seed2", "wm_left_seed3", "wm_left_seed4",
                "wm_left_seed5", "wm_left_seed6", "wm_left_seed7",
            )
        ]

        # wm_half_R geoms — mirror of L
        self._R_col  = _id(model, geom, "wm_right_col")
        self._R_skin = [
            _id(model, geom, n) for n in (
                "wm_right",
                "wm_right_green", "wm_right_pith", "wm_right_face", "wm_right_core",
                "wm_right_seed1", "wm_right_seed2", "wm_right_seed3", "wm_right_seed4",
                "wm_right_seed5", "wm_right_seed6", "wm_right_seed7",
            )
        ]

        # Body qpos addresses for teleporting halves
        body_L = _id(model, body, "wm_half_L")
        body_R = _id(model, body, "wm_half_R")
        body_W = _id(model, body, "watermelon")
        jnt_L  = model.body_jntadr[body_L]
        jnt_R  = model.body_jntadr[body_R]
        jnt_W  = model.body_jntadr[body_W]
        self._qa_L = model.jnt_qposadr[jnt_L]   # 7 floats: pos + quat
        self._qa_R = model.jnt_qposadr[jnt_R]
        self._qa_W = model.jnt_qposadr[jnt_W]

        # qvel addresses for launching the halves
        self._qv_L = model.jnt_dofadr[jnt_L]    # 6 floats: v + omega
        self._qv_R = model.jnt_dofadr[jnt_R]

        # Equality weld indices
        self._eq_wm  = _id(model, eq, "wm_weld")
        self._eq_L   = _id(model, eq, "wm_L_weld")
        self._eq_R   = _id(model, eq, "wm_R_weld")

        # Sensor addresses
        sn = mujoco.mjtObj.mjOBJ_SENSOR
        self._adr_wm_p = model.sensor_adr[_id(model, sn, "wm_pos")]    # x,y,z of wm_center

        self._cut_fired = False

    @property
    def cut_fired(self):
        return self._cut_fired

    # ------------------------------------------------------------------
    def _in_contact(self, model, data):
        """True if blade_EDGE_trigger touches wm_whole this step."""
        for ci in range(data.ncon):
            c = data.contact[ci]
            g1, g2 = c.geom1, c.geom2
            if (g1 == self._blade_edge_id and g2 == self._wm_id) or \
               (g2 == self._blade_edge_id and g1 == self._wm_id):
                return True
        return False

    def step(self, model, data):
        """Call once per simulation step. Returns True on the cut frame."""
        if self._cut_fired:
            return False
        if not self._in_contact(model, data):
            return False

        self._fire_cut(model, data)
        return True

    def _fire_cut(self, model, data):
        sd   = data.sensordata
        wm_x = float(sd[self._adr_wm_p])
        wm_y = float(sd[self._adr_wm_p + 1])
        wm_z = float(sd[self._adr_wm_p + 2])

        # --- Hide whole watermelon ---
        model.geom_rgba[self._wm_vis_id,  3] = 0.0
        model.geom_rgba[self._wm_stem_id, 3] = 0.0
        model.geom_contype[self._wm_id]    = 0
        model.geom_conaffinity[self._wm_id] = 0

        # --- Disable blade collision so it doesn't push halves off ---
        model.geom_contype[self._blade_geom_id]    = 0
        model.geom_conaffinity[self._blade_geom_id] = 0
        model.geom_contype[self._blade_edge_id]    = 0
        model.geom_conaffinity[self._blade_edge_id] = 0

        # --- Release watermelon weld and parking welds ---
        data.eq_active[self._eq_wm] = 0
        data.eq_active[self._eq_L]  = 0
        data.eq_active[self._eq_R]  = 0

        # --- Read knife orientation to find the actual cutting plane ---
        # data.xmat[body_id] is a 3×3 row-major rotation matrix (body→world).
        # Column 0 = body +x axis in world = blade edge direction.
        xmat    = data.xmat[self._knife_body_id].reshape(3, 3)
        knife_x = xmat[:, 0].copy()
        knife_x /= max(float(np.linalg.norm(knife_x)), 1e-8)

        # Project onto the horizontal plane: halves must separate sideways on the table,
        # not into it or off it.
        knife_x_h = knife_x.copy()
        knife_x_h[2] = 0.0
        kn = float(np.linalg.norm(knife_x_h))
        if kn < 0.15:          # nearly vertical edge — fall back to world X
            knife_x_h = np.array([1.0, 0.0, 0.0])
        else:
            knife_x_h /= kn

        # Quaternion aligning half-body local +x with the horizontal cut direction.
        # Both halves use the same quat: left half has its cut-face geoms at local +x,
        # right half has them at local -x — so orientation is already mirrored by design.
        half_quat = _x_align_quat(knife_x_h)

        # Place halves 3 cm above WM centre so they land cleanly, ±2 cm along cut normal.
        launch_z = wm_z + 0.03
        off      = knife_x_h * 0.020          # 2 cm offset along cut direction

        # Left half: in the −cut-normal direction
        data.qpos[self._qa_L:self._qa_L + 3] = [wm_x - off[0], wm_y - off[1], launch_z]
        data.qpos[self._qa_L + 3:self._qa_L + 7] = half_quat
        data.qvel[self._qv_L:self._qv_L + 3] = (
            -knife_x_h * _SEPARATE_SPEED + np.array([0.0, 0.0, _UP_SPEED])
        )
        data.qvel[self._qv_L + 3:self._qv_L + 6] = [0.0, 0.0, 0.0]

        # Right half: in the +cut-normal direction
        data.qpos[self._qa_R:self._qa_R + 3] = [wm_x + off[0], wm_y + off[1], launch_z]
        data.qpos[self._qa_R + 3:self._qa_R + 7] = half_quat
        data.qvel[self._qv_R:self._qv_R + 3] = (
            +knife_x_h * _SEPARATE_SPEED + np.array([0.0, 0.0, _UP_SPEED])
        )
        data.qvel[self._qv_R + 3:self._qv_R + 6] = [0.0, 0.0, 0.0]

        # --- Reveal cut-face geometry on both halves ---
        for gid in self._L_skin:
            model.geom_rgba[gid, 3] = 1.0
        for gid in self._R_skin:
            model.geom_rgba[gid, 3] = 1.0

        mujoco.mj_forward(model, data)
        self._cut_fired = True

    def reset(self, model, data):
        """Undo all visual mutations. Call before mj_resetDataKeyframe."""
        model.geom_rgba[self._wm_vis_id,  3] = 1.0
        model.geom_rgba[self._wm_stem_id, 3] = 1.0
        model.geom_contype[self._wm_id]    = 1
        model.geom_conaffinity[self._wm_id] = 1

        model.geom_contype[self._blade_geom_id]    = 1
        model.geom_conaffinity[self._blade_geom_id] = 1
        model.geom_contype[self._blade_edge_id]    = 1
        model.geom_conaffinity[self._blade_edge_id] = 1

        for gid in self._L_skin:
            model.geom_rgba[gid, 3] = 0.0
        for gid in self._R_skin:
            model.geom_rgba[gid, 3] = 0.0

        data.eq_active[self._eq_wm] = 1
        data.eq_active[self._eq_L]  = 1
        data.eq_active[self._eq_R]  = 1

        self._cut_fired = False
