"""
Unit tests for the FF Master watermelon-cut submission.

Run with:  pytest tests/test_cut_controller.py -v
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import pytest
import mujoco

from src.robot_arm_controller import RobotArmController, ArmConfig
from src.episode_logger       import EpisodeLogger, LogConfig
from src.feedback_controller  import FeedbackController, _ARM_LIMITS


# ── ArmConfig / RobotArmController ────────────────────────────────────

class TestArmConfig:
    def test_default_phases_present(self):
        cfg = ArmConfig()
        for attr in ("home", "approach_end", "strike", "slice_arc",
                     "slice_target", "retract", "knife_down", "sweep_end", "lift_pose"):
            assert hasattr(cfg, attr), f"ArmConfig missing '{attr}'"

    def test_durations_positive(self):
        cfg = ArmConfig()
        for attr in ("approach_dur", "pre_contact_dur", "penetrate_dur",
                     "slice_dur", "retract_dur"):
            assert getattr(cfg, attr) > 0, f"{attr} must be positive"

    def test_contact_dist_positive(self):
        assert ArmConfig().contact_dist_m > 0


class TestRobotArmController:
    def test_initial_phase(self):
        arm = RobotArmController(ArmConfig())
        assert arm.phase == "APPROACH"

    def test_ctrl_target_shape(self):
        arm = RobotArmController(ArmConfig())
        out = arm.ctrl_target(0.0)
        assert out.shape == (5,), "ctrl_target must return 5-element array"

    def test_approach_advances_to_align(self):
        arm = RobotArmController(ArmConfig())
        cfg = ArmConfig()
        # Advance past approach_dur
        arm.ctrl_target(cfg.approach_dur + 0.1)
        assert arm.phase == "ALIGN"

    def test_align_triggers_on_proximity(self):
        arm = RobotArmController(ArmConfig())
        arm.ctrl_target(ArmConfig().approach_dur + 0.1)  # advance to ALIGN
        blade = np.array([0.0, 0.0, 0.0])
        wm    = np.array([0.10, 0.0, 0.0])  # 10 cm away — within 13 cm threshold
        arm.ctrl_target(1.5, blade_xyz=blade, wm_xyz=wm)
        assert arm.phase == "CONTACT"

    def test_notify_cut_advances_to_slice(self):
        arm = RobotArmController(ArmConfig())
        arm.ctrl_target(ArmConfig().approach_dur + 0.1)
        arm.notify_cut(1.5)
        assert arm.phase == "SLICE"

    def test_force_adaptive_slice_early_exit(self):
        """Force drops → SLICE exits early after ≥ 60% of slice_dur."""
        arm = RobotArmController(ArmConfig())
        cfg = ArmConfig()
        arm.ctrl_target(cfg.approach_dur + 0.1)
        arm.notify_cut(2.0)
        t_slice_start = 2.0
        # At 62% of duration with zero force — should exit to RETRACT
        arm.ctrl_target(t_slice_start + cfg.slice_dur * 0.62,
                        touch_N=0.0)
        assert arm.phase == "RETRACT"

    def test_force_adaptive_slice_held_under_force(self):
        """High force → SLICE extends beyond slice_dur."""
        arm = RobotArmController(ArmConfig())
        cfg = ArmConfig()
        arm.ctrl_target(cfg.approach_dur + 0.1)
        arm.notify_cut(2.0)
        t_slice_start = 2.0
        # At 110% of normal duration with high force — should still be in SLICE
        arm.ctrl_target(t_slice_start + cfg.slice_dur * 1.10,
                        touch_N=200.0)
        assert arm.phase == "SLICE"

    def test_reset_restores_approach(self):
        arm = RobotArmController(ArmConfig())
        arm.ctrl_target(ArmConfig().approach_dur + 0.5)
        assert arm.phase == "ALIGN"
        arm.reset()
        assert arm.phase == "APPROACH"

    def test_second_cut_sequence(self):
        arm = RobotArmController(ArmConfig())
        cfg = ArmConfig()
        arm.ctrl_target(cfg.approach_dur + 0.1)
        arm.notify_cut(2.0)
        arm.ctrl_target(2.0 + cfg.slice_dur * 0.62, touch_N=0.0)  # early exit
        arm.ctrl_target(5.0)   # RETRACT → DONE
        arm.notify_reposition(5.5)
        assert arm.phase == "REPOSITION2"

    def test_sweep_sequence_after_done2(self):
        arm = RobotArmController(ArmConfig())
        arm._phase = "DONE2"
        arm.notify_sweep(10.0)
        assert arm.phase == "KNIFE_DOWN"


# ── EpisodeLogger ──────────────────────────────────────────────────────

class TestEpisodeLogger:
    def test_initial_state(self):
        ep = EpisodeLogger(0)
        assert not ep.success
        assert ep.cut_time is None
        assert ep.max_force == 0.0

    def test_mark_success(self):
        ep = EpisodeLogger(0)
        ep.mark_success(2.3)
        assert ep.success
        assert abs(ep.cut_time - 2.3) < 1e-9

    def test_step_accumulates_posture(self):
        ep = EpisodeLogger(0)
        ep.step(0.1, "APPROACH", 0.5, 0.0, 0.05)
        ep.step(0.2, "APPROACH", 0.4, 0.0, 0.10)
        assert abs(ep.posture_rms_mean - 0.075) < 1e-9

    def test_timeout_failure(self):
        cfg = LogConfig(cut_timeout=2.0)
        ep  = EpisodeLogger(0, cfg)
        result = ep.step(2.1, "ALIGN", 0.3, 0.0, 0.0)
        assert result == "timeout"

    def test_excess_force_failure(self):
        cfg = LogConfig(max_touch_force=100.0)
        ep  = EpisodeLogger(0, cfg)
        result = ep.step(1.0, "CONTACT", 0.1, 150.0, 0.0)
        assert result == "excess_force"

    def test_to_dict_keys(self):
        ep = EpisodeLogger(1)
        ep.mark_success(2.5)
        ep.finalize(True, 2.5)
        d = ep.to_dict()
        for key in ("ep", "success", "cut_time_s", "min_blade_mm",
                    "max_force_N", "posture_rms_rad", "cut_quality_pct", "failure"):
            assert key in d, f"to_dict missing '{key}'"

    def test_cut_quality_tracking(self):
        ep = EpisodeLogger(0)
        ep.step(1.0, "SLICE", 0.05, 50.0, 0.05, cut_quality=85.0)
        ep.step(1.1, "SLICE", 0.04, 55.0, 0.05, cut_quality=90.0)
        ep.step(1.2, "APPROACH", 0.10, 0.0, 0.05, cut_quality=50.0)  # not tracked (not SLICE)
        assert abs(ep.cut_quality_mean - 87.5) < 0.1


# ── FeedbackController ─────────────────────────────────────────────────

_SCENE = pathlib.Path(__file__).parent.parent / "assets" / "scene_robot.xml"


class TestFeedbackController:
    @pytest.fixture(scope="class")
    @classmethod
    def model_data(cls):
        model = mujoco.MjModel.from_xml_path(str(_SCENE))
        data  = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        return model, data

    @pytest.fixture(scope="class")
    @classmethod
    def fb(cls, model_data):
        model, _ = model_data
        return FeedbackController(model)

    def test_correction_shape(self, fb, model_data):
        model, data = model_data
        dq = fb.compute_correction(model, data, np.array([0.4, -0.25, 0.8]))
        assert dq.shape == (5,), "correction must be shape (5,)"

    def test_correction_clipped(self, fb, model_data):
        model, data = model_data
        dq = fb.compute_correction(model, data, np.array([5.0, 5.0, 5.0]))
        assert np.all(np.abs(dq) <= 0.07 + 1e-9), "correction must be ≤ max_dq=0.07"

    def test_servo_within_joint_limits(self, fb, model_data):
        model, data = model_data
        nominal = np.array([-0.70, 0.0, 0.0, -0.65, 0.0])
        ctrl = fb.servo(model, data, np.array([0.4, -0.25, 0.8]), nominal)
        assert ctrl.shape == (5,)
        assert np.all(ctrl >= _ARM_LIMITS[:, 0] - 1e-9)
        assert np.all(ctrl <= _ARM_LIMITS[:, 1] + 1e-9)

    def test_zero_error_zero_correction(self, fb, model_data):
        model, data = model_data
        # If target = current blade position, correction should be near zero
        blade_pos = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "blade_tip")]
        dq = fb.compute_correction(model, data, blade_pos.copy())
        assert np.all(np.abs(dq) < 1e-6), "zero positional error must give zero correction"


# ── MuJoCo scene validation ────────────────────────────────────────────


class TestScene:
    @pytest.fixture(scope="class")
    @classmethod
    def model(cls):
        return mujoco.MjModel.from_xml_path(str(_SCENE))

    def test_scene_loads(self, model):
        assert model.ngeom > 0

    def test_required_sensors(self, model):
        sn = mujoco.mjtObj.mjOBJ_SENSOR
        for name in ("blade_touch", "blade_vel", "blade_accel", "blade_gyro",
                     "blade_ori", "blade_linv",
                     "blade_pos", "wm_pos", "left_pos",
                     "ft_touch_index", "ft_touch_middle", "ft_touch_ring",
                     "ft_touch_pinky", "ft_touch_thumb",
                     "gh_touch_index", "gh_touch_middle", "gh_touch_ring",
                     "gh_touch_pinky", "gh_touch_thumb"):
            sid = mujoco.mj_name2id(model, sn, name)
            assert sid != -1, f"Sensor '{name}' missing from scene"

    def test_total_sensor_count(self, model):
        assert model.nsensor >= 19, f"Expected ≥19 sensors (9 blade+wm + 5 fingertip + 5 grip), got {model.nsensor}"

    def test_sensor_types_coverage(self, model):
        """Verify ≥ 6 distinct MuJoCo sensor types are used."""
        sn = mujoco.mjtObj.mjOBJ_SENSOR
        type_ids = set()
        for name in ("blade_touch", "blade_vel", "blade_accel", "blade_gyro",
                     "blade_ori", "blade_linv", "blade_pos"):
            sid = mujoco.mj_name2id(model, sn, name)
            if sid != -1:
                type_ids.add(model.sensor_type[sid])
        assert len(type_ids) >= 6, f"Expected ≥6 sensor types, got {len(type_ids)}"

    def test_finger_actuators(self, model):
        assert model.nu >= 30, "Expected ≥30 actuators (arm + waist + head + fingers)"

    def test_weld_constraints(self, model):
        eq = mujoco.mjtObj.mjOBJ_EQUALITY
        for name in ("wm_weld", "wm_L_weld", "wm_R_weld", "wm_qA_weld", "wm_qB_weld"):
            eid = mujoco.mj_name2id(model, eq, name)
            assert eid != -1, f"Equality constraint '{name}' missing"

    def test_watermelon_geoms(self, model):
        geom_t = mujoco.mjtObj.mjOBJ_GEOM
        for name in ("wm_whole", "wm_left_col", "wm_right_col",
                     "wm_qA_col", "wm_qB_col"):
            gid = mujoco.mj_name2id(model, geom_t, name)
            assert gid != -1, f"Geom '{name}' missing"

    def test_simulation_step(self, model):
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_step(model, data)  # must not raise
        assert data.time > 0
