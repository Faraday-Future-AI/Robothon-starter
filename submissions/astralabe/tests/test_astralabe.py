"""Regression tests guarding the 100% suite, the honesty invariants, and reproducibility.
Run: pytest -q   (or: python run.py --quick)"""
import mujoco
import pytest
from astralabe import bench, benchmark, audit, tasks, sensors as S


def test_scene_variants_compile():
    for kw in (dict(want_dial=True), dict(want_dial=False, want_pad=True),
               dict(want_dial=True, want_pad=True)):
        m, d, info = bench.make_scene(**kw)
        assert m.nu == 15            # exactly the 15 finger/thumb actuators
        assert m.nsensor >= 20       # declared touch + encoder + proprioception sensors


def test_declared_sensors_cross_validate():
    # tactile touch sensor agrees with mj_contactForce during a real press
    m, d, info = bench.make_scene(want_dial=False, want_pad=True)
    c = tasks.Controller(m, d, info)
    c.regulate_force("pad_g", 4.0)
    mujoco.mj_forward(m, d)
    assert S.touch_total(m, d) > 1.0
    assert abs(S.touch_total(m, d) - S.contact_force_on(m, d, S.gid(m, "pad_g"))) < 0.2
    # dial encoder sensor agrees with raw qpos
    m2, d2, info2 = bench.make_scene(want_dial=True)
    c2 = tasks.Controller(m2, d2, info2)
    c2.index_dial(12.0, tol_deg=0.6)
    mujoco.mj_forward(m2, d2)
    assert abs(S.dial_encoder_deg(m2, d2) - c2.dial_deg()) < 0.01


def test_no_actuator_on_task_dof():
    r = audit.check_no_actuator_on_task_dof()
    assert r["passed"], r
    assert r["actuators_targeting_them"] == []


def test_all_task_gates_pass():
    results = benchmark.run_suite()
    failed = [r["task"] for r in results if not r["passed"]]
    assert not failed, f"tasks failed: {failed}"
    assert len(results) == 22


def test_audit_all_pass():
    rep = audit.run_audit(verbose=False)
    assert rep["all_passed"], rep
    assert len(rep["checks"]) == 10


def test_dial_stalls_without_contact():
    r = audit.check_stall()
    assert r["passed"]
    assert r["moved_without_contact_deg"] < 1.0


def test_rotary_repeatability_under_threshold():
    rep = benchmark.repeatability(n=6)
    assert rep["abs_error_deg_mean"] < 1.0
    assert rep["success_rate"] == 1.0


def test_robustness_under_randomization():
    r = benchmark.robustness_sweep(n=8)
    assert r["success_rate"] >= 0.99, r


def test_feed_forward_beats_closed_loop():
    from astralabe import policy
    out = policy.compare_precision(targets=[12.0, 25.0, 33.0], verbose=False)
    # the data-fit feed-forward must be strictly tighter than pure closed-loop, arc-minute class
    assert out["feed_forward_abs_err_deg_mean"] < out["closed_loop_abs_err_deg_mean"]
    assert out["feed_forward_abs_err_deg_mean"] < 0.15


def test_hero_stall_and_fine_index():
    t11 = tasks.t11_stall_proof()
    assert t11["passed"]
    t8 = tasks.t8_fine_index()
    assert t8["passed"] and abs(t8["error_deg"]) < 1.0


# --- free-object dexterity invariants --------------------------------------------------
def test_grasp_scene_compiles_with_free_part():
    m, d, info = bench.make_grasp_scene(shape="knob")
    assert m.nu == 18                       # 15 finger/thumb + 3 wrist actuators (lift/roll/yaw)
    obj_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
    assert m.jnt_type[obj_jid] == mujoco.mjtJoint.mjJNT_FREE


def test_no_actuator_on_grasp_object():
    r = audit.check_no_actuator_on_grasp_object()
    assert r["passed"], r
    assert r["actuators_targeting_it"] == []


def test_part_falls_when_released():
    r = audit.check_part_falls_when_released()
    assert r["passed"], r
    assert r["sensor_matches_qpos"]


def test_grasp_repeatability_and_hold():
    r = benchmark.grasp_repeatability(n=6)
    assert r["success_rate"] == 1.0, r
    assert r["lift_rise_mm_mean"] > 50.0     # part lifted clear of the socket
    assert r["hold_drift_mm_worst"] < 12.0


def test_slip_recovery_beats_fixed_grip():
    r = benchmark.grasp_ablation(n=6)
    assert r["adaptive_grip_hold_rate"] >= 0.99, r
    assert r["fixed_grip_hold_rate"] < r["adaptive_grip_hold_rate"]
    assert r["reflex_latency_ms"] <= 4.0          # single-digit-ms reflex at 500 Hz


def test_in_hand_cap_twist():
    r = benchmark.twist_repeatability(n=5)
    assert r["success_rate"] == 1.0, r
    assert r["achieved_twist_deg_worst"] > 30.0    # a real in-hand re-index, every trial


def test_friction_cone_margin_measured():
    t = tasks.t21_friction_cone()
    assert t["passed"], t
    assert t["contacts"] >= 3                       # margin from multiple real contacts


def test_integrated_mission_all_phases_gated():
    m = tasks.t22_uncap_mission()
    assert m["passed"], m
    phases = [p["phase"] for p in m["phases"]]
    assert phases == ["1_grasp", "2_uncap_twist", "3_lift", "4_hold", "5_deliver"]
    assert all(p["passed"] for p in m["phases"])


def test_slip_reflex_is_load_bearing():
    r = audit.check_slip_reflex()
    assert r["passed"], r
    assert not r["fixed_grip_held"] and r["adaptive_grip_held"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
