"""Regression tests for DUET: the 15 cooperative gates, the cooperation verification,
the no-actuator invariant, scene compile, and seeded robustness. Run: pytest -q"""
import mujoco
from duet import bench, benchmark, coop_audit, tasks, sensors as S
from duet.control import DuetController


def test_scene_compiles_and_beam_unactuated():
    m, d, info = bench.make_scene()
    assert m.nu == 4                      # exactly the 4 arm joint actuators
    assert m.nsensor == 8                 # 2 pad touch + 4 joint proprioception + 2 beam encoder
    bj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "beam_j")
    assert not any(int(m.actuator_trnid[a, 0]) == bj for a in range(m.nu))


def test_declared_sensors_cross_validate():
    # per-arm touch sensor agrees with mj_contactForce; beam encoder agrees with qpos
    m, d, info = bench.make_scene()
    c = DuetController(m, d, info)
    c.hold_level(8.0, 700)
    mujoco.mj_forward(m, d)
    for side in bench.SIDES:
        assert S.pad_touch(m, d, side) > 0.5
        assert abs(S.pad_touch(m, d, side) - S.arm_force(m, d, info, side)) < 0.2
    assert abs(S.beam_encoder_deg(m, d) - S.beam_deg(m, d)) < 0.01


def test_all_cooperative_gates_pass():
    res = benchmark.run_suite()
    failed = [r["task"] for r in res if not r["passed"]]
    assert not failed, f"failed: {failed}"
    assert len(res) == 15


def test_slip_recovery_and_ablation():
    r = tasks.t13_slip_recovery_L()
    assert r["passed"] and r["partner_force_during_slip_N"] > 6.0
    a = benchmark.ablation()
    assert a["coordinated_min_total_held_N"] > 1.5 * a["uncoordinated_min_total_held_N"]


def test_cooperation_audit_passes():
    rep = coop_audit.run_audit(verbose=False)
    assert rep["all_passed"], rep
    assert len(rep["checks"]) == 6


def test_handoff_holds_the_beam():
    r = tasks.t5_handoff_LR()
    assert r["passed"] and r["beam_drift_deg"] < 1.5


def test_load_share_accuracy():
    r = tasks.t3_asymmetric_share(8.0, 0.75)
    assert r["passed"] and abs(r["share_L"] - 0.75) < 0.06


def test_robustness_under_randomization():
    r = benchmark.robustness_sweep(n=8)
    assert r["success_rate"] >= 0.99, r


def test_trio_scene_and_sensors():
    from duet import trio
    m, d, info = trio.make_trio_scene()
    assert m.nu == 6                      # 3 arms x 2 joints
    assert m.nsensor == 11                # 3 pad touch + 6 joint + 2 beam encoder
    bj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "beam_j")
    assert not any(int(m.actuator_trnid[a, 0]) == bj for a in range(m.nu))


def test_trio_suite_all_pass():
    from duet import tasks_trio
    res = tasks_trio.run_trio_suite()
    failed = [r["task"] for r in res if not r["passed"]]
    assert not failed, f"trio failed: {failed}"
    assert len(res) == 6


def test_trio_audit_passes():
    from duet import trio_audit
    rep = trio_audit.run_trio_audit(verbose=False)
    assert rep["all_passed"], rep
    assert len(rep["checks"]) == 5


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
