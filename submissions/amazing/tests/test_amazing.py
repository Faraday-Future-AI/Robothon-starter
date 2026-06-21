"""Regression tests for AMAZING: the 17 console-task gates, the scene compile + un-actuated
controls, button operation, the long-horizon mission, disturbance recovery, the min-jerk
ablation, and seeded robustness. Run: pytest -q"""
import mujoco
from amazing import model as M, benchmark, tasks
from amazing.control import AmazingController


def test_scene_compiles_and_controls_unactuated():
    m, d = M.make_scene()
    assert m.nu == 3                       # exactly the 3 arm-joint actuators
    for name in M.CONTROLS:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name + "_j")
        assert not any(int(m.actuator_trnid[a, 0]) == jid for a in range(m.nu))


def test_all_console_gates_pass():
    res = benchmark.run_suite()
    failed = [r["task"] for r in res if not r["passed"]]
    assert not failed, f"failed: {failed}"
    assert len(res) == 17


def test_press_recovers_under_disturbance():
    m, d = M.make_scene()
    c = AmazingController(m, d)
    r = c.operate_under_disturbance("btn_power", dist_N=2.5)
    assert r["peak_force"] >= 0.8, r            # press still confirmed despite the external shove


def test_minjerk_beats_naive():
    a = benchmark.ablation_minjerk()
    assert a["minjerk_mean_mm"] < a["naive_mean_mm"]   # motion shaping is more accurate
    assert a["minjerk_mean_mm"] < 7.0                  # sub-7mm headline precision


def test_button_operation():
    m, d = M.make_scene()
    c = AmazingController(m, d)
    r = c.operate_button("btn_power")
    assert r["peak_force"] >= 0.8


def test_long_horizon_mission():
    r = tasks.t11_startup_mission()
    assert r["passed"] and r["n_steps"] >= 5


def test_robustness_under_randomization():
    r = benchmark.robustness_sweep(n=6)
    assert r["success_rate"] >= 0.99, r


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
