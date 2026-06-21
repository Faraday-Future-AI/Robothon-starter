"""Regression tests guarding the 100% suite, the honesty invariants, and reproducibility.
Run: pytest -q   (or: python run.py --quick)"""
import mujoco
import pytest
from astralabe import bench, benchmark, audit, tasks


def test_scene_variants_compile():
    for kw in (dict(want_dial=True), dict(want_dial=False, want_pad=True),
               dict(want_dial=True, want_pad=True)):
        m, d, info = bench.make_scene(**kw)
        assert m.nu == 15            # exactly the 15 finger/thumb actuators


def test_no_actuator_on_task_dof():
    r = audit.check_no_actuator_on_task_dof()
    assert r["passed"], r
    assert r["actuators_targeting_them"] == []


def test_all_task_gates_pass():
    results = benchmark.run_suite()
    failed = [r["task"] for r in results if not r["passed"]]
    assert not failed, f"tasks failed: {failed}"
    assert len(results) == 13


def test_audit_all_pass():
    rep = audit.run_audit(verbose=False)
    assert rep["all_passed"], rep
    assert len(rep["checks"]) == 6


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


def test_hero_stall_and_fine_index():
    t11 = tasks.t11_stall_proof()
    assert t11["passed"]
    t8 = tasks.t8_fine_index()
    assert t8["passed"] and abs(t8["error_deg"]) < 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
