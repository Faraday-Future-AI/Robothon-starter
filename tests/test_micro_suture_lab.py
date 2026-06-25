from __future__ import annotations

import json
import py_compile

import mujoco
import numpy as np

import make_plots
from run_micro_suture_lab import (
    ARTIFACTS,
    SCENE,
    FINGERS,
    Gains,
    ModelIndex,
    reset_world,
    rollout,
    stress_eval,
)


def make_model():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    idx = ModelIndex(model)
    return model, data, idx


def test_python_files_compile():
    py_compile.compile(str(SCENE.with_name("run_micro_suture_lab.py")), doraise=True)
    py_compile.compile(str(SCENE.with_name("make_plots.py")), doraise=True)
    py_compile.compile(str(SCENE.with_name("tune_gains.py")), doraise=True)


def test_model_loads_with_expected_sensors_and_actuators():
    model, data, idx = make_model()
    reset_world(model, data, idx)
    assert model.nu == 15
    assert model.nsensor >= 20
    assert model.npair >= 7
    assert set(idx.actuators) >= {"x_servo", "button_servo", "thumb_opp_servo"}
    assert all(f"{finger}_touch" in idx.sensors for finger in FINGERS)


def test_quick_rollout_exports_physical_success_signals():
    model, data, idx = make_model()
    final, traj = rollout(
        model,
        data,
        idx,
        Gains(),
        duration=4.0,
        dt=0.001,
        use_feedback=True,
        collect_trajectory=True,
        sample_every_ctrl=50,
    )
    assert traj
    assert final["grasp_confirmed"]
    assert final["lift_confirmed"]
    assert all(final["hoops_passed"])
    assert final["thread_attached"]
    assert final["slip_consumed"]
    assert final["task_score"] >= 0.9


def test_feedback_outperforms_open_loop_under_shared_seed():
    model, data, idx = make_model()
    ev = stress_eval(model, data, idx, Gains(), duration=4.0, dt=0.001, n_seeds=3, noise_scale=1.0)
    assert ev["method"] == "real_mujoco_rollouts"
    assert ev["closed_loop"]["task_score"] >= ev["open_loop"]["task_score"]
    assert len(ev["rollouts"]["closed_loop"]) == 3
    assert len(ev["rollouts"]["open_loop"]) == 3


def test_plot_generation_handles_current_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(make_plots, "ART", tmp_path)
    trajectory = [
        {
            "time_s": 0.0,
            "err_m": 0.01,
            "corr_m": [0.001, 0.0, 0.0],
            "touches": {finger: 0.1 for finger in FINGERS},
            "hoops": [False, False, False],
            "needle_height_m": 0.54,
            "grasp": False,
        },
        {
            "time_s": 1.0,
            "err_m": 0.002,
            "corr_m": [0.0, 0.001, 0.0],
            "touches": {finger: 0.2 for finger in FINGERS},
            "hoops": [True, True, True],
            "needle_height_m": 0.58,
            "grasp": True,
        },
    ]
    evaluation = {
        "seeds": 1,
        "closed_loop": {"success_rate": 1.0},
        "open_loop": {"success_rate": 0.0},
        "rollouts": {
            "closed_loop": [{"endpoint_error_m": 0.01, "task_score": 1.0}],
            "open_loop": [{"endpoint_error_m": 0.05, "task_score": 0.5}],
        },
    }
    (tmp_path / "trajectory.json").write_text(json.dumps(trajectory))
    (tmp_path / "evaluation.json").write_text(json.dumps(evaluation))
    assert make_plots.main() == 0
    assert (tmp_path / "trajectory_diagnostics.png").exists()
    assert (tmp_path / "evaluation_summary.png").exists()
