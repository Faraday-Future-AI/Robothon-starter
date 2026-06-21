"""The AMAZING task suite — 17 closed-loop console-operation tasks for the 3-DOF arm. Single
controls, a min-jerk reach-accuracy check, ordered long-horizon MISSIONS, a teleop replay,
disturbance-recovery, and a robustness run. Every task builds a fresh scene and verifies a
MEASURED signal.
"""
from __future__ import annotations
import numpy as np
from . import model as M
from .control import AmazingController

BTN_GATE = 0.8                                     # N — a confirmed button press
SLD_HI = 0.85                                      # fraction — slider driven to the high stop

# ordered missions: list of (control, action-kwargs, gate-fn(result)->bool)
STARTUP = ["btn_power", "btn_arm", "sld_rate", "btn_start", "btn_run"]
SHUTDOWN = ["btn_estop", "btn_purge", "btn_power"]


def _f(x):
    return float(round(x, 4))


def _ctrl():
    m, d = M.make_scene()
    return AmazingController(m, d)


def _do(c, name, **kw):
    """Operate one control and return (result, passed)."""
    r = c.operate(name, **kw)
    if M.CONTROLS[name]["kind"] == "button":
        return r, r["peak_force"] >= BTN_GATE
    return r, r["pos_frac"] >= SLD_HI


def _button_task(tid, name):
    c = _ctrl(); r, ok = _do(c, name)
    return {"task": tid, "name": f"Press {name}", "family": "button",
            "peak_force_N": _f(r["peak_force"]), "depth_mm": _f(r["depth_mm"]),
            "gate": f"contact force >= {BTN_GATE} N", "passed": bool(ok)}


def t1(): return _button_task("T1", "btn_power")
def t2(): return _button_task("T2", "btn_start")
def t3(): return _button_task("T3", "btn_purge")
def t4(): return _button_task("T4", "btn_arm")
def t5(): return _button_task("T5", "btn_run")
def t6(): return _button_task("T6", "btn_estop")


def t7_slider_rate():
    c = _ctrl(); r, ok = _do(c, "sld_rate", target_frac=1.0)
    return {"task": "T7", "name": "Drive rate slider to high", "family": "slider",
            "pos_frac": _f(r["pos_frac"]), "gate": f"position >= {SLD_HI}", "passed": bool(ok)}


def t8_slider_level():
    c = _ctrl(); r, ok = _do(c, "sld_level", target_frac=1.0)
    return {"task": "T8", "name": "Drive level slider to high", "family": "slider",
            "pos_frac": _f(r["pos_frac"]), "gate": f"position >= {SLD_HI}", "passed": bool(ok)}


def t9_reach_accuracy(targets=((0.29, 0.21), (0.255, 0.225), (0.27, 0.215))):
    """Reach free-space waypoints (clear of any control) and measure the min-jerk tip error."""
    c = _ctrl(); errs = []
    for tg in targets:
        c.reach(tg, 0.7, settle=260)
        errs.append(float(np.linalg.norm(c.tip_xz() - np.array(tg))))
    mean_mm = float(np.mean(errs)) * 1000
    return {"task": "T9", "name": "Minimum-jerk reach accuracy", "family": "motion",
            "mean_error_mm": _f(mean_mm), "max_error_mm": _f(max(errs) * 1000),
            "gate": "mean reach error < 12 mm", "passed": bool(mean_mm < 12.0)}


def t10_press_release():
    """Press a button then release — the spring must return it to rest (a real spring contact)."""
    c = _ctrl()
    r = c.operate_button("btn_run")
    rest = abs(c.ctrl_qpos("btn_run"))
    passed = r["peak_force"] >= BTN_GATE and rest < 0.003
    return {"task": "T10", "name": "Button press + spring release", "family": "button",
            "peak_force_N": _f(r["peak_force"]), "rest_after_mm": _f(rest * 1000),
            "gate": "pressed >0.8 N and returns to <3 mm", "passed": bool(passed)}


def _run_mission(c, steps):
    rows, ok = [], True
    for name in steps:
        kw = {"target_frac": 1.0} if M.CONTROLS[name]["kind"] == "slider" else {}
        r, good = _do(c, name, **kw)
        rows.append({"control": name, "passed": good})
        ok = ok and good
    return rows, ok


def t11_startup_mission():
    c = _ctrl(); rows, ok = _run_mission(c, STARTUP)
    return {"task": "T11", "name": "Startup mission (ordered)", "family": "long-horizon",
            "steps": rows, "n_steps": len(STARTUP), "gate": "every step verified in order",
            "passed": bool(ok)}


def t12_shutdown_mission():
    c = _ctrl(); rows, ok = _run_mission(c, SHUTDOWN)
    return {"task": "T12", "name": "Emergency shutdown mission", "family": "long-horizon",
            "steps": rows, "n_steps": len(SHUTDOWN), "gate": "every step verified in order",
            "passed": bool(ok)}


def t13_teleop_replay():
    """A recorded TELEOP command stream (a list of operate commands) replays deterministically
    through the SAME closed-loop primitives the keyboard teleop uses."""
    from .teleop import COMMAND_DEMO, run_command_stream
    c = _ctrl()
    rows, ok = run_command_stream(c, COMMAND_DEMO)
    return {"task": "T13", "name": "Teleop command replay", "family": "teleop",
            "commands": rows, "n_commands": len(COMMAND_DEMO),
            "gate": "every teleop command lands its control", "passed": bool(ok)}


def t14_full_mission():
    # full long-horizon run: startup, then purge + emergency stop (8 ordered, verified steps)
    c = _ctrl(); rows, ok = _run_mission(c, STARTUP + ["btn_purge", "btn_estop"])
    return {"task": "T14", "name": "Full console mission (long-horizon)", "family": "long-horizon",
            "steps": rows, "n_steps": len(rows), "gate": "every step verified", "passed": bool(ok)}


def t15_robustness():
    """The startup mission under a randomized console (button spring / friction)."""
    from . import benchmark
    r = benchmark.robustness_sweep(n=6)
    return {"task": "T15", "name": "Mission under domain randomization", "family": "robust",
            "success_rate": _f(r["success_rate"]), "trials": r["trials"],
            "gate": "mission succeeds across randomized physics", "passed": bool(r["success_rate"] >= 0.99)}


def t16_disturbance_recovery():
    """Press a button while an EXTERNAL force shoves the wrist sideways+down. The position
    servo rejects the disturbance and the press still lands — grip-under-disturbance."""
    c = _ctrl()
    r = c.operate_under_disturbance("btn_power", dist_N=2.5)
    return {"task": "T16", "name": "Press under 2.5 N wrist disturbance", "family": "recovery",
            "peak_force_N": _f(r["peak_force"]), "disturbance_N": 2.5,
            "gate": f"press confirmed (>= {BTN_GATE} N) despite the shove", "passed": bool(r["peak_force"] >= BTN_GATE)}


def t17_disturbance_sweep(levels=(0.0, 1.0, 2.0, 3.0)):
    """Sweep the disturbance force; the closed loop must recover (land the press) at every level.
    Reports the strongest shove survived."""
    rows, survived = [], 0.0
    for dN in levels:
        c = _ctrl()
        r = c.operate_under_disturbance("btn_run", dist_N=dN)
        ok = r["peak_force"] >= BTN_GATE
        rows.append({"disturbance_N": dN, "peak_force_N": _f(r["peak_force"]), "recovered": bool(ok)})
        if ok:
            survived = max(survived, dN)
    allok = all(x["recovered"] for x in rows)
    return {"task": "T17", "name": "Disturbance-rejection sweep", "family": "recovery",
            "levels": rows, "max_survived_N": _f(survived),
            "gate": "press recovered at every disturbance level", "passed": bool(allok)}


ALL_TASKS = [t1, t2, t3, t4, t5, t6, t7_slider_rate, t8_slider_level, t9_reach_accuracy,
             t10_press_release, t11_startup_mission, t12_shutdown_mission, t13_teleop_replay,
             t14_full_mission, t15_robustness, t16_disturbance_recovery, t17_disturbance_sweep]
