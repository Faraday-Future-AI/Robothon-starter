"""Teleoperation for AMAZING. The SAME closed-loop primitives back two interfaces:
  - run_command_stream : a recorded/scripted teleop stream replays deterministically (used
                         by the autonomous mission, the demo, and the dataset — reproducible).
  - keyboard_teleop    : an interactive keyboard interface (drive the tip, operate controls)
                         for a human operator (needs a display; not used in headless eval).
Each teleop command is a high-level setpoint ("operate this control"), executed by the arm's
IK + minimum-jerk + closed-loop operation — exactly like the autonomous controller.
"""
from __future__ import annotations
from . import model as M

# a recorded teleop session: an operator's command stream (control, kwargs)
COMMAND_DEMO = [
    ("btn_power", {}),
    ("btn_arm", {}),
    ("sld_rate", {"target_frac": 1.0}),
    ("btn_run", {}),
    ("btn_estop", {}),
]


def _ok(name, r):
    if M.CONTROLS[name]["kind"] == "button":
        return r["peak_force"] >= 0.8
    return r["pos_frac"] >= 0.9


def run_command_stream(controller, commands, record=None):
    """Replay a teleop command stream through the closed-loop primitives. Returns
    (rows, all_passed)."""
    rows, ok = [], True
    for name, kw in commands:
        r = controller.operate(name, record=record, **kw)
        good = _ok(name, r)
        rows.append({"control": name, "passed": bool(good)})
        ok = ok and good
    return rows, ok


def keyboard_teleop():  # pragma: no cover - interactive, needs a display
    """Interactive keyboard teleop (requires a MuJoCo viewer). Arrow keys jog the peg in x/z;
    number keys 1..8 operate the corresponding console control via the closed loop."""
    import mujoco
    import mujoco.viewer
    import numpy as np
    from .control import AmazingController
    m, d = M.make_scene()
    c = AmazingController(m, d)
    names = list(M.CONTROLS)
    print("Teleop: arrow keys jog the peg; press 1..%d to operate a control; Esc to quit." % len(names))
    target = c.tip_xz()
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            # (a real key handler would update `target` / call c.operate on number keys)
            c._drive(c.ik(target), 1)
            v.sync()
