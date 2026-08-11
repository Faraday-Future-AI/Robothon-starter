"""Claims the write-up rests on, asserted against the simulation.

Each test pins one statement, so if the cell drifts the claim fails loudly rather
than quietly becoming untrue.

    python tests/test_cell.py        (or: python -m pytest tests -q)
"""

from __future__ import annotations

import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backstop.cell import DAMAGE_FORCE, N_PARTS  # noqa: E402
from backstop.faults import FaultInjector  # noqa: E402
from backstop.kinematics import ArmIK  # noqa: E402
from backstop.monitor import Monitor  # noqa: E402
from backstop.skills import Skills, run, tool_down  # noqa: E402
from backstop.task import Episode, EpisodeConfig  # noqa: E402


def _fresh(fault: str = "none") -> Episode:
    ep = Episode()
    ep.reset(EpisodeConfig(seed=0, fault=fault))
    return ep


def test_cell_starts_clean():
    """No self-inflicted contact at t=0.

    Worth pinning: this scene once started with the shoulder link buried in its
    own pedestal (reported at 1e17 N) and the debris body a metre below the floor.
    """
    ep = _fresh()
    assert ep.cell.peak_hardware_contact() < 5.0


def test_every_task_pose_is_reachable():
    """IK reaches every grasp and every insertion, with orientation."""
    ep = _fresh()
    c, ik, mat = ep.cell, ArmIK(ep.cell), tool_down()
    worst = 0.0
    for i in range(N_PARTS):
        target = c.data.site_xpos[c.part_top[i]] + np.array([0.0, 0.0, 0.02])
        _, err, _ = ik.solve(np.asarray(target), mat)
        worst = max(worst, err)
    for s in ("a", "b", "c"):
        for dz in (0.22, 0.13):
            _, err, _ = ik.solve(c.slot_pos(s) + np.array([0.0, 0.0, dz]), mat)
            worst = max(worst, err)
    assert worst < 0.003, f"worst reach error {worst*1000:.1f} mm"


def test_nominal_cycle_fills_the_fixture():
    """With no fault, all three parts end up seated and nothing gets crushed."""
    ep = _fresh()
    sk = Skills(ep)
    for i, slot in enumerate("abc"):
        ep.phase = f"pick:{i}"
        assert run(ep, sk.pick(i)), f"pick {i} failed"
        ep.phase = f"place:{slot}"
        run(ep, sk.place(slot))
    assert ep.metrics.seated == N_PARTS, f"only {ep.metrics.seated}/3 seated"
    assert ep.metrics.damage_events == 0
    assert ep.metrics.peak_contact < DAMAGE_FORCE


def test_monitor_cannot_see_the_injector():
    """The monitor's inputs contain nothing the fault injector wrote.

    Structural, not behavioural: if the monitor ever reaches for part poses or the
    injector's record, detection rate stops meaning anything.

    Checked by walking the AST for real attribute accesses, not by grepping the
    text — the module's own docstring explains that it must not touch the fault
    injector, and a substring search flags that sentence as a violation.
    """
    import ast
    import inspect

    import backstop.monitor as mon

    forbidden = {"part_pos", "part_seated", "which_slot", "injector", "part_upright",
                 "part_axis", "geom_friction", "part_geom", "record"}
    tree = ast.parse(inspect.getsource(mon))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    leaked = (used | names) & forbidden
    assert not leaked, f"monitor reaches for privileged state: {sorted(leaked)}"


def test_fault_free_run_raises_no_alarm():
    """The honesty anchor: nothing fires when nothing is wrong."""
    ep = _fresh()
    monitor = Monitor(ep)
    ep.monitor = monitor
    ep.injector = FaultInjector(ep.cell, ep.config)
    sk = Skills(ep)
    for i, slot in enumerate("abc"):
        monitor.reset_expectations(carrying=False)
        ep.phase = f"pick:{i}"
        run(ep, sk.pick(i))
        monitor.reset_expectations(carrying=True, descending=True)
        ep.phase = f"place:{slot}"
        run(ep, sk.place(slot))
    assert not monitor.alarms, f"false alarms: {[a.kind for a in monitor.alarms]}"


def test_slip_fault_actually_drops_the_part():
    """The injected slip changes the world, not a flag."""
    ep = _fresh("slip")
    ep.config.fault_part = 1
    injector = FaultInjector(ep.cell, ep.config)
    ep.injector = injector
    sk = Skills(ep)
    ep.phase = "pick:1"
    assert run(ep, sk.pick(1))
    ep.phase = "place:b"
    run(ep, sk.place("b"))
    assert injector.fired, "slip never fired"
    assert ep.cell.which_slot(1) is None, "part seated despite the slip"


def test_grip_saturation_is_below_the_damage_ceiling():
    """'The gripper cannot crush a part' is a property of the model."""
    ep = _fresh()
    c = ep.cell
    lo, hi = c.model.actuator_ctrlrange[c.grip_act]
    assert abs(lo) <= 45.0 and hi <= 45.0
    assert abs(lo) < DAMAGE_FORCE


def test_force_sign():
    """Pushing the tool down into the bench reads as an upward contact force."""
    ep = _fresh()
    c, arm = ep.cell, ep.arm
    arm.tare()
    target = c.tcp_pos.copy()
    target[2] = 0.30  # well inside the table
    mat = tool_down()
    for _ in range(1500):
        arm.hold(target, mat, yield_enabled=False)
        arm.grip(0.0)
        ep.step()
    force = arm.contact_force
    assert force[2] > 10.0, f"expected upward reaction, got {force}"


def test_seating_test_is_satisfiable():
    """A part placed by hand where a placement leaves it counts as seated."""
    ep = _fresh()
    c = ep.cell
    target = c.slot_pos("b")
    q = c.part_qadr[0]
    c.data.qpos[q : q + 3] = [target[0], target[1], target[2] + 0.035]
    c.data.qpos[q + 3 : q + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(c.model, c.data)
    assert c.part_seated(0, "b"), "a correctly placed part does not read as seated"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}: {exc}")
    print(f"\n{failures} failure(s)")
    raise SystemExit(1 if failures else 0)
