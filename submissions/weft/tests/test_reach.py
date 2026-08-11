"""Workspace reachability: the geometry must actually cover the sheet.

This is a regression test in the literal sense — the first arm layout could not
reach the far half of the cloth with a vertical jaw, and nothing in the sim
complained. It just quietly missed every grasp. Reachability is a property of
the link lengths and mounting positions, so it gets asserted, not eyeballed.
"""
import os
import numpy as np
import mujoco
import pytest

mujoco.mj_loadAllPluginLibraries(os.path.join(os.path.dirname(mujoco.__file__), "plugin"))

from weft.mjcf import TABLE_TOP, ClothSpec, build_scene, default_arms
from weft.robot import approach_frame, ik_solve, make_handle

TOL_MM = 8.0


@pytest.fixture(scope="module")
def cell():
    arms = default_arms()
    scene = build_scene(arms)
    model = mujoco.MjModel.from_xml_string(scene.xml)
    handles = {a.name: make_handle(model, a.name) for a in arms}
    return model, handles, mujoco.MjData(model)


def _own_half(cloth: ClothSpec, arm_name: str):
    """Grasp points each arm is responsible for, plus overlap past the centre."""
    nx, ny = cloth.count
    half = (nx - 1) * cloth.spacing / 2
    xs = np.linspace(-half, half, 5)
    ys = np.linspace(-half, half, 5)
    lo, hi = (-half, 0.05) if arm_name == "left" else (-0.05, half)
    return [(x, y) for x in xs for y in ys if lo <= x <= hi]


@pytest.mark.parametrize("arm_name", ["left", "right"])
def test_arm_covers_its_half_of_the_sheet(cell, arm_name):
    model, handles, scratch = cell
    cloth = ClothSpec()
    down = approach_frame([0, 0, -1], [1, 0, 0])
    bad = []
    for x, y in _own_half(cloth, arm_name):
        target = np.array([x, y, TABLE_TOP + 0.015])
        _, err = ik_solve(model, handles[arm_name], target, down, scratch=scratch)
        if err * 1000 > TOL_MM:
            bad.append((round(x, 3), round(y, 3), round(err * 1000, 1)))
    assert not bad, f"{arm_name} arm cannot reach (x, y, err_mm): {bad}"


def test_lift_clearance(cell):
    """Both arms must also reach the lifted pose the fold/drape tasks use."""
    model, handles, scratch = cell
    down = approach_frame([0, 0, -1], [1, 0, 0])
    for name, sign in (("left", -1), ("right", 1)):
        target = np.array([sign * 0.10, 0.0, TABLE_TOP + 0.30])
        _, err = ik_solve(model, handles[name], target, down, scratch=scratch)
        assert err * 1000 < TOL_MM, f"{name} cannot reach lift pose: {err*1000:.1f}mm"
