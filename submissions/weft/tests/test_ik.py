"""IK robustness across the whole working volume, both jaw rolls.

The solver is damped least-squares with random restarts, so "does it converge"
is a statistical property, not a structural one. It gets measured on a grid
rather than assumed: an IK that silently returns an 80 mm miss turns every
downstream grasp into a near miss with no error anywhere.
"""
import os
import mujoco
import numpy as np
import pytest

mujoco.mj_loadAllPluginLibraries(os.path.join(os.path.dirname(mujoco.__file__), "plugin"))

from weft.mjcf import TABLE_TOP, build_scene, default_arms
from weft.robot import HOME_Q, approach_frame, ik_solve, make_handle


@pytest.fixture(scope="module")
def cell():
    arms = default_arms()
    model = mujoco.MjModel.from_xml_string(build_scene(arms).xml)
    return model, {a.name: make_handle(model, a.name) for a in arms}, mujoco.MjData(model)


# The declared working envelope, mirrored per arm. Measured, not guessed: the
# far cross-body corner runs out of arm at about 22 cm above the bench (error
# grows smoothly 0.1 mm -> 8.8 mm between z+0.60 and z+0.64 and no number of IK
# restarts recovers it), so the tasks stay inside this box.
Z_LEVELS = (0.015, 0.10, 0.20)
X_OVERLAP = 0.05


def _volume(arm_name):
    lo, hi = (-0.14, X_OVERLAP) if arm_name == "left" else (-X_OVERLAP, 0.14)
    for x in np.linspace(lo, hi, 4):
        for y in np.linspace(-0.14, 0.14, 4):
            for z in Z_LEVELS:
                yield np.array([x, y, TABLE_TOP + z])


@pytest.mark.parametrize("arm_name", ["left", "right"])
@pytest.mark.parametrize("hint", [[1, 0, 0], [0, 1, 0]])
def test_ik_converges_over_working_volume(cell, arm_name, hint):
    model, handles, scratch = cell
    rot = approach_frame([0, 0, -1], hint)
    misses = []
    for target in _volume(arm_name):
        # Seeded from home, which is what a task's first waypoint does.
        _, err = ik_solve(model, handles[arm_name], target, rot,
                          q_init=HOME_Q, scratch=scratch, restarts=10)
        if err > 0.002:
            misses.append((np.round(target, 3).tolist(), round(err * 1000, 1)))
    assert not misses, f"{arm_name} hint={hint} missed: {misses}"


@pytest.mark.parametrize("arm_name", ["left", "right"])
def test_ik_is_deterministic(cell, arm_name):
    """Same inputs, same solution — episodes have to be reproducible."""
    model, handles, scratch = cell
    rot = approach_frame([0, 0, -1], [0, 1, 0])
    target = np.array([0.0, 0.0, TABLE_TOP + 0.12])
    a, _ = ik_solve(model, handles[arm_name], target, rot, scratch=scratch)
    b, _ = ik_solve(model, handles[arm_name], target, rot, scratch=scratch)
    assert np.allclose(a, b)
