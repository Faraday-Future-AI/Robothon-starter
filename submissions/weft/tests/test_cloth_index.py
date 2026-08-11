"""Pin flexcomp's vertex ordering against the engine.

flexcomp flattens an (nx, ny) grid with the *second* index varying fastest.
Nothing in the model complains if you assume the opposite: every name still
resolves to a real vertex, the sheet still looks right, and the only symptom is
that a task reaches for the near-left corner and grasps the far-left one. So the
convention is asserted directly against compiled geometry.
"""
import os
import mujoco
import numpy as np

mujoco.mj_loadAllPluginLibraries(os.path.join(os.path.dirname(mujoco.__file__), "plugin"))

from weft.metrics import cloth_grid
from weft.mjcf import ClothSpec, build_scene, cloth_vertex_body


def _rest_scene(nx=4, ny=3, spacing=0.10):
    spec = ClothSpec(count=(nx, ny), spacing=spacing, pos=(0.0, 0.0, 0.5))
    model = mujoco.MjModel.from_xml_string(build_scene([], cloth=spec).xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return spec, model, data


def test_vertex_names_map_to_expected_positions():
    nx, ny, spacing = 4, 3, 0.10
    spec, model, data = _rest_scene(nx, ny, spacing)
    for ix in range(nx):
        for iy in range(ny):
            name = cloth_vertex_body(spec, ix, iy)
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            assert bid >= 0, f"missing body {name}"
            want = np.array([(ix - (nx - 1) / 2) * spacing,
                             (iy - (ny - 1) / 2) * spacing])
            assert np.allclose(data.xpos[bid][:2], want, atol=1e-9), (
                f"{name} at {data.xpos[bid][:2]}, expected {want}"
            )


def test_cloth_grid_matches_vertex_names():
    """metrics.cloth_grid must index the same way the names do."""
    nx, ny = 4, 3
    spec, model, data = _rest_scene(nx, ny)
    grid = cloth_grid(data, spec)
    assert grid.shape == (nx, ny, 3)
    for ix in range(nx):
        for iy in range(ny):
            bid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, cloth_vertex_body(spec, ix, iy)
            )
            assert np.allclose(grid[ix, iy], data.xpos[bid], atol=1e-9)


def test_rope_segment_count_matches_engine():
    """A cable composite makes count-1 bodies, not count."""
    from weft.mjcf import RopeSpec, rope_body, rope_segments

    spec = RopeSpec(count=8)
    model = mujoco.MjModel.from_xml_string(build_scene([], rope=spec).xml)
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
             for i in range(model.nbody)}
    generated = {rope_body(spec, i) for i in range(rope_segments(spec))}
    assert generated <= names, f"missing rope bodies: {generated - names}"
    assert len(generated) == sum(1 for n in names if n and n.startswith("ropeB"))
