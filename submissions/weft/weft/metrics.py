"""Task metrics — every success criterion here is read off the physics state.

A deformable demo is unusually easy to fake. A cloth that looks folded from the
demo camera may be a crumpled heap seen from a flattering angle, and a rope that
looks knotted may simply be lying across itself. So no task in this project
succeeds because a script finished running; each one succeeds because a measured
quantity crossed a threshold, and the thresholds are stated up front.

The two that carry the most weight:

  * `fold_error` compares each vertex against the partner it should have landed
    on, so a cloth that was dragged into a neat pile instead of folded scores
    badly no matter how tidy it looks.
  * `capstan_test` is adversarial: after the rope is wrapped, we load one end
    hard and restrain the other barely. A wrap that is really gripping anchors
    the load; one that is merely lying against the post runs, and the metric
    says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .mjcf import ClothSpec, RopeSpec, rope_body, rope_segments


# --------------------------------------------------------------------------
# Cloth state
# --------------------------------------------------------------------------


def cloth_grid(data: mujoco.MjData, spec: ClothSpec) -> np.ndarray:
    """Cloth vertices as an (nx, ny, 3) array indexed [ix, iy].

    Matches flexcomp's flattening, k = iy + ny*ix (see cloth_vertex_body).
    """
    nx, ny = spec.count
    return data.flexvert_xpos[: nx * ny].reshape(nx, ny, 3)


def fold_error(data: mujoco.MjData, spec: ClothSpec, axis: str = "y") -> float:
    """Mean distance between each vertex and its mirror across the fold line.

    Zero means every point landed exactly on its partner — a perfect fold. The
    metric is blind to *where* on the table the fold ended up, which is correct:
    a fold translated 3 cm sideways is still a fold.
    """
    g = cloth_grid(data, spec)
    nx, ny, _ = g.shape
    if axis == "y":  # fold the low-y half onto the high-y half
        half = ny // 2
        a = g[:, :half]
        b = g[:, ny - 1 : ny - 1 - half : -1]
    else:  # fold the low-x half onto the high-x half
        half = nx // 2
        a = g[:half]
        b = g[nx - 1 : nx - 1 - half : -1]
    return float(np.linalg.norm(a - b, axis=-1).mean())


def flatness(data: mujoco.MjData, spec: ClothSpec) -> float:
    """Vertical spread of the sheet. A folded sheet is ~2 layers thick; a
    crumpled one is not."""
    z = cloth_grid(data, spec)[..., 2]
    return float(z.max() - z.min())


def edge_stretch(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Signed relative length change of every flex edge (+ stretched, - buckled)."""
    if model.nflexedge == 0:
        return np.zeros(0)
    rest = model.flexedge_length0
    good = rest > 1e-9
    if not good.any():
        return np.zeros(0)
    return data.flexedge_length[good] / rest[good] - 1.0


def max_edge_strain(model: mujoco.MjModel, data: mujoco.MjData, pct: float = 99.5) -> float:
    """How hard the sheet is being *pulled*, as a high percentile of tension.

    Guards against the classic cheat where a constraint drags the sheet into
    place by stretching it like rubber. Two details matter and both were learned
    the hard way:

    Tension only. Taking `abs()` of the length change also counts *compression*,
    and a fold is nothing but compression — the crease edges buckle by 20-30% by
    definition. An abs-based metric therefore reports a textbook fold as a
    catastrophic 30% strain and keeps reporting it after the sheet is released
    and sitting flat, which is what it did here before this was fixed.

    A percentile, not the max. A single edge spiking as a jaw closes on it says
    nothing about whether the sheet as a whole was hauled out of shape.
    """
    s = edge_stretch(model, data)
    if s.size == 0:
        return 0.0
    return float(np.percentile(np.clip(s, 0.0, None), pct))


def coverage(
    data: mujoco.MjData,
    spec: ClothSpec,
    target_center: np.ndarray,
    target_half: np.ndarray,
    margin: float = 0.02,
) -> float:
    """Fraction of the target object's top face that has cloth over it.

    The top face is sampled on a grid; a sample counts as covered when some
    cloth vertex sits within `margin` of it horizontally and above it.
    """
    g = cloth_grid(data, spec).reshape(-1, 3)
    cx, cy, cz = target_center
    hx, hy, hz = target_half
    us = np.linspace(cx - hx, cx + hx, 9)
    vs = np.linspace(cy - hy, cy + hy, 9)
    top = cz + hz
    covered = 0
    for u in us:
        for v in vs:
            d = np.linalg.norm(g[:, :2] - np.array([u, v]), axis=1)
            near = d < margin
            if near.any() and (g[near, 2] > top - 0.005).any():
                covered += 1
    return covered / (len(us) * len(vs))


# --------------------------------------------------------------------------
# Rope state
# --------------------------------------------------------------------------


def rope_points(model: mujoco.MjModel, data: mujoco.MjData, spec: RopeSpec) -> np.ndarray:
    """Centreline of the rope as an (n, 3) polyline."""
    ids = []
    for i in range(rope_segments(spec)):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rope_body(spec, i))
        if bid >= 0:
            ids.append(bid)
    return data.xpos[ids].copy()


def crossing_number(points: np.ndarray, min_separation: int = 3) -> int:
    """Signed crossings of the rope's projection onto the table plane.

    A straight or gently curved rope projects to zero crossings. An overhand
    knot projects to three. This is a topological read of the configuration, so
    it does not care how photogenic the rope looks — but it is a *projection*,
    which is why it is never used alone: a rope merely folded across itself also
    registers crossings. `pull_test` is what separates the two.
    """
    n = len(points)
    total = 0
    for i in range(n - 1):
        p1, p2 = points[i, :2], points[i + 1, :2]
        for j in range(i + min_separation, n - 1):
            q1, q2 = points[j, :2], points[j + 1, :2]
            if _segments_cross(p1, p2, q1, q2):
                total += 1
    return total


def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _segments_cross(p1, p2, q1, q2) -> bool:
    d1, d2 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    d3, d4 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def wrap_angle(points: np.ndarray, post_xy: np.ndarray, radius: float) -> float:
    """Total turning angle of the rope about a post, in radians.

    Accumulates unwrapped bearing changes for the stretch of rope inside an
    annulus around the post, so half a turn reads ~pi and a full hitch ~2pi.
    """
    d = np.linalg.norm(points[:, :2] - post_xy, axis=1)
    near = np.where(d < radius * 3.0)[0]
    if len(near) < 3:
        return 0.0
    seg = points[near[0] : near[-1] + 1, :2] - post_xy
    ang = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
    return float(abs(ang[-1] - ang[0]))


# --------------------------------------------------------------------------
# Adversarial check
# --------------------------------------------------------------------------


@dataclass
class CapstanResult:
    held: bool
    slip: float
    load: float
    hold: float
    ratio: float


def capstan_test(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RopeSpec,
    load: float = 8.0,
    hold: float = 0.8,
    seconds: float = 2.0,
    slip_limit: float = 0.03,
) -> CapstanResult:
    """Load one end hard, restrain the other barely, and see if the wrap holds.

    This is the physically meaningful test for a wrap around a post, and it is
    not the same as hauling on both ends. Pulling both ends apart unwinds any
    wrap that has no tuck in it — the first version of this check did exactly
    that and reported failure on wraps that were perfectly good, because a wrap
    is not a knot and was never supposed to survive that.

    What a wrap is *for* is friction multiplication. The capstan relation says
    the holdable load grows as exp(mu * theta) in the wrapped angle, so a couple
    of turns lets a light restraining force anchor a much heavier pull. Loading
    one end with `load` while restraining the other with `hold` measures that
    directly: if the wrap is real, the rope does not run.

    Mutates the simulation — take any undisturbed measurements first.
    """
    first = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rope_body(spec, 0))
    last_i = rope_segments(spec) - 1
    last = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rope_body(spec, last_i))

    before = rope_points(model, data, spec)
    free_end0 = before[-1].copy()

    # Load pulls the standing end away from the wrap; the free end is restrained
    # along the opposite direction with a much smaller force.
    axis = before[0] - before[-1]
    axis /= np.linalg.norm(axis) + 1e-12

    for _ in range(int(seconds / model.opt.timestep)):
        data.xfrc_applied[first, :3] = axis * load
        data.xfrc_applied[last, :3] = -axis * hold
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            break
    data.xfrc_applied[first, :3] = 0.0
    data.xfrc_applied[last, :3] = 0.0

    after = rope_points(model, data, spec)
    slip = float(np.linalg.norm(after[-1] - free_end0))
    return CapstanResult(
        held=bool(slip < slip_limit),
        slip=slip,
        load=load,
        hold=hold,
        ratio=load / hold,
    )
