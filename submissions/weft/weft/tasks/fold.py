"""Bimanual half-fold: bring the near edge of the sheet onto the far edge.

The interesting part is not the trajectory, it is what the sheet does between
the waypoints. The two grasped corners follow a symmetric arc, and everything
in the middle of the sheet — the crease, the hanging belly, the moment the far
half is pushed flat — is emergent. Nothing scripts the crease into place.

Why an arc rather than a straight lift-and-place: dragging the near edge across
the table piles the fabric into a ridge and, when the jaws let go, it springs
back. Lifting through an apex above the fold line lets gravity lay the free half
down, which is also how a person does it.
"""

from __future__ import annotations

import numpy as np

from ..cell import Cell
from ..metrics import cloth_grid, flatness, fold_error, max_edge_strain
from ..mjcf import (
    TABLE_TOP,
    ClothSpec,
    Scene,
    build_scene,
    cloth_boundary_targets,
    cloth_vertex_body,
    default_arms,
)
from ..robot import approach_frame
from .base import Result

# Thresholds are stated here, before any run, and are not tuned per-episode.
FOLD_ERROR_MAX = 0.045  # m, mean vertex-to-partner distance
FLATNESS_MAX = 0.060  # m, vertical spread of a two-layer sheet
STRAIN_MAX = 0.12  # 12% — beyond this the "cloth" is behaving like rubber


class FoldTask:
    name = "fold"
    description = "Fold a 26 cm square sheet in half, near edge onto far edge."
    criteria = {
        "fold_error": f"< {FOLD_ERROR_MAX} m (mean distance to mirror vertex)",
        "flatness": f"< {FLATNESS_MAX} m (sheet is layered, not heaped)",
        "max_edge_strain": f"< {STRAIN_MAX} (sheet was folded, not stretched)",
    }

    def __init__(self, cloth: ClothSpec | None = None) -> None:
        self.cloth = cloth or ClothSpec()

    def build(self, seed: int = 0) -> Scene:
        cloth = self.cloth
        if seed:
            # Episode variation: nudge the sheet's resting place and stiffness
            # so a policy cannot memorise one exact set of coordinates.
            rng = np.random.default_rng(seed)
            x, y, z = cloth.pos
            cloth = ClothSpec(
                **{
                    **cloth.__dict__,
                    "pos": (
                        x + float(rng.uniform(-0.015, 0.015)),
                        y + float(rng.uniform(-0.015, 0.015)),
                        z,
                    ),
                    "young": cloth.young * float(rng.uniform(0.8, 1.25)),
                }
            )
        self.cloth = cloth
        return build_scene(
            default_arms(),
            cloth=cloth,
            grasp_targets=cloth_boundary_targets(cloth),
        )

    # -- geometry helpers ------------------------------------------------

    def _corner_xy(self, ix: int, iy: int) -> np.ndarray:
        nx, ny = self.cloth.count
        s = self.cloth.spacing
        cx, cy, _ = self.cloth.pos
        return np.array([cx + (ix - (nx - 1) / 2) * s, cy + (iy - (ny - 1) / 2) * s])

    def run(self, cell: Cell) -> Result:
        nx, ny = self.cloth.count
        notes: list[str] = []
        t_start = cell.data.time
        down = approach_frame([0, 0, -1], roll_hint=[0, 1, 0])

        # The two near corners, one per arm.
        near = {
            "left": self._corner_xy(0, 0),
            "right": self._corner_xy(nx - 1, 0),
        }
        far = {
            "left": self._corner_xy(0, ny - 1),
            "right": self._corner_xy(nx - 1, ny - 1),
        }

        # 1. hover above the near corners
        hover = {
            a: np.array([*near[a], TABLE_TOP + 0.10]) for a in ("left", "right")
        }
        cell.move_both(hover, down, duration=1.6, waypoints=1)

        # 2. descend onto the sheet. The pinch site must end just above the
        #    table: the jaws straddle the fabric rather than pressing into it.
        touch = {a: np.array([*near[a], TABLE_TOP + 0.013]) for a in ("left", "right")}
        cell.move_both(touch, down, duration=1.0)

        # 3. pinch, and check we actually caught the corners we aimed at
        held = {}
        for a in ("left", "right"):
            held[a] = cell.close_and_hold(a, max_dist=0.045)
        want = {
            "left": cloth_vertex_body(self.cloth, 0, 0),
            "right": cloth_vertex_body(self.cloth, nx - 1, 0),
        }
        for a in ("left", "right"):
            if held[a] != want[a]:
                notes.append(f"{a} caught {held[a]} instead of {want[a]}")

        # 4. Sweep each corner along a circular arc about the fold line.
        #
        #    This has to be an arc of radius = half the sheet, not a lift-and-
        #    place. Only half the sheet's width of fabric connects the grasped
        #    corner to the fold line, so carrying that corner to an apex higher
        #    than the half-width demands material that does not exist and the
        #    sheet is hauled taut instead of folded: an apex 0.20 m above a
        #    0.13 m half-width measured 80% peak stretch. Along the arc the
        #    required distance never exceeds the fabric available, and peak
        #    stretch stays in the single digits.
        #    The sweep is an *ellipse*, not a circle: full reach in y so the edge
        #    actually lands on the far edge, and a flattened 0.75 semi-axis in z.
        #    Every point of that ellipse is within r of the fold line, so the
        #    fabric is never asked to stretch, whereas simply shrinking the
        #    circle to stay slack lands the edge short by the same fraction and
        #    shows up directly as fold error.
        #
        #    Both radii are measured from the live sheet rather than taken from
        #    the spec, so a randomised episode start folds about where the cloth
        #    actually is.
        grid = cloth_grid(cell.data, self.cloth)
        near_y = float(grid[:, 0, 1].mean())
        far_y = float(grid[:, ny - 1, 1].mean())
        fold_y = (near_y + far_y) / 2.0
        r = abs(far_y - near_y) / 2.0

        def arc_point(arm: str, theta: float) -> np.ndarray:
            return np.array([
                near[arm][0],
                fold_y - r * np.cos(theta),
                TABLE_TOP + 0.012 + 0.75 * r * np.sin(theta),
            ])

        thetas = np.linspace(0.0, np.pi, 7)[1:]
        cell.follow_many(
            {
                a: cell.plan(a, [cell.pinch(a)] + [arc_point(a, th) for th in thetas],
                             down, waypoints=len(thetas))
                for a in ("left", "right")
            },
            duration=3.0,
        )

        # 4b. Close the loop on where the edge actually landed.
        #
        #     Open-loop, the carried edge lands short: the far half is dragged a
        #     few millimetres by the sweep, and the welded vertex sits at
        #     whatever offset from the pinch site it happened to be grabbed at.
        #     Neither is predictable enough to compensate with a constant, so we
        #     measure the residual and take it out. Two passes is enough; a third
        #     only fights the sheet's own relaxation.
        for _ in range(2):
            grid = cloth_grid(cell.data, self.cloth)
            carried_y = float(grid[:, 0, 1].mean())
            goal_y = float(grid[:, ny - 1, 1].mean())
            residual = goal_y - carried_y
            if abs(residual) < 0.004:
                break
            notes.append(f"edge correction {residual * 1000:+.1f}mm")
            cell.move_both(
                {
                    a: np.array([
                        near[a][0],
                        cell.pinch(a)[1] + residual,
                        TABLE_TOP + 0.012,
                    ])
                    for a in ("left", "right")
                },
                down,
                duration=0.9,
            )
            cell.step_for(0.4)

        # 5. let go and back off without dragging the sheet
        for a in ("left", "right"):
            cell.open_and_release(a, settle=0.2)
        retreat = {
            a: np.array([*far[a], TABLE_TOP + 0.18]) for a in ("left", "right")
        }
        cell.move_both(retreat, down, duration=1.0)
        cell.go_home(duration=1.4)
        cell.step_for(1.2)  # let the cloth settle before measuring

        m = {
            "fold_error": fold_error(cell.data, self.cloth, axis="y"),
            "flatness": flatness(cell.data, self.cloth),
            "max_edge_strain": max_edge_strain(cell.model, cell.data),
        }
        ok = (
            m["fold_error"] < FOLD_ERROR_MAX
            and m["flatness"] < FLATNESS_MAX
            and m["max_edge_strain"] < STRAIN_MAX
        )
        return Result(
            task=self.name,
            success=ok,
            metrics=m,
            notes=notes,
            sim_seconds=float(cell.data.time - t_start),
        )
