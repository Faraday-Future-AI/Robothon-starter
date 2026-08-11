"""The work cell: one object that owns the model, the arms, and the motions.

Tasks are written against this, so a task script reads like a description of
what the robot does rather than like a loop over `mj_step`.

Motion is planned as a short Cartesian path, solved to joint waypoints, and
interpolated in joint space between them. Pure joint-space motion is cheap but
bows outward and drags the jaw through the sheet on a descent; pure per-step
Cartesian IK ties the arm's speed to the servo gains. Sampling the Cartesian
path at a handful of waypoints keeps the path honest where it matters (the
approach and the lift) at one IK solve per waypoint.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .mjcf import Scene
from .robot import (
    HOME_Q,
    JAW_CLOSED,
    JAW_OPEN,
    ArmHandle,
    GraspManager,
    command_arm,
    command_jaw,
    ik_solve,
    make_handle,
)


def _smoothstep(t: np.ndarray | float) -> np.ndarray | float:
    """C1 ease in/out. A linear ramp starts and stops with a velocity step,
    which the position servos answer with a torque spike — visible as the cloth
    kicking at the start of every motion."""
    return t * t * (3.0 - 2.0 * t)


@dataclass
class Cell:
    scene: Scene
    model: mujoco.MjModel
    data: mujoco.MjData
    arms: dict[str, ArmHandle]
    grasp: GraspManager
    scratch: mujoco.MjData
    on_step: list[Callable[["Cell"], None]] = field(default_factory=list)
    _q_cmd: dict[str, np.ndarray] = field(default_factory=dict)
    _jaw_cmd: dict[str, float] = field(default_factory=dict)

    # -- construction ----------------------------------------------------

    @classmethod
    def from_scene(cls, scene: Scene) -> "Cell":
        model = mujoco.MjModel.from_xml_string(scene.xml)
        data = mujoco.MjData(model)
        arms = {a.name: make_handle(model, a.name) for a in scene.arms}
        cell = cls(
            scene=scene,
            model=model,
            data=data,
            arms=arms,
            grasp=GraspManager(model, list(arms.values()), scene.grasp_targets),
            scratch=mujoco.MjData(model),
        )
        cell.reset()
        return cell

    def reset(self, settle: float = 0.8) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.grasp.release_all(self.data)
        for name, arm in self.arms.items():
            self.data.qpos[arm.qpos_ids] = HOME_Q
            self._q_cmd[name] = HOME_Q.copy()
            self._jaw_cmd[name] = JAW_OPEN
        mujoco.mj_forward(self.model, self.data)
        self._write_ctrl()
        self.step_for(settle)

    # -- low level -------------------------------------------------------

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    def _write_ctrl(self) -> None:
        for name, arm in self.arms.items():
            command_arm(self.data, arm, self._q_cmd[name])
            command_jaw(self.data, arm, self._jaw_cmd[name])

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self._write_ctrl()
            mujoco.mj_step(self.model, self.data)
            for hook in self.on_step:
                hook(self)
            if not np.isfinite(self.data.qpos).all():
                raise FloatingPointError(
                    f"simulation diverged at t={self.data.time:.3f}s"
                )

    def step_for(self, seconds: float) -> None:
        self.step(max(1, int(round(seconds / self.dt))))

    def pinch(self, arm: str) -> np.ndarray:
        return self.data.site_xpos[self.arms[arm].site_id].copy()

    # -- motion primitives ----------------------------------------------

    def plan(
        self,
        arm: str,
        path: list[np.ndarray],
        rot: np.ndarray | None,
        waypoints: int = 8,
    ) -> list[np.ndarray]:
        """Solve a Cartesian polyline to joint waypoints, each seeded from the
        previous solution so the arm keeps one IK branch instead of flipping
        elbow-up/elbow-down mid-motion."""
        handle = self.arms[arm]
        pts = _resample(path, waypoints)
        q = self._q_cmd[arm].copy()
        out = []
        for p in pts:
            q, err = ik_solve(
                self.model, handle, p, rot, q_init=q, scratch=self.scratch, restarts=10
            )
            if err > 0.02:
                raise ValueError(
                    f"{arm}: no IK solution within 20mm for {np.round(p, 3)} "
                    f"(best {err * 1000:.0f}mm) — target outside the workspace"
                )
            out.append(q.copy())
        return out

    def follow(self, arm: str, qs: list[np.ndarray], duration: float) -> None:
        """Interpolate through joint waypoints over `duration` seconds."""
        self.follow_many({arm: qs}, duration)

    def follow_many(self, plans: dict[str, list[np.ndarray]], duration: float) -> None:
        """Run several arms through their waypoint lists on a shared clock."""
        n = max(1, int(round(duration / self.dt)))
        starts = {a: self._q_cmd[a].copy() for a in plans}
        for i in range(n):
            s = _smoothstep((i + 1) / n)
            for a, qs in plans.items():
                self._q_cmd[a] = _interp(starts[a], qs, s)
            self.step(1)

    def move_to(
        self,
        arm: str,
        target: np.ndarray,
        rot: np.ndarray | None = None,
        duration: float = 1.2,
        via: list[np.ndarray] | None = None,
        waypoints: int = 8,
    ) -> None:
        path = [self.pinch(arm)] + (via or []) + [np.asarray(target, float)]
        self.follow(arm, self.plan(arm, path, rot, waypoints), duration)

    def move_both(
        self,
        targets: dict[str, np.ndarray],
        rot: np.ndarray | None = None,
        duration: float = 1.2,
        via: dict[str, list[np.ndarray]] | None = None,
        waypoints: int = 8,
    ) -> None:
        """`waypoints=1` solves IK for the goal only and interpolates in joint
        space — the right choice for gross repositioning, where insisting on a
        straight Cartesian line drags the path through the arm's own base and
        fails IK on a midpoint nobody cared about. Keep the Cartesian sampling
        for approaches and lifts, where the shape of the path is the point."""
        plans = {}
        for a, t in targets.items():
            path = [self.pinch(a)] + ((via or {}).get(a) or []) + [np.asarray(t, float)]
            plans[a] = self.plan(a, path, rot, waypoints)
        self.follow_many(plans, duration)

    # -- gripper ---------------------------------------------------------

    def set_jaw(self, arm: str, opening: float, settle: float = 0.25) -> None:
        self._jaw_cmd[arm] = opening
        self.step_for(settle)

    def close_and_hold(self, arm: str, exclude: set[str] | None = None,
                       max_dist: float = 0.05) -> str:
        """Close the jaw and weld whatever graspable body is under it.

        Returns the body that was grabbed. Raises when nothing is close enough,
        rather than welding to something across the table — a silent long-range
        grab is indistinguishable from success in a video and completely
        invalidates the metrics.
        """
        handle = self.arms[arm]
        self.set_jaw(arm, JAW_CLOSED, settle=0.3)
        target, dist = self.grasp.nearest(self.data, self.pinch(arm), exclude=exclude)
        if dist > max_dist:
            raise ValueError(
                f"{arm}: nothing graspable within {max_dist * 1000:.0f}mm "
                f"(nearest {target} at {dist * 1000:.0f}mm)"
            )
        self.grasp.grasp(self.data, handle, target)
        return target

    def open_and_release(self, arm: str, settle: float = 0.35) -> None:
        self.grasp.release(self.data, self.arms[arm])
        self.set_jaw(arm, JAW_OPEN, settle=settle)

    def go_home(self, duration: float = 1.2) -> None:
        plans = {a: [HOME_Q.copy()] for a in self.arms}
        self.follow_many(plans, duration)


# --------------------------------------------------------------------------


def _resample(path: list[np.ndarray], n: int) -> list[np.ndarray]:
    """Even arc-length resampling of a polyline into `n` points."""
    pts = np.array([np.asarray(p, float) for p in path])
    if n <= 1 or len(pts) == 1:
        # A single sample means "just go to the goal" — np.linspace(0, L, 1)
        # returns [0.0], which would resample to the *start* of the path and
        # silently plan a move to where the arm already is.
        return [pts[-1]]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] < 1e-9:
        return [pts[-1]] * n
    want = np.linspace(0.0, cum[-1], n)
    return [
        np.array([np.interp(w, cum, pts[:, k]) for k in range(3)]) for w in want
    ]


def _interp(start: np.ndarray, qs: list[np.ndarray], s: float) -> np.ndarray:
    """Piecewise-linear walk from `start` through waypoints `qs` at fraction s."""
    knots = [start] + list(qs)
    if s <= 0:
        return knots[0].copy()
    if s >= 1:
        return knots[-1].copy()
    span = 1.0 / (len(knots) - 1)
    i = min(int(s / span), len(knots) - 2)
    local = (s - i * span) / span
    return knots[i] * (1 - local) + knots[i + 1] * local


def frames_of(cell: Cell, fps: int) -> Iterator[int]:
    """Step indices at which to capture a frame for `fps` output."""
    every = max(1, int(round(1.0 / (fps * cell.dt))))
    i = 0
    while True:
        yield i
        i += every
