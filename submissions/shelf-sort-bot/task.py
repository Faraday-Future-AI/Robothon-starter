"""Long-horizon colour-sorting task for the Shelf Sort Bot workcell.

The task is a classic warehouse tidy-up: three loose cubes lie on a bench and
each one has to end up in the bin that matches its colour. It is deliberately
long-horizon - every cube needs an approach, a descent, a force-closed grasp,
a lift, a transfer and a release, and a failure in any of those sub-steps is
visible in the final score.

The controller is a waypoint state machine on top of the differential IK
solver in controller.py. Waypoints are generated from live sensor readings
(framepos sensors on the cubes and the bin sites), not from hard-coded
constants, so the plan adapts when the scene is randomised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import mujoco
import numpy as np

from controller import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    HOME_QPOS,
    ArmKinematics,
    sensor,
)

COLOURS = ("red", "green", "blue")

APPROACH_HEIGHT = 0.11
GRASP_OFFSET = 0.002
LIFT_HEIGHT = 0.17
DROP_HEIGHT = 0.13

MAX_JOINT_SPEED = 1.4          # rad/s slew limit applied to the set-points
LOG_PERIOD = 0.02              # seconds between trajectory samples


@dataclass
class Waypoint:
    """A single Cartesian set-point for the end-effector."""

    label: str
    position: np.ndarray
    yaw: float = 0.0
    gripper: float = GRIPPER_OPEN
    hold: float = 0.30
    timeout: float = 6.0
    tolerance: float = 0.012


@dataclass
class TrajectorySample:
    """One row of the recorded demonstration data set."""

    time: float
    label: str
    arm_qpos: List[float]
    ee_position: List[float]
    gripper_command: float
    touch: List[float]


@dataclass
class TaskReport:
    """Machine-readable summary produced at the end of a run."""

    placed: Dict[str, bool] = field(default_factory=dict)
    success_count: int = 0
    sim_time: float = 0.0
    events: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "placed": self.placed,
            "success_count": self.success_count,
            "sim_time": round(self.sim_time, 3),
            "events": self.events,
        }


class SortingTask:
    """Waypoint state machine that sorts every cube into its matching bin."""

    def __init__(self, model, data, verbose: bool = True) -> None:
        self.model = model
        self.data = data
        self.arm = ArmKinematics(model, data)
        self.verbose = verbose

        self.trajectory: List[TrajectorySample] = []
        self.events: List[str] = []

        self._waypoints: List[Waypoint] = []
        self._index = 0
        self._active = -1
        self._phase_start = 0.0
        self._hold_start: Optional[float] = None
        self._seed = HOME_QPOS.copy()
        self._target_qpos = HOME_QPOS.copy()
        self._command = HOME_QPOS.copy()

    # ------------------------------------------------------------ perception
    def cube_position(self, colour: str) -> np.ndarray:
        """Cube centre read from the framepos sensor attached to the body."""
        return sensor(self.model, self.data, "cube_%s_pos" % colour)

    def bin_position(self, colour: str) -> np.ndarray:
        """Centre of the bin floor, read from the corresponding site."""
        site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "bin_%s_site" % colour
        )
        return np.array(self.data.site_xpos[site_id], dtype=float)

    def touch_forces(self) -> np.ndarray:
        left = sensor(self.model, self.data, "touch_left")
        right = sensor(self.model, self.data, "touch_right")
        return np.concatenate((left, right))

    # -------------------------------------------------------------- planning
    def build_plan(self) -> List[Waypoint]:
        """Turn the current scene into an ordered list of Cartesian waypoints."""
        plan: List[Waypoint] = []
        up = np.array([0.0, 0.0, 1.0])

        for colour in COLOURS:
            cube = self.cube_position(colour)
            bin_centre = self.bin_position(colour)
            yaw = float(np.arctan2(cube[1], cube[0]))

            grasp = cube + up * GRASP_OFFSET
            approach = cube + up * APPROACH_HEIGHT
            lift = cube + up * LIFT_HEIGHT
            over_bin = bin_centre + up * (DROP_HEIGHT + 0.06)
            drop = bin_centre + up * DROP_HEIGHT

            plan.append(Waypoint("approach_" + colour, approach, yaw, GRIPPER_OPEN, hold=0.15))
            plan.append(Waypoint("descend_" + colour, grasp, yaw, GRIPPER_OPEN, hold=0.20, tolerance=0.008))
            plan.append(Waypoint("grasp_" + colour, grasp, yaw, GRIPPER_CLOSED, hold=0.45, tolerance=0.010))
            plan.append(Waypoint("lift_" + colour, lift, yaw, GRIPPER_CLOSED, hold=0.20))
            plan.append(Waypoint("transfer_" + colour, over_bin, yaw, GRIPPER_CLOSED, hold=0.25, timeout=8.0))
            plan.append(Waypoint("align_" + colour, drop, yaw, GRIPPER_CLOSED, hold=0.20))
            plan.append(Waypoint("release_" + colour, drop, yaw, GRIPPER_OPEN, hold=0.40))
            plan.append(Waypoint("retreat_" + colour, over_bin, yaw, GRIPPER_OPEN, hold=0.15))

        return plan

    # ------------------------------------------------------------- execution
    @property
    def current_label(self) -> str:
        if self._index < len(self._waypoints):
            return self._waypoints[self._index].label
        return "done"

    def _note(self, message: str) -> None:
        self.events.append(message)
        if self.verbose:
            print(message, flush=True)

    def _advance(self) -> None:
        waypoint = self._waypoints[self._index]

        if self._index != self._active:
            result = self.arm.solve(waypoint.position, waypoint.yaw, seed=self._seed)
            self._target_qpos = result.qpos
            self._seed = result.qpos
            self._active = self._index
            self._phase_start = float(self.data.time)
            self._hold_start = None
            if not result.converged:
                self._note(
                    "[warn] %s: IK residual %.1f mm"
                    % (waypoint.label, 1000.0 * result.position_error)
                )

        # Slew-limit the set-point so the arm moves smoothly instead of
        # snapping to the IK solution in a single control step.
        step = MAX_JOINT_SPEED * self.model.opt.timestep
        self._command = self._command + np.clip(
            self._target_qpos - self._command, -step, step
        )
        self.arm.command_arm(self._command)
        self.arm.command_gripper(waypoint.gripper)

        distance = float(np.linalg.norm(self.arm.ee_position - waypoint.position))
        reached = distance < waypoint.tolerance
        elapsed = float(self.data.time) - self._phase_start

        if reached and self._hold_start is None:
            self._hold_start = float(self.data.time)
        if not reached:
            self._hold_start = None

        settled = (
            self._hold_start is not None
            and float(self.data.time) - self._hold_start >= waypoint.hold
        )

        if settled:
            self._note("[ok]   %s at t=%.2f s" % (waypoint.label, self.data.time))
            self._index += 1
        elif elapsed > waypoint.timeout:
            self._note(
                "[warn] %s timed out, residual %.1f mm"
                % (waypoint.label, 1000.0 * distance)
            )
            self._index += 1

    def _log(self) -> None:
        if self.trajectory and self.data.time - self.trajectory[-1].time < LOG_PERIOD:
            return
        self.trajectory.append(
            TrajectorySample(
                time=float(self.data.time),
                label=self.current_label,
                arm_qpos=self.arm.arm_qpos.tolist(),
                ee_position=self.arm.ee_position.tolist(),
                gripper_command=self.arm.gripper_travel,
                touch=self.touch_forces().tolist(),
            )
        )

    def run(self, duration: float = 120.0, on_step: Optional[Callable] = None) -> TaskReport:
        """Run the state machine until every waypoint is consumed."""
        self.arm.set_home()
        self._command = self.arm.arm_qpos
        self._seed = self.arm.arm_qpos
        self._target_qpos = self.arm.arm_qpos
        self._waypoints = self.build_plan()
        self._index = 0
        self._active = -1

        self._note("[info] plan contains %d waypoints" % len(self._waypoints))

        while self._index < len(self._waypoints) and self.data.time < duration:
            self._advance()
            mujoco.mj_step(self.model, self.data)
            self._log()
            if on_step is not None:
                on_step(self)

        # Let the scene come to rest before scoring.
        settle_until = self.data.time + 1.0
        while self.data.time < settle_until:
            mujoco.mj_step(self.model, self.data)
            self._log()
            if on_step is not None:
                on_step(self)

        return self.report()

    # ----------------------------------------------------------------- score
    def report(self) -> TaskReport:
        """Check which cubes ended up inside their matching bin."""
        placed: Dict[str, bool] = {}
        for colour in COLOURS:
            cube = self.cube_position(colour)
            target = self.bin_position(colour)
            inside_xy = (
                abs(cube[0] - target[0]) < 0.055 and abs(cube[1] - target[1]) < 0.055
            )
            resting = cube[2] < target[2] + 0.06
            placed[colour] = bool(inside_xy and resting)

        report = TaskReport(
            placed=placed,
            success_count=int(sum(placed.values())),
            sim_time=float(self.data.time),
            events=list(self.events),
        )
        self._note(
            "[info] sorted %d/%d cubes in %.1f s of simulated time"
            % (report.success_count, len(COLOURS), report.sim_time)
        )
        return report
