"""Pick / weigh / classify / place state machine.

The parcels in the scene are visually identical, so the sorting decision cannot be
taken from an image.  The robot therefore has to *interact* with each parcel:

    1. approach and descend onto the parcel (jaws aligned across the row)
    2. close the compliant jaws until both tactile pads report contact
    3. lift and travel to a single fixed "weighing" pose
    4. average the wrist force/torque sensor there and subtract the tare that was
       recorded with an empty gripper at exactly the same pose
    5. mass = (loaded - tare) / g  ->  LIGHT or HEAVY
    6. drop the parcel into the matching bin and flash that bin's lamp

Because the tare is taken at the identical pose, the arm's own weight, the
gripper mass and the sensor sign convention all cancel out; what is left is the
payload weight.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import List, Sequence

import numpy as np

from .cell import SortSenseCell


@dataclass
class TaskConfig:
    """Everything a reviewer might want to tweak, in one place."""

    mass_threshold: float = 0.20     # kg, LIGHT below / HEAVY above
    tare_settle: float = 0.40        # s, wait before averaging the force sensor
    tare_window: float = 0.50        # s, averaging window
    approach_height: float = 0.53    # m, TCP height above the pick row
    lift_height: float = 0.56
    drop_height: float = 0.55
    move_time: float = 1.30          # s per long Cartesian move
    descend_time: float = 0.90
    verbose: bool = True


@dataclass
class ParcelOutcome:
    parcel: str
    true_mass: float
    estimated_mass: float
    predicted_class: str
    true_class: str
    grasp_ok: bool
    placed_ok: bool
    tare_force: float
    loaded_force: float
    touch_left: float
    touch_right: float

    @property
    def classified_ok(self) -> bool:
        return self.predicted_class == self.true_class

    @property
    def mass_error(self) -> float:
        return abs(self.estimated_mass - self.true_mass)


@dataclass
class TaskResult:
    outcomes: List[ParcelOutcome] = field(default_factory=list)
    tare_force: float = 0.0
    wall_time: float = 0.0
    sim_time: float = 0.0

    @property
    def classification_accuracy(self) -> float:
        if not self.outcomes:
            return 0.0
        return sum(o.classified_ok for o in self.outcomes) / len(self.outcomes)

    @property
    def placement_rate(self) -> float:
        if not self.outcomes:
            return 0.0
        return sum(o.placed_ok for o in self.outcomes) / len(self.outcomes)

    @property
    def mean_mass_error(self) -> float:
        if not self.outcomes:
            return 0.0
        return float(np.mean([o.mass_error for o in self.outcomes]))

    def to_dict(self) -> dict:
        return {
            "tare_force_n": round(self.tare_force, 4),
            "wall_time_s": round(self.wall_time, 2),
            "sim_time_s": round(self.sim_time, 2),
            "classification_accuracy": round(self.classification_accuracy, 4),
            "placement_rate": round(self.placement_rate, 4),
            "mean_mass_error_kg": round(self.mean_mass_error, 4),
            "parcels": [asdict(o) for o in self.outcomes],
        }

    def report(self) -> str:
        header = (f"{'parcel':<10}{'true kg':>9}{'est kg':>9}{'err g':>8}"
                  f"{'true':>7}{'pred':>7}{'grasp':>7}{'placed':>8}")
        lines = [header, "-" * len(header)]
        for o in self.outcomes:
            lines.append(
                f"{o.parcel:<10}{o.true_mass:>9.3f}{o.estimated_mass:>9.3f}"
                f"{o.mass_error * 1000:>8.1f}{o.true_class:>7}{o.predicted_class:>7}"
                f"{str(o.grasp_ok):>7}{str(o.placed_ok):>8}")
        lines.append("-" * len(header))
        lines.append(f"classification accuracy : {self.classification_accuracy * 100:.1f} %")
        lines.append(f"placement success       : {self.placement_rate * 100:.1f} %")
        lines.append(f"mean |mass error|       : {self.mean_mass_error * 1000:.1f} g")
        lines.append(f"simulated / wall time   : {self.sim_time:.1f} s / {self.wall_time:.1f} s")
        return "\n".join(lines)


class SortingTask:
    """Runs the full sorting sequence on a :class:`SortSenseCell`."""

    def __init__(self, cell: SortSenseCell, config: TaskConfig | None = None) -> None:
        self.cell = cell
        self.cfg = config or TaskConfig()
        self.tare_force = 0.0
        self.phase = "idle"
        self.active_parcel: str | None = None
        self.last_estimate: float | None = None

    # ------------------------------------------------------------------ logging
    def _log(self, message: str) -> None:
        if self.cfg.verbose:
            print(message, flush=True)

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        self._log(f"  [{self.cell.data.time:6.2f}s] {phase}")

    # -------------------------------------------------------------- calibration
    def calibrate(self) -> float:
        """Record the empty-gripper wrist load at the weighing pose."""
        cell, cfg = self.cell, self.cfg
        self._set_phase("calibrate/tare")
        cell.close_gripper()
        cell.move_to(cell.WEIGH_POSE, duration=1.5, label="weigh pose")
        mean, std = cell.measure_wrist_load(cfg.tare_settle, cfg.tare_window)
        self.tare_force = mean
        self._log(f"    tare = {mean:.4f} N (sigma {std:.4f} N)")
        cell.open_gripper()
        return mean

    # ---------------------------------------------------------- single parcel
    def handle_parcel(self, parcel: str) -> ParcelOutcome:
        cell, cfg = self.cell, self.cfg
        self.active_parcel = parcel
        pose = cell.body_pos(parcel)

        self._set_phase(f"approach {parcel}")
        cell.open_gripper()
        cell.move_to([pose[0], pose[1], cfg.approach_height],
                     duration=cfg.move_time, label=f"above {parcel}")

        self._set_phase(f"descend {parcel}")
        pose = cell.body_pos(parcel)
        cell.move_to([pose[0], pose[1], float(pose[2])],
                     duration=cfg.descend_time, settle=0.15, label=f"grasp {parcel}")

        self._set_phase(f"close jaws on {parcel}")
        cell.close_gripper()
        cell.hold(0.30)
        touch_left, touch_right = cell.touch
        grasp_ok = cell.is_grasping()

        self._set_phase(f"lift {parcel}")
        cell.move_to([pose[0], pose[1], cfg.lift_height], duration=0.95)

        self._set_phase(f"weigh {parcel}")
        cell.move_to(cell.WEIGH_POSE, duration=cfg.move_time)
        loaded, noise = cell.measure_wrist_load(cfg.tare_settle, cfg.tare_window)
        estimate = max(0.0, (loaded - self.tare_force) / cell.gravity)
        self.last_estimate = estimate
        predicted = "heavy" if estimate >= cfg.mass_threshold else "light"
        self._log(f"    load = {loaded:.4f} N (sigma {noise:.4f}) "
                  f"-> {estimate * 1000:.0f} g -> {predicted.upper()}")

        cell.set_lamp(predicted, predicted)
        bin_name = "bin_heavy" if predicted == "heavy" else "bin_light"
        bin_pos = cell.body_pos(bin_name)

        self._set_phase(f"transfer {parcel} -> {bin_name}")
        cell.move_to([bin_pos[0], bin_pos[1], cfg.drop_height],
                     duration=cfg.move_time + 0.2, label=bin_name)

        self._set_phase(f"release {parcel}")
        cell.open_gripper()
        cell.hold(0.55)
        placed_ok = cell.parcel_in_bin(parcel, bin_name)
        cell.move_to([bin_pos[0], bin_pos[1], cfg.drop_height + 0.05],
                     duration=0.6, settle=0.1)
        cell.set_lamp(predicted, "idle")

        true_mass = float(cell.true_masses[parcel])
        true_class = "heavy" if true_mass >= cfg.mass_threshold else "light"
        self.active_parcel = None
        return ParcelOutcome(
            parcel=parcel,
            true_mass=round(true_mass, 4),
            estimated_mass=round(float(estimate), 4),
            predicted_class=predicted,
            true_class=true_class,
            grasp_ok=bool(grasp_ok),
            placed_ok=bool(placed_ok),
            tare_force=round(float(self.tare_force), 4),
            loaded_force=round(float(loaded), 4),
            touch_left=round(float(touch_left), 4),
            touch_right=round(float(touch_right), 4),
        )

    # ------------------------------------------------------------------ episode
    def run(self, order: Sequence[str] | None = None) -> TaskResult:
        cell = self.cell
        wall_start = time.perf_counter()
        sim_start = float(cell.data.time)

        self._log("SortSense sorting episode")
        self._log(f"  hidden masses (g): "
                  f"{ {k: round(v * 1000) for k, v in cell.true_masses.items()} }")
        self.calibrate()

        outcomes = []
        for parcel in (order if order is not None else cell.PARCELS):
            self._log(f"-- {parcel}")
            outcomes.append(self.handle_parcel(parcel))

        self._set_phase("return home")
        cell.go_home()
        cell.hold(0.6)
        self.phase = "done"

        return TaskResult(
            outcomes=outcomes,
            tare_force=float(self.tare_force),
            wall_time=time.perf_counter() - wall_start,
            sim_time=float(cell.data.time) - sim_start,
        )
