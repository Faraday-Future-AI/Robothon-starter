"""One episode: fill the fixture, and score what happened.

The job is done when all three parts stand seated in the three bores. Scoring
lives here and nowhere else, so blind and guarded runs are judged identically.

`Episode.step()` is the single place physics advances. The fault injector and
the monitor both hang off it, which is what keeps them at arm's length from the
skills: neither can influence a motion except through the world.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from .cell import DAMAGE_FORCE, N_PARTS, SLOTS, Cell
from .control import ArmController, Gains
from .kinematics import ArmIK

HOME_Q = np.array([0.0, -0.35, 0.85, 0.0, 0.95, 0.0])


@dataclass
class Metrics:
    seed: int = 0
    mode: str = ""
    fault: str = "none"
    fault_phase: str = ""
    seated: int = 0
    complete: bool = False
    damage_events: int = 0
    peak_contact: float = 0.0
    duration: float = 0.0
    timed_out: bool = False
    #: Monitor bookkeeping. `false_alarms` is the honesty anchor: a detector that
    #: fires constantly would score a perfect detection rate.
    detected: bool = False
    detect_latency: float = float("nan")
    false_alarms: int = 0
    recoveries: int = 0
    #: The monitor diagnosed something it cannot work around and stopped the
    #: mission on purpose, rather than thrashing at it.
    safe_stop: bool = False
    alarms: str = ""

    def row(self) -> dict:
        return asdict(self)


@dataclass
class EpisodeConfig:
    seed: int = 0
    #: 'none' | 'slip' | 'jam' | 'fade'
    fault: str = "none"
    #: Which part index the fault attaches to, and for 'fade' which joint.
    fault_part: int = 0
    fault_joint: int = 1
    #: 0..1, how hard the fault bites.
    severity: float = 1.0
    time_limit: float = 150.0

    @staticmethod
    def sample(seed: int) -> "EpisodeConfig":
        rng = np.random.default_rng(seed)
        # A third of episodes are fault-free, which is what makes a false-alarm
        # rate measurable at all.
        fault = str(rng.choice(["none", "slip", "jam", "fade"], p=[0.25, 0.25, 0.25, 0.25]))
        return EpisodeConfig(
            seed=seed,
            fault=fault,
            fault_part=int(rng.integers(0, N_PARTS)),
            fault_joint=int(rng.choice([1, 2, 4])),
            severity=float(rng.uniform(0.6, 1.0)),
        )


class Episode:
    def __init__(self, cell: Cell | None = None, config: EpisodeConfig | None = None):
        self.cell = cell or Cell()
        self.config = config or EpisodeConfig()
        self.arm = ArmController(self.cell, Gains())
        self.ik = ArmIK(self.cell)
        self.metrics = Metrics()
        self.phase = "idle"
        self.observer = None
        self.injector = None
        self.monitor = None
        self._damage_latched = False

    # --------------------------------------------------------------- lifecycle

    def reset(self, config: EpisodeConfig | None = None) -> None:
        if config is not None:
            self.config = config
        c = self.cell
        m, d = c.model, c.data
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[c.arm_qadr] = HOME_Q
        # Undo anything a previous episode's faults left on the model.
        for g in c.part_geom:
            m.geom_friction[g] = c.default_friction
        m.actuator_ctrlrange[c.arm_act] = c.default_ctrlrange
        mujoco.mj_forward(m, d)

        self.arm.reset()
        self.arm.tare()
        self.metrics = Metrics(seed=self.config.seed, fault=self.config.fault)
        self.phase = "idle"
        self._damage_latched = False

    def believe(self, carrying: bool | None = None, descending: bool | None = None,
                target_z: float | None = None) -> None:
        """The plan tells the monitor what it thinks it is doing.

        A supervisor detects a fault as a violated EXPECTATION, so the expectation
        has to be maintained by whoever is acting. Without this the pads unloading
        during a deliberate release looks exactly like a part being dropped, and
        every successful placement raises a lost-payload alarm.
        """
        if self.monitor is None:
            return
        if carrying is not None:
            self.monitor.expect_carrying = carrying
            if not carrying:
                self.monitor._empty_since = None
        if descending is not None:
            self.monitor.expect_descending = descending
            if not descending:
                self.monitor._jam_since = None
        if target_z is not None:
            self.monitor.expect_target_z = target_z

    @property
    def aborted(self) -> bool:
        mt = self.metrics
        return bool(mt.damage_events or mt.timed_out)

    def step(self) -> None:
        if self.injector is not None:
            self.injector.step(self.phase)
        mujoco.mj_step(self.cell.model, self.cell.data)
        self._observe()
        if self.monitor is not None:
            self.monitor.update(self.phase)
        if self.observer is not None:
            self.observer()

    def _observe(self) -> None:
        c, mt = self.cell, self.metrics
        force = c.peak_hardware_contact()
        mt.peak_contact = max(mt.peak_contact, force)
        if force > DAMAGE_FORCE:
            if not self._damage_latched:
                mt.damage_events += 1
                self._damage_latched = True
        elif force < 0.7 * DAMAGE_FORCE:
            self._damage_latched = False

        mt.seated = self.seated_count()
        mt.complete = mt.seated >= N_PARTS
        mt.duration = float(c.data.time)
        if mt.duration > self.config.time_limit:
            mt.timed_out = True

    # ----------------------------------------------------------------- scoring

    def seated_count(self) -> int:
        used: set[str] = set()
        n = 0
        for i in range(N_PARTS):
            s = self.cell.which_slot(i)
            if s is not None and s not in used:
                used.add(s)
                n += 1
        return n

    def free_slots(self) -> list[str]:
        taken = {self.cell.which_slot(i) for i in range(N_PARTS)}
        return [s for s in SLOTS if s not in taken]
