"""A synthetic surface operator, so the comparison can run 100 episodes a mode.

This is a MODEL of a competent ROV pilot, and every assumption in it is listed
here rather than buried, because the credibility of the whole comparison rests on
this file being fair.

What the operator knows
  * the procedure (unlock, extract, fetch, insert) — a trained pilot does
  * WHICH connector is faulty, from the maintenance work order. This is the
    human's real advantage and it is not perceptual: the surface team has the
    service record, the vehicle has pixels. Modelling it as ground truth with a
    small misread rate is the honest version of "the human knows which one".
  * the delayed telemetry, and nothing newer

What the operator does NOT get
  * any faster than `reaction` seconds to decide
  * any view of the world newer than one one-way delay
  * a force loop. Their commands are tool POSES; the vehicle tracks them without
    the admittance layer. This is the crux of the model, so see below.

Why teleop gets no force limiting
  A pilot cannot close a force loop across a 1.2-3.0 s round trip — by the time a
  contact spike is visible on the surface, the event is over. Real deep-water
  teleoperation is exactly this: rate or position commands to joint servos, with
  the pilot reacting on the scale of seconds. The admittance loop in control.py
  is a LOCAL policy, and giving it to teleop for free would be assuming away the
  very thing shared autonomy contributes. Teleop therefore runs the same
  impedance controller with yielding disabled.

Why teleop aims slightly wrong
  The pilot judges "where the stem is" from a view that is one delay old, and
  issues the command in the VEHICLE frame — which is what a pilot looking at a
  vehicle-mounted camera actually does. By the time the command arrives the
  vehicle has moved. The resulting error is not injected noise; it is exactly the
  base motion over the round trip, so a calm episode is easy and a gusty one is
  not.

Move-and-wait
  The pilot works in discrete steps and waits to see each one land before
  committing the next, which is what human operators genuinely do under delay.
  That is why teleop is slow: every waypoint costs a round trip plus reaction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OperatorModel:
    """Parameters of the modelled pilot. All of them are documented assumptions."""

    #: Time to interpret a new frame and commit to the next command (s).
    #: Bracketing typical human choice-reaction plus deliberation for a careful
    #: task; sampled per episode inside this range.
    reaction_min: float = 0.8
    reaction_max: float = 2.0
    #: Chance of misreading the work order and naming the wrong unit. A single
    #: documented human-error constant, deliberately small: the claim being tested
    #: is not that humans are infallible, it is that they hold information the
    #: vehicle lacks.
    work_order_error: float = 0.03
    #: How far the pilot commits per move-and-wait step (m). Larger is faster and
    #: less safe; this is a careful pilot.
    step_free: float = 0.06
    step_contact: float = 0.012
    #: Attempts the pilot will make at a blind insertion before giving up.
    insertion_attempts: int = 6


class SyntheticOperator:
    """One pilot, for one episode."""

    def __init__(self, config, model: OperatorModel | None = None, rng=None):
        self.cfg = config
        self.model = model or OperatorModel()
        self.rng = rng or np.random.default_rng(config.seed)
        self.reaction = float(
            self.rng.uniform(self.model.reaction_min, self.model.reaction_max)
        )
        # Read the work order once, at the start, the way a pilot would.
        if self.rng.random() < self.model.work_order_error:
            others = [s for s in ("a", "b", "c") if s != config.faulty]
            self._work_order = str(self.rng.choice(others))
            self.misread = True
        else:
            self._work_order = config.faulty
            self.misread = False
        self.answers = 0
        self.commands = 0

    # -------------------------------------------------------------- semantics

    def answer_which_connector(self) -> str:
        """Reply to the vehicle's query, from the work order."""
        self.answers += 1
        return self._work_order

    @property
    def believes(self) -> str:
        return self._work_order

    # ------------------------------------------------------------ motor policy

    def dwell(self, round_trip: float) -> float:
        """How long the pilot waits before committing the next step.

        One round trip to see the result of the last command, plus their own
        reaction time. This single number is why move-and-wait teleoperation is
        slow, and it is not a penalty applied to teleop — it is the definition of
        working through a delayed link.
        """
        return round_trip + self.reaction

    def step_size(self, in_contact: bool) -> float:
        return self.model.step_contact if in_contact else self.model.step_free
