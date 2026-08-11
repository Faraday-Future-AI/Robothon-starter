"""The vehicle-side autonomy: survey, decide, and execute — or ask.

The autonomy owns everything that has to happen fast: the impedance loop, station
keeping, grasping, the force-guided insertion search. What it does NOT own is the
irreversible semantic decision of which connector to pull.

Its confidence is the measured margin between the best and second-best corrosion
score (see perception.py). That threshold is not a taste call — it was measured:

    panel with mineral staining   margin 0.021 mean (p90 0.036), and guessing
                                  anyway picks the wrong connector 25% of the time
    panel without staining        margin 0.173 mean (p10 0.153), never wrong

so 0.06 separates the two populations completely, with no overlap in 40 sampled
episodes. Below it the evidence genuinely does not identify the faulty unit.

What happens below the threshold is a governance choice, not a perception one:

    ABSTAIN   running alone, the autonomy stops. Pulling the wrong connector out
              of a live panel is irreversible and it has no authority to guess at
              25% odds. This is the correct behaviour for an unsupervised system
              and it is also, unavoidably, a failed mission.
    ASK       with a link to the surface, it asks — and the surface answers from
              the maintenance work order, which is information the vehicle does
              not have at any visibility.

That asymmetry is the entire argument: the machine is better at the millisecond
force loop, the human is better at the semantic call, and the delay only touches
the second one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .perception import CueReading, CueSensor
from .skills import Skill, Skills

#: Confidence margin below which the faulty unit is not identified by the image.
#: Empirically derived — see the module docstring and tools/measure_margin.py.
CONFIDENCE_THRESHOLD = 0.06

#: How many frames the survey averages. Three is enough: the clean-panel margin
#: is an order of magnitude above the per-frame noise, and the ambiguous case
#: cannot be fixed by averaging because the ambiguity is in the scene, not the
#: sensor.
SURVEY_FRAMES = 3


@dataclass
class Decision:
    """What the autonomy concluded from looking at the panel."""

    slot: str | None
    margin: float
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def confident(self) -> bool:
        return self.slot is not None and self.margin >= CONFIDENCE_THRESHOLD

    def describe(self) -> str:
        parts = ", ".join(f"{k}={v:+.3f}" for k, v in sorted(self.scores.items()))
        state = "confident" if self.confident else "UNSURE"
        return f"[{state}] pick={self.slot} margin={self.margin:.3f} ({parts})"


class Autonomy:
    """Vehicle-side skills plus a perception stack and a confidence policy."""

    def __init__(self, episode, renderer, rng: np.random.Generator | None = None):
        self.ep = episode
        self.skills = Skills(episode)
        self.cue = CueSensor(episode.scene, renderer)
        self.rng = rng or np.random.default_rng(0)
        #: Camera noise on a single chroma read. A fixed sensor property, not a
        #: difficulty dial: it is well below the clean-panel margin either way.
        self.read_noise = 0.02
        self.log: list[str] = []

    def reset(self) -> None:
        self.cue.reset()
        self.log.clear()

    # ------------------------------------------------------------------ survey

    def survey(self) -> Skill:
        """Stow the arm, look at the panel a few times, and form a Decision."""
        yield from self.skills.survey()
        # Let the vehicle settle so the survey is not smeared by arm motion.
        yield from self.skills.hold_for(0.4)
        for _ in range(SURVEY_FRAMES):
            self.cue.look(noise=self.read_noise, rng=self.rng)
            yield from self.skills.hold_for(0.12)
        reading: CueReading = self.cue.integrated()
        decision = Decision(reading.best, reading.margin, dict(reading.scores))
        self.log.append(f"survey {decision.describe()}")
        self.last_decision = decision
        return decision

    # ----------------------------------------------------------------- execute

    def execute(self, slot: str) -> Skill:
        """Carry out the intervention on `slot`. Purely local, no link needed."""
        self.log.append(f"executing on connector {slot}")
        if not (yield from self.skills.unlock(slot)):
            self.log.append("unlock failed")
            return False
        if not (yield from self.skills.extract(slot)):
            self.log.append("extract failed")
            return False
        if not (yield from self.skills.fetch_plug()):
            self.log.append("fetch failed")
            return False
        if not (yield from self.skills.insert()):
            self.log.append("insert failed")
            return False
        self.log.append("intervention complete")
        return True
