"""The three control modes, run against an identical episode.

    teleop   the pilot drives, through the delay, with no local force policy
    auto     the autonomy runs alone and must abstain when the evidence is
             ambiguous, because it has no authority to guess on an irreversible act
    shared   the autonomy runs the same local loops, and asks the surface for the
             one decision it cannot make

Everything that differs between modes is in this file. The physics, the scene
randomisation, the scoring and the skill library are shared, so a difference in
the results table is a difference in who decides what — which is the claim.

The delay is charged the same way in every mode that uses the link: a message is
handed to `Link` and arrives one one-way latency later, and nothing in the
vehicle-side loops ever waits on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .autonomy import Autonomy
from .kinematics import look_along
from .link import Link
from .operator import SyntheticOperator
from .skills import BOLT_STROKE, GRIP_FORCE, Skills, run
from .task import Episode, Metrics


@dataclass
class ModeResult:
    metrics: Metrics
    log: list[str]


def _survey(episode: Episode, auto: Autonomy):
    """Run the survey generator and recover the Decision it returns."""
    gen = auto.survey()
    try:
        while True:
            next(gen)
            episode.step()
    except StopIteration as stop:
        return stop.value


def _finish(episode: Episode, mode: str, log: list[str], chose: str | None) -> ModeResult:
    mt = episode.metrics
    mt.mode = mode
    mt.chose = chose or ""
    return ModeResult(mt, log)


# --------------------------------------------------------------------- shared


def run_shared(episode: Episode, renderer, rng=None) -> ModeResult:
    """Autonomy for the loops, human for the judgement call.

    The only thing that crosses the link is a question and an answer. The vehicle
    parks while it waits — deliberately, since holding position is the safe state
    — and that wait is charged to the clock as `waiting`.
    """
    cfg = episode.config
    auto = Autonomy(episode, renderer, rng)
    auto.reset()
    operator = SyntheticOperator(cfg, rng=rng)
    link = Link(cfg.latency)
    log: list[str] = []

    decision = _survey(episode, auto)
    log.extend(auto.log)

    slot = decision.slot
    if not decision.confident:
        # Ask the surface. One round trip plus the operator's reaction.
        episode.metrics.queries += 1
        t_ask = float(episode.scene.data.time)
        link.command(t_ask, {"q": "which connector?", "scores": decision.scores})
        log.append(
            f"margin {decision.margin:.3f} < threshold — querying surface "
            f"(round trip {link.round_trip:.1f}s)"
        )
        wait = link.round_trip + operator.reaction
        if not run(episode, auto.skills.hold_for(wait)):
            return _finish(episode, "shared", log, slot)
        slot = operator.answer_which_connector()
        episode.metrics.waiting += wait
        episode.metrics.interventions += 1
        log.append(f"surface says connector {slot} (work order){' [misread]' if operator.misread else ''}")

    if slot is None:
        log.append("no candidate at all — aborting")
        return _finish(episode, "shared", log, slot)

    run(episode, auto.execute(slot))
    log.extend(auto.log[1:])
    log.extend(auto.skills.log)
    return _finish(episode, "shared", log, slot)


# ----------------------------------------------------------------------- auto


def run_auto(episode: Episode, renderer, rng=None, guess: bool = False) -> ModeResult:
    """Autonomy alone. Abstains when the image does not identify the fault.

    Abstention is a failed mission, and that is the honest accounting: an
    unsupervised vehicle that will not guess is safe and incomplete.

    With `guess=True` it takes its best candidate regardless of confidence. That
    variant exists so the cost of the alternative policy is MEASURED rather than
    asserted — see the `auto-guess` row in the results table, which is where the
    wrong-part failures show up.
    """
    auto = Autonomy(episode, renderer, rng)
    auto.reset()
    log: list[str] = []

    decision = _survey(episode, auto)
    log.extend(auto.log)

    mode_name = "auto-guess" if guess else "auto"
    if not decision.confident:
        if not guess:
            log.append(
                f"margin {decision.margin:.3f} below threshold and no one to ask — "
                "abstaining rather than guessing on an irreversible pull"
            )
            episode.metrics.abstained = True
            return _finish(episode, mode_name, log, None)
        log.append(
            f"margin {decision.margin:.3f} below threshold, but policy is to "
            f"proceed anyway — committing to {decision.slot}"
        )

    if decision.slot is None:
        return _finish(episode, mode_name, log, None)
    run(episode, auto.execute(decision.slot))
    log.extend(auto.log[1:])
    log.extend(auto.skills.log)
    return _finish(episode, mode_name, log, decision.slot)


def run_auto_guess(episode: Episode, renderer, rng=None) -> ModeResult:
    """Same autonomy, opposite governance: never abstain, always commit."""
    return run_auto(episode, renderer, rng, guess=True)


# --------------------------------------------------------------------- teleop


def run_teleop(episode: Episode, renderer, rng=None) -> ModeResult:
    """The pilot drives every motion, through the delay, with no local force loop.

    Waypoints are computed from a view one delay old and expressed in the VEHICLE
    frame, then executed against the vehicle's pose when they arrive. The error is
    therefore exactly the base motion over the round trip — earned, not injected.
    """
    cfg = episode.config
    operator = SyntheticOperator(cfg, rng=rng)
    link = Link(cfg.latency)
    skills = Skills(episode)
    pilot = _TeleopPilot(episode, skills, operator, link)
    log: list[str] = []

    slot = operator.believes
    log.append(
        f"pilot works from the work order: connector {slot}"
        f"{' [misread]' if operator.misread else ''}; "
        f"round trip {link.round_trip:.1f}s, reaction {operator.reaction:.1f}s"
    )

    if pilot.unlock(slot) and pilot.extract(slot):
        pilot.fetch_and_insert()
    log.extend(pilot.log)
    # Every waypoint is a human action, so the command count IS the workload.
    episode.metrics.interventions = operator.commands
    return _finish(episode, "teleop", log, slot)


class _TeleopPilot:
    """Executes a stage as a sequence of delayed, force-blind waypoints."""

    def __init__(self, episode, skills: Skills, operator: SyntheticOperator, link: Link):
        self.ep = episode
        self.sk = skills
        self.op = operator
        self.link = link
        self.log: list[str] = []

    # The pilot's only actuator interface: "put the tool here", no yielding.
    def _goto(self, vehicle_frame_target: np.ndarray, mat, grip=None, speed=0.05) -> bool:
        """Send a vehicle-frame pose, wait out the delay, then track it.

        The conversion back to world uses the vehicle's pose NOW, while the target
        was chosen from the vehicle's pose one delay ago. That difference is the
        teleoperation error.
        """
        ep, s = self.ep, self.ep.scene
        self.op.commands += 1

        # Uplink: the pilot's view is one latency old, so snapshot the vehicle
        # pose, then let that much time pass before the command is acted on.
        captured_pos = s.data.qpos[s.rov_qadr : s.rov_qadr + 3].copy()
        captured_mat = s.data.xmat[s.rov_body].reshape(3, 3).copy()
        if not run(ep, self.sk.hold_for(self.link.round_trip + self.op.reaction, grip=grip)):
            return False

        # Downlink arrives: rebuild the world target from the CURRENT vehicle pose.
        now_pos = s.data.qpos[s.rov_qadr : s.rov_qadr + 3]
        now_mat = s.data.xmat[s.rov_body].reshape(3, 3)
        local = captured_mat.T @ (vehicle_frame_target - captured_pos)
        world_target = now_pos + now_mat @ local

        return run(
            ep,
            self.sk.move_to(
                world_target,
                mat,
                speed=speed,
                tol=0.006,
                timeout=12.0,
                grip=grip,
                # No admittance: a pilot 2 s away has no force loop. This is the
                # single most consequential line in the mode comparison.
                contact_cap=1e6,
            ),
        )

    def _grasp_with_retries(self, target, mat, diameter: float, label: str, tries: int = 3) -> bool:
        """Approach and close, retrying after a failed grab.

        A pilot who feels nothing and sees a missed grab one round trip later will
        back off and try again — so the model does too, and pays a full round trip
        plus reaction for each attempt. Denying teleop retries would make it fail
        at the first grasp in every episode, which says more about the model than
        about teleoperation. The cost shows up honestly in the mission clock.
        """
        offsets = [(0.0, 0.0), (0.0, 0.007), (0.0, -0.007)]
        for attempt in range(tries):
            dy, dz = offsets[attempt % len(offsets)]
            if attempt:
                run(self.ep, self.sk.open_grip(0.075))
                back = self.ep.scene.tcp_pos + np.array([-0.07, 0.0, 0.0])
                run(self.ep, self.sk.move_to(back, mat, speed=0.06, tol=0.015,
                                             timeout=8.0, contact_cap=1e6))
                self.log.append(f"pilot: missed {label}, backing off to retry")
            if not run(self.ep, self.sk.open_grip(diameter + 0.021)):
                continue
            aim = np.asarray(target, dtype=float) + np.array([0.0, dy, dz])
            self._goto(aim, mat, speed=0.04)
            if run(self.ep, self.sk.close_grip(GRIP_FORCE)):
                return True
        self.log.append(f"pilot: gave up on {label}")
        return False

    def unlock(self, slot: str) -> bool:
        # The pilot knows the hardware as well as the autonomy does: same grasp
        # point, same stroke. Only the information and the timing are handicapped.
        # (This once used a stale grasp offset from before the knob was reoriented,
        # which had the pilot reaching 30 mm past the handle and failing every
        # episode at the first step — a straw man, not a finding.)
        knob = self.sk.knob_pose(slot)
        mat = look_along([1.0, 0.0, 0.0])
        grasp = knob + np.array([-0.012, 0.0, 0.0])
        self.log.append("pilot: approaching bolt knob")
        if not run(self.ep, self.sk.set_gap(0.055)):
            return False
        if not self._goto(knob + np.array([-0.10, 0.0, 0.0]), mat, speed=0.08):
            return False
        if not run(self.ep, self.sk.open_grip(0.053)):
            return False
        if not self._grasp_with_retries(grasp, mat, 0.032, "the bolt knob"):
            return False
        self.log.append("pilot: dragging bolt open in steps")
        # Move-and-wait along the stroke: the pilot cannot watch it continuously.
        target = grasp + np.array([0.0, -BOLT_STROKE - 0.004, 0.0])
        for _ in range(4):
            if not self._goto(target, mat, grip=GRIP_FORCE, speed=0.03):
                break
            if self.ep.scene.bolt_travel(slot) > 0.064:
                break
        run(self.ep, self.sk.open_grip(0.075))
        travel = self.ep.scene.bolt_travel(slot)
        self.log.append(f"pilot: bolt at {travel * 1000:.0f} mm")
        return travel > 0.064

    def extract(self, slot: str) -> bool:
        stem = self.sk.stem_pose(slot)
        mat = look_along([1.0, 0.0, 0.0])
        self.log.append("pilot: approaching connector stem")
        if not run(self.ep, self.sk.set_gap(0.055)):
            return False
        if not self._goto(stem + np.array([-0.09, 0.0, 0.0]), mat, speed=0.08):
            return False
        if not self._grasp_with_retries(stem, mat, 0.034, "the connector stem"):
            return False
        self.log.append("pilot: pulling in steps")
        for i in range(4):
            pull = self.sk.stem_pose(slot) + np.array([-0.035 * (i + 1), 0.0, 0.0])
            if not self._goto(pull, mat, grip=GRIP_FORCE, speed=0.025):
                break
            if self.ep.scene.conn_travel(slot) > self.ep.scene.limits.extracted:
                break
        run(self.ep, self.sk.open_grip(0.075))
        travel = self.ep.scene.conn_travel(slot)
        self.log.append(f"pilot: connector at {travel * 1000:.0f} mm")
        return travel > self.ep.scene.limits.extracted

    def fetch_and_insert(self) -> bool:
        """Fetch the plug, then attempt the insertion blind.

        The insertion is where the delay actually bites. A force-guided search
        needs to feel the lip and react within milliseconds; across a round trip
        the pilot can only try an offset, wait to see whether it went in, and try
        another. Each attempt costs a round trip plus reaction.
        """
        mat = look_along([1.0, 0.0, 0.0])
        stem = self.sk.plug_stem
        self.log.append("pilot: fetching the replacement plug")
        run(self.ep, self.sk.set_gap(0.055))
        if not self._goto(stem + np.array([-0.10, 0.0, 0.0]), mat, speed=0.08):
            return False
        if not self._grasp_with_retries(stem, mat, 0.034, "the plug"):
            return False

        s = self.ep.scene
        panel_mat = s.data.xmat[s.panel_body].reshape(3, 3)
        axis = panel_mat[:, 0]
        mouth = self.sk.spare_port_mouth
        grip_offset = float(np.linalg.norm(s.tcp_pos - s.spare_tip))

        self.log.append("pilot: attempting insertion without force feedback")
        offsets = [(0.0, 0.0), (0.006, 0.0), (-0.006, 0.0), (0.0, 0.006),
                   (0.0, -0.006), (0.006, 0.006)][: self.op.model.insertion_attempts]
        for dy, dz in offsets:
            lateral = panel_mat @ np.array([0.0, dy, dz])
            stage = mouth + lateral - axis * (grip_offset + 0.05)
            if not self._goto(stage, mat, grip=GRIP_FORCE, speed=0.06):
                continue
            deep = mouth + lateral - axis * (grip_offset - 0.075)
            self._goto(deep, mat, grip=GRIP_FORCE, speed=0.015)
            if self.ep.metrics.damage_events or self.ep.metrics.timed_out:
                self.log.append("pilot: aborting, damage or out of time")
                return False
            depth = self.sk._plug_depth()
            self.log.append(f"pilot: attempt reached {depth * 1000:.0f} mm")
            if depth > 0.060:
                run(self.ep, self.sk.open_grip(0.075))
                run(self.ep, self.sk.hold_for(0.5))
                back = s.tcp_pos - axis * 0.12
                run(self.ep, self.sk.move_to(back, mat, speed=0.06, tol=0.02))
                return self.ep.plug_seated()
            retreat = s.tcp_pos - axis * 0.04
            run(self.ep, self.sk.move_to(retreat, mat, speed=0.05, tol=0.015, grip=GRIP_FORCE,
                                         timeout=8.0, contact_cap=1e6))
        self.log.append("pilot: out of insertion attempts")
        return False


# ---------------------------------------------------------------------- utils


MODES = {
    "teleop": run_teleop,
    "auto": run_auto,
    "auto-guess": run_auto_guess,
    "shared": run_shared,
}
