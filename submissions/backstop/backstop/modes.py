"""The comparison: run the same plan blind, or with a monitor allowed to react.

    blind     execute pick/place for each part and never look back
    guarded   same plan, same skills, plus a monitor that can interrupt and a
              small set of recovery policies

Everything else is identical: the same episode, the same fault injector with the
same seed, the same scoring. What differs is whether anything is watching.

The recovery policies are deliberately unclever. The claim under test is that
NOTICING is the hard part and the response can be simple, so:

    lost_payload   pick the part up again, wherever it landed, and HOLD IT
                   HARDER — re-grasping at the same force simply drops it again
    jam            abandon that bore and use another free one
    degraded_joint STOP. A joint down to 12% of its torque cannot hold the arm
                   extended against gravity, so no amount of slowing down
                   recovers the task; carrying on just risks the arm. Parking and
                   reporting the diagnosis is the correct response, and pretending
                   otherwise measured WORSE than doing nothing (0/3 with a damage
                   event, against 2/3 for a blind run that got lucky).

Which is the finding: detection is cheap and reliable, and whether it HELPS
depends on whether the fault is recoverable at all. Knowing which is which is
itself the thing worth having.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cell import N_PARTS, SLOTS
from .faults import FaultInjector
from .monitor import Monitor
from .skills import Skills, run
from .task import Episode, Metrics


@dataclass
class ModeResult:
    metrics: Metrics
    log: list[str]


def _finish(ep: Episode, mode: str, log: list[str], injector: FaultInjector,
            monitor: Monitor | None) -> ModeResult:
    mt = ep.metrics
    mt.mode = mode
    mt.fault = ep.config.fault
    mt.fault_phase = injector.record.phase
    if monitor is not None:
        kinds = [a.kind for a in monitor.alarms]
        mt.alarms = ",".join(kinds)
        expected = {"slip": "lost_payload", "jam": "jam", "fade": "degraded_joint"}
        want = expected.get(ep.config.fault)
        if want is not None:
            hits = [a for a in monitor.alarms if a.kind == want]
            mt.detected = bool(hits)
            if hits and injector.fired:
                mt.detect_latency = hits[0].at - injector.record.fired_at
        # Anything raised when nothing was injected is a false alarm; so is an
        # alarm of the wrong kind.
        mt.false_alarms = sum(1 for a in monitor.alarms if a.kind != want)
    return ModeResult(mt, log)


def _plan(ep: Episode) -> list[tuple[int, str]]:
    return [(i, SLOTS[i]) for i in range(N_PARTS)]


def run_blind(episode: Episode, rng=None) -> ModeResult:
    """No monitor. Runs the plan and takes whatever it gets."""
    sk = Skills(episode)
    injector = FaultInjector(episode.cell, episode.config)
    episode.injector = injector
    episode.monitor = None
    log: list[str] = []

    for i, slot in _plan(episode):
        episode.phase = f"pick:{i}"
        if not run(episode, sk.pick(i)):
            log.append(f"pick {i} failed")
            if episode.aborted:
                break
            continue
        episode.phase = f"place:{slot}"
        if not run(episode, sk.place(slot)):
            log.append(f"place {slot} failed")
            if episode.aborted:
                break
    run(episode, sk.park())
    log.extend(sk.log[-4:])
    return _finish(episode, "blind", log, injector, None)


def run_guarded(episode: Episode, rng=None) -> ModeResult:
    """Same plan, with a monitor that may interrupt and recover."""
    sk = Skills(episode)
    injector = FaultInjector(episode.cell, episode.config)
    monitor = Monitor(episode)
    episode.injector = injector
    episode.monitor = monitor
    log: list[str] = []
    stop = False
    #: Bores known to be blocked, so a jam is not retried into the same hole.
    blocked: set[str] = set()

    for i, _slot in _plan(episode):
        for attempt in range(3):
            slot = _choose_slot(episode, blocked)
            if slot is None:
                log.append("no free slot left")
                break

            monitor.reset_expectations(carrying=False)
            episode.phase = f"pick:{i}"
            picked = run(episode, sk.pick(i))
            alarm = _consume(monitor, log, "during pick")
            if alarm and alarm.kind == "degraded_joint":
                episode.metrics.safe_stop = True
                log.append("DIAGNOSIS: joint has lost authority — stopping, not adapting")
                stop = True
                break
            if not picked:
                if episode.aborted:
                    break
                continue

            monitor.reset_expectations(carrying=True, descending=True)
            episode.phase = f"place:{slot}"
            placed = run(episode, sk.place(slot))
            alarm = _consume(monitor, log, f"during place into {slot}")

            # Task state first, alarms second. An alarm says "something looked
            # wrong"; the part being in a bore says the job got done anyway. Acting
            # on the alarm first blacklists bores that actually worked, and two
            # mis-called jams later there is nowhere left to put anything.
            landed = episode.cell.which_slot(i)
            if landed is not None:
                blocked.discard(landed)
                break

            if alarm and alarm.kind == "lost_payload":
                episode.metrics.recoveries += 1
                sk.grip_force = -30.0
                log.append(
                    f"recovery: part dropped — re-grasping at {abs(sk.grip_force):.0f} N "
                    f"instead of 12 N"
                )
                monitor.reset_expectations(carrying=False)
                continue
            if alarm and alarm.kind == "jam":
                blocked.add(slot)
                episode.metrics.recoveries += 1
                log.append(f"recovery: slot {slot} blocked — trying another bore")
                monitor.reset_expectations(carrying=True)
                continue
            if alarm and alarm.kind == "degraded_joint":
                episode.metrics.safe_stop = True
                log.append("DIAGNOSIS: joint has lost authority — stopping, not adapting")
                stop = True
                break

            if placed:
                break
            if episode.aborted:
                break
        if stop or episode.aborted:
            break

    run(episode, sk.park())
    log.extend(sk.log[-4:])
    return _finish(episode, "guarded", log, injector, monitor)


def _consume(monitor: Monitor, log: list[str], where: str):
    alarm = monitor.latest
    if alarm is None:
        return None
    if getattr(alarm, "_seen", False):
        return None
    alarm._seen = True  # type: ignore[attr-defined]
    log.append(f"ALARM {alarm.kind} {where}: {alarm.evidence}")
    return alarm


def _choose_slot(episode: Episode, blocked: set[str]) -> str | None:
    for s in episode.free_slots():
        if s not in blocked:
            return s
    return None


MODES = {"blind": run_blind, "guarded": run_guarded}
