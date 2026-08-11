"""The delayed link between the surface and the vehicle.

This is the constraint the whole project is built around, so it is modelled
explicitly rather than by sprinkling sleeps through the control code.

Every message pays a one-way delay in each direction:

    pilot sees the world as it was      `latency` seconds ago
    the vehicle receives an intent      `latency` seconds after it was sent

so a closed loop through the human costs 2 x latency. At the 0.6-1.5 s one-way
delay used here that is 1.2-3.0 s of round trip, which is the real figure for
acoustic and satellite-relayed subsea telemetry.

What matters is what does NOT go through this link. The impedance loop, the
station keeper and every skill in skills.py run vehicle-side at 500 Hz. Only
*intent* — which connector, proceed or abort — crosses. That asymmetry is the
entire argument for shared autonomy, and modelling the link as a queue rather
than as a sleep is what lets the eval measure it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(order=True)
class _Timed:
    deliver_at: float
    seq: int
    payload: Any = field(compare=False)


class DelayedChannel:
    """One direction of the link: send now, receive `delay` seconds later."""

    def __init__(self, delay: float):
        self.delay = float(delay)
        self._queue: deque[_Timed] = deque()
        self._seq = 0
        self.sent = 0
        self.delivered = 0

    def send(self, now: float, payload: Any) -> None:
        self._seq += 1
        self.sent += 1
        self._queue.append(_Timed(now + self.delay, self._seq, payload))

    def poll(self, now: float) -> list[Any]:
        """Everything that has finished travelling by `now`."""
        out = []
        while self._queue and self._queue[0].deliver_at <= now:
            out.append(self._queue.popleft().payload)
            self.delivered += 1
        return out

    @property
    def in_flight(self) -> int:
        return len(self._queue)

    def peek_age(self, now: float) -> float | None:
        """How long the oldest undelivered message has been travelling."""
        if not self._queue:
            return None
        return now - (self._queue[0].deliver_at - self.delay)


class Link:
    """Full-duplex delayed link: telemetry up, intent down."""

    def __init__(self, latency: float):
        self.latency = float(latency)
        self.uplink = DelayedChannel(latency)  # vehicle -> pilot (telemetry)
        self.downlink = DelayedChannel(latency)  # pilot -> vehicle (intent)
        #: Most recent telemetry the pilot has actually received.
        self.pilot_view: Any = None

    @property
    def round_trip(self) -> float:
        return 2.0 * self.latency

    def publish(self, now: float, telemetry: Any) -> None:
        self.uplink.send(now, telemetry)

    def pilot_receive(self, now: float) -> list[Any]:
        frames = self.uplink.poll(now)
        if frames:
            self.pilot_view = frames[-1]
        return frames

    def command(self, now: float, intent: Any) -> None:
        self.downlink.send(now, intent)

    def vehicle_receive(self, now: float) -> list[Any]:
        return self.downlink.poll(now)
