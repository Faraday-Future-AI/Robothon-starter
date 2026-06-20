"""Latency simulation for communication-delay experiments.

Simulates the effect of network/communication latency on robot control by
delaying joint-position commands before they reach the physics simulation.
This makes the Innovation scoring criterion concrete — demonstrating WHY
teleoperation fails under realistic communication delays (50–500 ms).

Usage::

    from src.control.latency import LatencySimulator

    latency = LatencySimulator(model, data, delay_seconds=0.2)
    ...
    executor.tick(dt)         # skills write desired qpos
    latency.record_and_delay(dt)  # buffer and delay the commands
    scene.step(5)             # physics steps with delayed joints
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np


class LatencySimulator:
    """Buffers joint commands and applies them after a configurable delay.

    The skills write joint targets directly to ``data.qpos`` via
    ``SkillBase.set_joint()``.  This class intercepts those writes:

    1. **Record** — snapshots whatever the skills wrote into a time-stamped
       buffer (``apply_time`` = current ``sim_time`` + ``delay``).
    2. **Delay** — replaces ``data.qpos`` with the snapshot that was recorded
       exactly ``delay`` seconds ago (the oldest pending command).

    Physics then steps with the *delayed* joint positions, creating a
    realistic lag effect: the surgeon's commands arrive late, the robot
    overshoots, and fine manipulation becomes unstable.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        delay_seconds: float = 0.0,
    ):
        self.model = model
        self.data = data
        self._delay = max(0.0, delay_seconds)
        # (apply_time, qpos_snapshot) — oldest first
        self._buffer: deque[tuple[float, np.ndarray]] = deque()
        self._sim_time = 0.0
        self._enabled = self._delay > 1e-6

        # Logging
        self._max_queue: int = 0

    # ---- properties ---------------------------------------------------------

    @property
    def delay(self) -> float:
        return self._delay

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def queue_depth(self) -> int:
        return len(self._buffer)

    @property
    def buffer_seconds(self) -> float:
        """Return the total seconds of buffered commands."""
        if not self._buffer:
            return 0.0
        return self._buffer[-1][0] - self._buffer[0][0]

    # ---- main API ----------------------------------------------------------

    def record_and_delay(self, dt: float) -> None:
        """Record the current ``data.qpos`` and apply a delayed version.

        Call this **after** skills/controller have written their desired
        joint positions but **before** ``mujoco.mj_step()``.
        """
        if not self._enabled:
            return

        # 1. Snapshot what the controller just wrote
        cmd_qpos = self.data.qpos.copy()
        self._buffer.append((self._sim_time + self._delay, cmd_qpos))

        # 2. Evict commands that are past their apply window
        #    (keep at least the last command so we always have something)
        while len(self._buffer) > 1 and self._buffer[0][0] <= self._sim_time:
            self._buffer.popleft()

        self._max_queue = max(self._max_queue, len(self._buffer))

        # 3. Apply the oldest pending command → this is what physics sees
        if self._buffer:
            _, delayed_qpos = self._buffer[0]
            self.data.qpos[:] = delayed_qpos

        self._sim_time += dt

    def reset(self) -> None:
        """Clear the buffer and reset simulation time."""
        self._buffer.clear()
        self._sim_time = 0.0
        self._max_queue = 0

    def get_stats(self) -> dict:
        """Return latency diagnostic information."""
        return {
            "delay_s": self._delay,
            "delay_ms": round(self._delay * 1000, 1),
            "enabled": self._enabled,
            "queue_depth": len(self._buffer),
            "buffer_s": round(self.buffer_seconds, 4),
            "max_queue": self._max_queue,
        }
