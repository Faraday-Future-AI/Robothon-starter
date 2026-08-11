"""Task protocol shared by every scenario."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..cell import Cell
from ..mjcf import Scene


@dataclass
class Result:
    task: str
    success: bool
    metrics: dict[str, float]
    notes: list[str] = field(default_factory=list)
    sim_seconds: float = 0.0

    def report(self) -> str:
        head = f"{self.task}: {'PASS' if self.success else 'FAIL'}"
        body = "\n".join(
            f"    {k:<22} {v:.4f}" if isinstance(v, float) else f"    {k:<22} {v}"
            for k, v in self.metrics.items()
        )
        tail = "\n".join(f"    note: {n}" for n in self.notes)
        return "\n".join(x for x in (head, body, tail) if x)


class Task(Protocol):
    name: str
    description: str
    #: measured quantity -> threshold it must beat, stated before the run
    criteria: dict[str, str]

    def build(self, seed: int = 0) -> Scene: ...

    def run(self, cell: Cell) -> Result: ...
