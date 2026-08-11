"""Task scenarios."""

from .base import Result, Task
from .fold import FoldTask

TASKS = {t.name: t for t in (FoldTask,)}

__all__ = ["FoldTask", "Result", "Task", "TASKS"]
