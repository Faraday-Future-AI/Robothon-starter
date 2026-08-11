"""Backstop — detecting a robot's own failures from proprioception, and finding
out when that detection actually helps.

    backstop.task.Episode      one run of the fill-the-fixture task
    backstop.modes.MODES       blind / guarded
    backstop.eval.run_suite    the comparison behind the results table
"""

__all__ = ["task", "modes", "eval", "skills", "monitor", "faults", "control"]
