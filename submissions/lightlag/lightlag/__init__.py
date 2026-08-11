"""Lightlag — shared autonomy for subsea intervention under communication delay.

The package is deliberately flat and single-purpose. Entry points that matter:

    lightlag.task.Episode        one intervention, randomised and scored
    lightlag.modes.MODES         teleop / auto / auto-guess / shared
    lightlag.eval.run_suite      the comparison that produces the results table
"""

__all__ = ["task", "modes", "eval", "skills", "control", "autonomy"]
