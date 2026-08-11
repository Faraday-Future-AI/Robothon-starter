"""Long-horizon manipulation state machine: pick, carry, sort, repeat.

Every parcel is handled by the same seven-phase cycle

    approach -> descend -> grasp -> lift -> transfer -> release -> retreat

and each phase name is written into the trajectory log, which makes the dataset
produced by `collect_dataset.py` directly usable for phase-conditioned learning.

Geometry note: the jaw pads are 84 mm long while a parcel is only 26 mm tall, so
the grasp pose is offset upwards by `GRASP_Z_OFFSET`.  That way the fingertips
stay clear of the bench surface instead of digging into it.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kinematics import nearest_grasp_yaw  # noqa: E402
from tidy_env import (DEFAULT_JOBS, GRIPPER_CLOSED, GRIPPER_OPEN, HOME_POSITION,  # noqa: E402
                      HOME_YAW, SortingJob, TidyEnv)

HOVER_HEIGHT = 0.20
GRASP_Z_OFFSET = 0.018
CARRY_HEIGHT = 0.34
RELEASE_HEIGHT = 0.16
GRASP_FORCE_THRESHOLD = 0.1   # Newton, per fingertip touch sensor
LIFT_HEIGHT_THRESHOLD = 0.22  # parcel centre height that proves a successful lift


class TidyTask:
    """Drives `TidyEnv` through the full sorting sequence."""

    def __init__(self, env: TidyEnv, jobs: Sequence[SortingJob] = DEFAULT_JOBS,
                 max_attempts: int = 2, verbose: bool = True) -> None:
        self.env = env
        self.jobs = tuple(jobs)
        self.max_attempts = int(max_attempts)
        self.verbose = bool(verbose)
        self.reports: List[dict] = []

    # ------------------------------------------------------------------ util
    def _say(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def _phase(self, job: SortingJob, name: str) -> None:
        self.env.phase = job.label + "/" + name

    # ------------------------------------------------------------- primitives
    def pick(self, job: SortingJob) -> Dict[str, float]:
        """Hover above the parcel, descend, close the jaws and lift."""
        env = self.env
        parcel = env.body_position(job.parcel)
        approach_yaw = float(np.arctan2(parcel[1], parcel[0]))
        yaw = nearest_grasp_yaw(env.body_yaw(job.parcel), approach_yaw)

        self._phase(job, "approach")
        env.move_to_pose([parcel[0], parcel[1], HOVER_HEIGHT], yaw, duration=1.6,
                         grip_target=GRIPPER_OPEN)

        # Re-read the pose: earlier motions may have nudged the parcel.
        parcel = env.body_position(job.parcel)
        self._phase(job, "descend")
        pos_err, rot_err = env.move_to_pose(
            [parcel[0], parcel[1], parcel[2] + GRASP_Z_OFFSET], yaw, duration=1.2)

        self._phase(job, "grasp")
        env.set_gripper(GRIPPER_CLOSED, duration=0.6)
        env.settle(0.3)
        left, right = env.jaw_touch()

        self._phase(job, "lift")
        env.move_to_pose([parcel[0], parcel[1], CARRY_HEIGHT], yaw, duration=1.4)
        env.settle(0.2)
        height = float(env.body_position(job.parcel)[2])

        return {
            "ik_position_error": round(float(pos_err), 6),
            "ik_orientation_error": round(float(rot_err), 6),
            "touch_left": round(left, 4),
            "touch_right": round(right, 4),
            "parcel_height": round(height, 4),
            "grasped": bool(height > LIFT_HEIGHT_THRESHOLD
                            and min(left, right) > GRASP_FORCE_THRESHOLD),
            "grasp_yaw": round(float(yaw), 4),
        }

    def place(self, job: SortingJob) -> None:
        """Carry the parcel over its bin, drop it and clear the bin again."""
        env = self.env
        target = env.body_position(job.bin_body)
        yaw = float(np.arctan2(target[1], target[0]))

        self._phase(job, "transfer")
        env.move_to_pose([target[0], target[1], CARRY_HEIGHT], yaw, duration=2.0)
        env.move_to_pose([target[0], target[1], RELEASE_HEIGHT], yaw, duration=1.0)

        self._phase(job, "release")
        env.set_gripper(GRIPPER_OPEN, duration=0.5)
        env.settle(0.5)

        self._phase(job, "retreat")
        env.move_to_pose([target[0], target[1], CARRY_HEIGHT], yaw, duration=1.1)

    def sort_parcel(self, job: SortingJob) -> dict:
        """Full cycle for a single parcel, including one re-grasp attempt."""
        attempts = 0
        pick_info: Dict[str, float] = {}
        while attempts < self.max_attempts:
            attempts += 1
            pick_info = self.pick(job)
            if pick_info["grasped"]:
                break
            self._say("  ! grasp attempt " + str(attempts) + " failed, retrying")
            self.env.set_gripper(GRIPPER_OPEN, duration=0.4)

        self.place(job)
        delivered = self.env.parcel_in_bin(job)
        report = dict(pick_info)
        report.update({"parcel": job.label, "attempts": attempts, "delivered": bool(delivered)})
        self._say("  " + ("[ok]  " if delivered else "[miss]") + " parcel " + job.label
                  + " -> " + job.bin_body + " after " + str(attempts) + " attempt(s)")
        return report

    # -------------------------------------------------------------- top level
    def run(self) -> dict:
        self._say("[task] sorting " + str(len(self.jobs)) + " parcels into colour-matched bins")
        self.reports = []
        for job in self.jobs:
            self.reports.append(self.sort_parcel(job))

        self.env.phase = "home"
        self.env.move_to_pose(HOME_POSITION, HOME_YAW, duration=1.6)
        self.env.settle(0.3)

        delivered = sum(1 for r in self.reports if r["delivered"])
        summary = {
            "parcels": len(self.reports),
            "delivered": delivered,
            "success_rate": round(delivered / max(1, len(self.reports)), 3),
            "simulated_seconds": round(float(self.env.data.time), 3),
            "control_samples": len(self.env.trajectory),
            "jobs": self.reports,
        }
        self._say("[task] delivered " + str(delivered) + "/" + str(len(self.reports))
                  + " parcels in " + str(summary["simulated_seconds"]) + " simulated seconds")
        return summary
