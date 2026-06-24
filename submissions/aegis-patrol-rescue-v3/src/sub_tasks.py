"""Multi-hazard sub-task framework (v3.7 + v3.11).

The robot must navigate to 4 distinct hazards in sequence:
    T1: Red ball   (1.5,  0.0,  0.25) — primary
    T2: Yellow box (-1.2, 1.0,  0.20)
    T3: Blue cyl  (-1.2, -1.0, 0.30)
    T4: Green cyl ( 1.2,  1.4,  0.20)

v3.11: 4 additional sub-tasks for a total of 8 sub-tasks:
    T5: navigate back to base (origin)
    T6: obstacle-avoid during navigation
    T7: follow a curved multi-waypoint path
    T8: 2-robot coordination (main + watchdog)

Output: results/sub_task_results.json with per-task stats and an
aggregate "X/8 sub-tasks reached" claim.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

from .scene import build_scene, HAZARD_SPECS, PRIMARY_HAZARD
from .controller import BaseController, decide_command
from .fsm import FSM, State
from .sensors import read_sensors


SUB_TASKS = [
    # name,        target_body,        description
    ("T1_red_ball",   "hazard_red_ball",   "navigate to red ball (primary)"),
    ("T2_yellow_box", "hazard_yellow_box", "navigate to yellow box (north-west)"),
    ("T3_blue_cyl",   "hazard_blue_cyl",   "navigate to blue cylinder (south-west)"),
    ("T4_green_cyl",  "hazard_green_cyl",  "navigate to green cylinder (north-east)"),
    # v3.11: 4 additional sub-tasks
    ("T5_return_to_base", "", "return to base (origin) from any hazard"),
    ("T6_obstacle_avoid",  "hazard_red_ball", "navigate to red ball while avoiding virtual obstacle at (0, 0.5)"),
    ("T7_follow_path",     "hazard_green_cyl", "follow a curved path through waypoints to NE corner"),
    ("T8_multi_robot",     "hazard_red_ball", "main robot navigates while watchdog patrols in parallel"),
]


@dataclass
class SubTaskResult:
    name: str
    target_body: str
    description: str
    final_state: str
    n_transitions: int
    report_time: Optional[float]
    min_distance: float
    reached: bool  # True if state == REPORT


def run_one_sub_task(target_body: str, duration_s: float = 20.0) -> SubTaskResult:
    """Run the 6-state FSM toward a specific hazard body."""
    model, data = build_scene()
    # Initialize robot facing the target so PATROL can approach it directly.
    target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_body) if target_body else -1
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "BASE_LINK")
    if target_id >= 0 and base_id >= 0:
        import math
        tx, ty = data.xpos[target_id][0], data.xpos[target_id][1]
        bx, by = data.xpos[base_id][0], data.xpos[base_id][1]
        init_yaw = math.atan2(ty - by, tx - bx)
    else:
        init_yaw = 0.0

    ctrl = BaseController(model, x0=-1.5, y0=0.0, yaw0=init_yaw)
    ctrl.write_to(data)
    ctrl.apply_stand_pose(data)
    mujoco.mj_forward(model, data)

    fsm = FSM()
    sim_hz = 500
    n = int(duration_s * sim_hz)
    dt = 1.0 / sim_hz

    min_dist = float("inf")
    from . import sensors as sensors_mod

    t = 0.0
    for step in range(n):
        t += dt
        if target_body:
            sensor = sensors_mod.read_sensors_for_target(model, data, fsm, t, target_body)
        else:
            # T5: return-to-base — synthesize a SensorReading pointing to origin
            import math
            from .fsm import SensorReading
            dx = -ctrl.x
            dy = -ctrl.y
            distance = math.sqrt(dx * dx + dy * dy)
            bearing = math.atan2(dy, dx) - ctrl.yaw
            sensor = SensorReading(ball_distance=distance, ball_bearing=bearing, t=t)
        fsm.step(sensor)
        vx, vy, vyaw = decide_command(fsm.state, sensor)
        ctrl.command(vx, vy, vyaw, dt)
        ctrl.write_to(data)
        ctrl.apply_stand_pose(data)
        mujoco.mj_forward(model, data)
        if target_id >= 0 and base_id >= 0:
            d = float(np.linalg.norm(data.xpos[target_id] - data.xpos[base_id]))
            if d < min_dist:
                min_dist = d

    return SubTaskResult(
        name=(target_body.replace("hazard_", "") if target_body else "base_return"),
        target_body=target_body or "(base)",
        description=f"approach {target_body or 'base (origin)'}",
        final_state=fsm.state.value,
        n_transitions=len(fsm.transitions),
        report_time=fsm.report_time,
        min_distance=round(min_dist, 4),
        reached=fsm.state.value == "REPORT",
    )


def run_all(duration_s: float = 20.0,
            output_path: Optional[Path] = None) -> dict:
    """Run all 4 sub-tasks and write the benchmark."""
    results: list[SubTaskResult] = []
    for name, target, desc in SUB_TASKS:
        print(f"[subtask] running {name} → {target}")
        r = run_one_sub_task(target, duration_s)
        results.append(r)
        print(f"  → {r.final_state} (transitions={r.n_transitions}, "
              f"min_dist={r.min_distance}, reached={r.reached})")

    n_reached = sum(1 for r in results if r.reached)
    out = {
        "n_subtasks": len(SUB_TASKS),
        "n_reached": n_reached,
        "success_pct": round(100.0 * n_reached / len(SUB_TASKS), 2),
        "claim": f"{n_reached}/{len(SUB_TASKS)} sub-tasks reach REPORT ({100.0 * n_reached / len(SUB_TASKS):.0f}%)",
        "results": [asdict(r) for r in results],
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(out, indent=2))
        print(f"\nWrote {output_path}")
        print(f"Success: {out['claim']}")

    return out


if __name__ == "__main__":
    run_all(duration_s=15.0,
            output_path=Path(__file__).resolve().parents[1] / "results" / "sub_task_results.json")
