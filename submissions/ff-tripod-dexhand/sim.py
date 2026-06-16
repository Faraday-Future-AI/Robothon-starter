"""
Core simulation rollout shared by run.py (headless metrics) and render_demo.py (video).

`run_episode` steps the MuJoCo model under the TripodController for one full
grasp -> lift -> reorient -> place -> release cycle, collecting telemetry and
(optionally) emitting rendered frames through a callback.
"""
from __future__ import annotations
import math
import numpy as np
import mujoco

from controller import TripodController

PHASE_CAPTION = {
    "settle":   "1 - Object settles, hand open",
    "reach":    "2 - Descend around the cube",
    "grasp":    "3 - Close until force-closure (touch feedback)",
    "lift":     "4 - Lift off the table",
    "reorient": "5 - In-hand reorientation (wrist roll)",
    "place":    "6 - Lower back to the table",
    "release":  "7 - Open and retract",
    "done":     "Task complete",
}


def quat_yaw(q):
    """Yaw angle (rad) about world z from a wxyz quaternion."""
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def randomize_object(m, d, seed):
    """Randomize the cube's start position/yaw to probe grasp robustness."""
    rng = np.random.default_rng(seed)
    adr = m.joint("obj_free").qposadr[0]
    d.qpos[adr + 0] += rng.uniform(-0.010, 0.010)
    d.qpos[adr + 1] += rng.uniform(-0.010, 0.010)
    yaw = rng.uniform(-0.25, 0.25)
    d.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


def run_episode(m, d, *, duration=14.0, reorient=2.6, on_frame=None,
                frame_stride=None, collect_trace=True):
    """
    Run one manipulation episode. If `on_frame` is given it is called as
    on_frame(phase, info) every `frame_stride` steps for video rendering.

    Returns (metrics_dict, trace_list).
    """
    ctrl = TripodController(m, d, reorient_angle=reorient)
    objpos_adr = m.sensor("obj_pos").adr[0]
    objquat_adr = m.sensor("obj_quat").adr[0]

    steps = int(duration / m.opt.timestep)
    trace = []
    max_lift = 0.0
    held_through_reorient = True
    reorient_in_hand_deg = 0.0
    yaw0 = None

    for i in range(steps):
        t = d.time
        phase = ctrl.step(t)
        mujoco.mj_step(m, d)

        opos = d.sensordata[objpos_adr:objpos_adr + 3].copy()
        oquat = d.sensordata[objquat_adr:objquat_adr + 4].copy()
        if yaw0 is None:
            yaw0 = quat_yaw(oquat)
        yaw_now = math.degrees(quat_yaw(oquat) - yaw0)

        if phase in ("lift", "reorient", "place"):
            max_lift = max(max_lift, opos[2])
        if phase == "reorient":
            if opos[2] < 0.06:
                held_through_reorient = False
            reorient_in_hand_deg = yaw_now

        touch = [float(d.sensordata[a]) for a in ctrl.touch_adr]
        n_contact = int((np.array(touch) > 0.02).sum())

        if collect_trace and i % 10 == 0:
            trace.append({
                "t": round(float(t), 4), "phase": phase,
                "obj_pos": [round(float(v), 4) for v in opos],
                "obj_yaw_deg": round(yaw_now, 1),
                "touch": [round(v, 3) for v in touch],
                "wrist_roll": round(float(d.qpos[m.joint("wrist_roll").qposadr[0]]), 3),
            })

        if on_frame is not None and frame_stride and i % frame_stride == 0:
            on_frame(phase, {
                "obj_z": opos[2], "yaw": yaw_now, "n_contact": n_contact,
                "touch": touch,
            })

    final_yaw = math.degrees(quat_yaw(d.sensordata[objquat_adr:objquat_adr + 4]) - yaw0)
    metrics = {
        "lifted": bool(max_lift > 0.09),
        "max_lift_height_m": round(float(max_lift), 4),
        "reorient_target_deg": round(math.degrees(reorient), 1),
        "reorient_in_hand_deg": round(float(reorient_in_hand_deg), 1),
        "final_settled_yaw_deg": round(float(final_yaw), 1),
        "held_through_reorient": bool(held_through_reorient),
        "final_obj_z_m": round(float(d.sensordata[objpos_adr + 2]), 4),
        "sim_seconds": round(float(d.time), 2),
        "phases_completed": ctrl.phase == "done",
    }
    metrics["success"] = bool(
        metrics["lifted"] and metrics["held_through_reorient"]
        and abs(reorient_in_hand_deg) > 0.6 * math.degrees(reorient))
    return metrics, trace
