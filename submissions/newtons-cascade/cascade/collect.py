"""Data collection: export the per-step (state, action) trajectory of the arming
motion + the cascade, straight from physics. Mirrors the starter examples' trajectory
artifact. Output: results/trajectories/cascade_seed<seed>.json + manifest.json.
"""
from __future__ import annotations
import json
import os
import numpy as np
import mujoco

from . import chain, machine
from . import measure as M

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
TRAJ = os.path.join(RESULTS, "trajectories")
EVERY = 3


def _free_bodies(model):
    out = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            out.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.jnt_bodyid[j]))
    return out


def collect_seed(seed: int) -> dict:
    samples = []
    holder = {}

    def on_step(rb):
        holder.setdefault("free", _free_bodies(rb.m))
        holder["n"] = holder.get("n", 0) + 1
        if holder["n"] % EVERY:
            return
        d = rb.d
        samples.append({
            "time_s": round(rb.t, 3),
            "qpos_arm": rb.arm_q.round(4).tolist(),
            "ctrl_arm": np.asarray(d.ctrl[rb.arm_act]).round(4).tolist(),
            "ctrl_grip": round(float(d.ctrl[rb.grip_act]), 1),
            "tcp_pos": rb.tcp_pos().round(5).tolist(),
            "props": {nm: M.body_pos(rb.m, d, nm).round(4).tolist() for nm in holder["free"]},
        })

    res, robot, meta = chain.run_cascade(seed, on_step=on_step)
    summary = {
        "project": "Newton's Cascade",
        "task": "A Franka Panda pushes a marble to trigger a 4-stage Rube Goldberg cascade.",
        "model": "Franka Emika Panda (mujoco_menagerie)",
        "control": "autonomous closed-loop arm push (DLS IK) + solver-driven cascade",
        "seed": seed,
        "completed": res.completed,
        "stages": res.stages,
        "physics": res.physics,
        "n_samples": len(samples),
        "schema": {"state": ["qpos_arm(7)", "tcp_pos(3)"], "action": ["ctrl_arm(7)", "ctrl_grip"],
                   "props": "world position of every free body per sample"},
        "trajectory_samples": samples,
    }
    os.makedirs(TRAJ, exist_ok=True)
    with open(os.path.join(TRAJ, f"cascade_seed{seed}.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False, default=float)
    return summary


def collect_all(seeds=range(4)):
    idx = []
    for s in seeds:
        summ = collect_seed(int(s))
        idx.append({"seed": int(s), "file": f"cascade_seed{s}.json", "n_samples": summ["n_samples"],
                    "completed": summ["completed"]})
        print(f"  [seed {s}] {summ['n_samples']} samples -> trajectories/cascade_seed{s}.json")
    man = {"project": "Newton's Cascade", "n_trajectories": len(idx),
           "description": "Per-step (state, action) arming + cascade trajectories from MuJoCo.",
           "trajectories": idx}
    os.makedirs(TRAJ, exist_ok=True)
    with open(os.path.join(TRAJ, "manifest.json"), "w", encoding="utf-8") as fp:
        json.dump(man, fp, indent=2, ensure_ascii=False, default=float)
    return man
