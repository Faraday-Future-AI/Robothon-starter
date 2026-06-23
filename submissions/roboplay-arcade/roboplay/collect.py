"""Data collection: export per-step (state, action) trajectories for each game.

This mirrors the artifact the official starter example demos produce
(`<name>_trajectory.json`: a summary dict + sampled `trajectory_samples`) but goes
further — it logs the full robot state AND the commanded action every few control
ticks, plus the live pose of every physics prop. Reuses the existing `robot.on_step`
seam (fired right after `mj_step`), so the control loop is untouched and every value
is read straight from the running simulation.

Output: results/trajectories/<game>_seed<seed>.json + results/trajectories/manifest.json
Use case: imitation-learning datasets, replay/analysis, or auditing the physics.
"""
from __future__ import annotations
import json
import os

import numpy as np
import mujoco

from . import engine
from . import measure as M

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
TRAJ_DIR = os.path.join(RESULTS_DIR, "trajectories")

SAMPLE_EVERY = 2                          # log a sample every N control ticks (~25 Hz)

TASK = {
    "dominoes": "Tip the first domino so the contact chain topples the whole row.",
    "bowling": "Roll a ball down the lane to knock down ten pins.",
    "minigolf": "Putt a ball along the ball->cup line so it stops in the cup.",
    "stacking": "Pick scattered tiles and stack them into a standing tower.",
}


def _free_body_names(model):
    """Names of every free-floating prop body (a body driven by a free joint)."""
    names = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            b = model.jnt_bodyid[j]
            names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b))
    return names


def collect_game(game: str, seed: int) -> dict:
    """Play one (game, seed) while logging a trajectory; write it and return the summary."""
    mod = engine.load(game)
    model, robot, ctx = mod.build(seed)
    props = _free_body_names(model)
    arm_act = robot.arm_act
    grip_act = robot.grip_act
    dt = robot.substeps * model.opt.timestep

    samples = []
    tick = {"n": 0}

    def recorder(rb):
        tick["n"] += 1
        if tick["n"] % SAMPLE_EVERY:
            return
        d = rb.d
        samples.append({
            "time_s": round(rb.t, 3),
            # --- state ---
            "qpos_arm": rb.arm_q.round(4).tolist(),
            "tcp_pos": rb.tcp_pos().round(5).tolist(),
            "tcp_vel": rb.tcp_vel().round(5).tolist(),
            "finger_gap": round(rb.finger_gap(), 4),
            # --- action (commanded targets) ---
            "ctrl_arm": np.asarray(d.ctrl[arm_act]).round(4).tolist(),
            "ctrl_grip": round(float(d.ctrl[grip_act]), 1),
            # --- props ---
            "props": {nm: M.body_pos(rb.m, d, nm).round(4).tolist() for nm in props},
        })

    robot.on_step = recorder
    raw = mod.play(robot, ctx)
    score01, success, detail = mod.score(raw)

    summary = {
        "project": "RoboPlay Arcade",
        "game": game,
        "title": mod.TITLE,
        "seed": seed,
        "task": TASK.get(game, ""),
        "model": "Franka Emika Panda (mujoco_menagerie)",
        "control": "autonomous closed-loop (damped-least-squares IK + position servos)",
        "dt_s": round(dt, 4),
        "control_hz": round(1.0 / dt, 1),
        "n_props": len(props),
        "prop_bodies": props,
        "n_samples": len(samples),
        "success": bool(success),
        "points": int(round(score01 * mod.MAX_POINTS)),
        "result": detail,
        "final_metrics": raw,
        "schema": {
            "state": ["qpos_arm (7)", "tcp_pos (3)", "tcp_vel (3)", "finger_gap"],
            "action": ["ctrl_arm (7 joint targets)", "ctrl_grip (0..255)"],
            "props": "world position (3) of every free body, per sample",
        },
        "trajectory_samples": samples,
    }

    os.makedirs(TRAJ_DIR, exist_ok=True)
    out = os.path.join(TRAJ_DIR, f"{game}_seed{seed}.json")
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    return summary


def collect_all(seeds=range(2), games=None, verbose=True) -> dict:
    games = list(games) if games is not None else engine.GAMES
    index = []
    total = 0
    for g in games:
        for s in seeds:
            summ = collect_game(g, int(s))
            total += summ["n_samples"]
            index.append({"game": g, "seed": int(s), "file": f"{g}_seed{s}.json",
                          "n_samples": summ["n_samples"], "success": summ["success"],
                          "points": summ["points"]})
            if verbose:
                print(f"  [{g:9s} seed {s}] {summ['n_samples']:4d} samples  ->  "
                      f"trajectories/{g}_seed{s}.json")
    manifest = {
        "project": "RoboPlay Arcade",
        "description": "Per-step (state, action) trajectories logged from real MuJoCo physics.",
        "n_trajectories": len(index),
        "total_samples": total,
        "sample_every_ticks": SAMPLE_EVERY,
        "trajectories": index,
    }
    os.makedirs(TRAJ_DIR, exist_ok=True)
    with open(os.path.join(TRAJ_DIR, "manifest.json"), "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2, ensure_ascii=False)
    return manifest
