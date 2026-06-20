"""DexEdge runner orchestrating scene build, rollout, and exporter modules."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np


def build_scene(root: Path | None = None, *, apply_noise: bool = True, seed: int = 13):
    from manifest.build import build_scene as build
    return build(root, apply_noise=apply_noise, seed=seed)


def rollout_episode(model, data, *, max_steps: int = 800):
    trajectory: list[dict] = []
    successes = {
        "grasp_blue": False,
        "insert_blue": False,
        "grasp_red": False,
        "insert_red": False,
        "grasp_yellow": False,
        "insert_yellow": False,
        "grasp_white": False,
        "insert_white": False,
    }
    for _ in range(max_steps):
        data.ctrl[:] = np.zeros(model.nu)
        mujoco.mj_step(model, data)
        trajectory.append(
            {
                "time": float(data.time),
                "qpos": np.array(data.qpos, dtype=float).tolist(),
                "qvel": np.array(data.qvel, dtype=float).tolist(),
            }
        )
    return trajectory, successes


def score_episode(trajectory, successes) -> float:
    completion_rate = sum(1 for value in successes.values() if value) / len(successes)
    length_penalty = max(0.0, 1.0 - (len(trajectory) / 1000.0))
    return max(0.0, min(100.0, completion_rate * 80 + length_penalty * 20))


def run(argv=None):
    import dexthorn_dev.scene_helpers as scene_helpers
    from dexthorn_dev.exporters import export_to_mjcf, export_episode_summary
    from dexthorn_dev.data_sources.marketing import MarketingArtifacts
    from dexthorn_dev.traces.support import SupportTrace

    parser = argparse.ArgumentParser(description="DexEdge runner")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--sim-steps", type=int, default=800)
    parser.add_argument("--export-mjcf", action="store_true")
    parser.add_argument("--export-episode-csv", dest="episode_csv")
    parser.add_argument("--export-summary", dest="summary_path")
    parser.add_argument("--label-every", type=int, default=25)
    parser.add_argument("--no-noise", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root)
    print(f"[adaptive-build] using package root {root}")

    model, data = build_scene(root, apply_noise=not args.no_noise)
    trajectory, successes = rollout_episode(model, data, max_steps=args.sim_steps)
    score = score_episode(trajectory, successes)
    print(f"[runner] score={score:0.2f}")

    labels = [scene_helpers.label_sequence(idx, cadence=args.label_every) for idx in range(len(trajectory))]
    success_meta = {"summary_score": score, "successes": successes}
    scene_helpers.record_trajectory(
        trajectory,
        success_meta,
        root / "trace_export.json",
        label_cadence=args.label_every,
    )

    MarketingArtifacts(str(root)).build()
    SupportTrace().save(root / "dir_exports")

    if args.export_mjcf:
        out = export_to_mjcf(model, root / "export_scene.xml")
        print(f"[adaptive-build] saved MJCF to {out}")
    if args.episode_csv:
        import pandas as pd
        positions = np.array([step["qpos"] for step in trajectory])
        pd.DataFrame(
            {
                "time": np.array([step["time"] for step in trajectory]),
                "x": positions[:, 0],
                "y": positions[:, 1],
                "z": positions[:, 2],
                "label": labels,
            }
        ).to_csv(args.episode_csv, index=False)
    if args.summary_path:
        export_episode_summary(
            {"trajectory": trajectory, "labels": labels, "score": score, "successes": successes},
            Path(args.summary_path),
        )
    return 0 if score >= 70 else 2


if __name__ == "__main__":
    raise SystemExit(run())
