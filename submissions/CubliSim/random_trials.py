from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from cubli_balancer.controller import ReactionWheelController
from cubli_balancer.sim import MODEL_PATH
from cubli_balancer.story import control_step, lock_contact_corner, reset_story, rotation_matrix


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


@dataclass
class RandomTrial:
    trial: int
    seed: int
    tilt_deg: float
    push_x: float
    push_y: float
    spin_z: float
    final_error_deg: float
    max_error_deg: float
    max_contact_drift_mm: float
    max_body_rate: float
    success: bool


def run_trial(trial: int, seed: int, duration: float) -> RandomTrial:
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    tilt_deg = float(rng.uniform(0.0, 5.0))
    reset_story(mujoco, model, data, tilt_deg=tilt_deg)
    controller = ReactionWheelController()

    push_x = float(rng.uniform(-0.35, 0.35))
    push_y = float(rng.uniform(-0.25, 0.25))
    spin_z = float(rng.uniform(-1.4, 1.4))
    push_step = int(0.35 * duration / model.opt.timestep)

    max_error = 0.0
    max_drift = 0.0
    max_body_rate = 0.0
    final_error = 0.0

    for step in range(int(duration / model.opt.timestep)):
        sample = control_step(mujoco, model, data, controller, showcase_attitude_hold=False)
        final_error = sample.error_deg
        max_error = max(max_error, sample.error_deg)
        max_drift = max(max_drift, sample.contact_drift_mm)
        max_body_rate = max(max_body_rate, sample.body_rate)

        if step == push_step:
            data.qvel[3:6] += np.array([push_x, push_y, spin_z])

        mujoco.mj_step(model, data)
        cube_rotation = rotation_matrix(mujoco, data.qpos[3:7])
        lock_contact_corner(mujoco, model, data, cube_rotation, sample.platform_deg)

    success = final_error < 2.0 and max_drift < 1.0 and data.qpos[2] > 0.25
    return RandomTrial(
        trial=trial,
        seed=seed,
        tilt_deg=tilt_deg,
        push_x=push_x,
        push_y=push_y,
        spin_z=spin_z,
        final_error_deg=final_error,
        max_error_deg=max_error,
        max_contact_drift_mm=max_drift,
        max_body_rate=max_body_rate,
        success=success,
    )


def write_csv(path: Path, rows: list[RandomTrial]) -> None:
    fields = list(RandomTrial.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in fields})


def write_markdown(path: Path, rows: list[RandomTrial]) -> None:
    successes = sum(row.success for row in rows)
    rate = successes / len(rows)
    max_final_error = max(row.final_error_deg for row in rows)
    max_drift = max(row.max_contact_drift_mm for row in rows)
    lines = [
        "# Random Disturbance Trials",
        "",
        f"- Trials: {len(rows)}",
        f"- Successes: {successes}",
        f"- Success rate: {rate:.1%}",
        f"- Worst final corner error: {max_final_error:.2f} deg",
        f"- Worst support-marker drift: {max_drift:.6f} mm",
        "",
        "| Trial | Tilt | Push x | Push y | Spin z | Final error | Drift | Success |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.trial} | {row.tilt_deg:.2f} | {row.push_x:.2f} | {row.push_y:.2f} | "
            f"{row.spin_z:.2f} | {row.final_error_deg:.2f} deg | "
            f"{row.max_contact_drift_mm:.6f} mm | {row.success} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic randomized Cubli disturbance trials.")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    rows = [run_trial(trial=i + 1, seed=args.seed + i, duration=args.duration) for i in range(args.trials)]
    write_csv(OUT / "random_trials.csv", rows)
    write_markdown(OUT / "random_trials.md", rows)
    successes = sum(row.success for row in rows)
    print(f"Random trials: {successes}/{len(rows)} success ({successes / len(rows):.1%})")
    print(f"Worst final error: {max(row.final_error_deg for row in rows):.2f} deg")
    print(f"Worst drift: {max(row.max_contact_drift_mm for row in rows):.6f} mm")


if __name__ == "__main__":
    main()
