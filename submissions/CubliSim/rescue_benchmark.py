from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from cubli_balancer.rescue import RescueSample, enable_magnetic_dock, rescue_control_step, rescue_controller
from cubli_balancer.sim import MODEL_PATH
from cubli_balancer.state import set_corner_balance_state


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


class ZeroController:
    def torque(self, tilt_axis_body, angular_velocity_body, wheel_velocity):
        return np.zeros(3)


@dataclass
class MissionTrial:
    controller: str
    slope_deg: float
    push_rad_s: float
    payload_scale: float
    seed: int
    final_pointing_error_deg: float
    max_pointing_error_deg: float
    max_dock_error_mm: float
    max_wheel_momentum: float
    max_payload_accel_g: float
    recovery_time_s: float | None
    link_uptime_pct: float
    success: bool


def smooth_ramp(time_s: float, target_deg: float) -> float:
    if time_s < 0.75:
        return 0.0
    if time_s >= 3.25:
        return target_deg
    progress = (time_s - 0.75) / 2.5
    return target_deg * (0.5 - 0.5 * np.cos(np.pi * progress))


def run_trial(active: bool, slope_deg: float, push: float, payload_scale: float, seed: int) -> MissionTrial:
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    payload_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sensor_payload")
    model.body_mass[payload_id] *= payload_scale
    model.body_inertia[payload_id] *= payload_scale
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    set_corner_balance_state(mujoco, model, data, tilt_deg=float(rng.uniform(0.2, 1.0)))
    data.mocap_pos[0] = np.array([0.0, 0.0, 0.052])
    enable_magnetic_dock(model, data)
    controller = rescue_controller() if active else ZeroController()

    duration = 6.5
    push_times = (2.0, 4.25)
    push_index = 0
    samples: list[RescueSample] = []
    max_error = 0.0
    max_dock = 0.0
    max_momentum = 0.0
    max_accel = 0.0
    link_samples = 0
    recovery_time = None
    last_push_time = push_times[-1]

    while data.time < duration:
        angle = smooth_ramp(float(data.time), slope_deg)
        sample = rescue_control_step(model, data, controller, angle)
        samples.append(sample)
        max_error = max(max_error, sample.pointing_error_deg)
        max_dock = max(max_dock, sample.dock_error_mm)
        max_momentum = max(max_momentum, sample.wheel_momentum)
        max_accel = max(max_accel, sample.payload_accel_g)
        link_samples += int(sample.pointing_error_deg < 5.0)

        if push_index < len(push_times) and data.time >= push_times[push_index]:
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            data.qvel[3:6] += direction * push * (1.0 + 0.2 * push_index)
            push_index += 1

        if (
            data.time >= last_push_time + 0.05
            and recovery_time is None
            and sample.pointing_error_deg < 1.0
            and sample.body_rate < 0.10
        ):
            recovery_time = float(data.time - last_push_time)

        mujoco.mj_step(model, data)

    final_error = samples[-1].pointing_error_deg
    link_uptime = 100.0 * link_samples / len(samples)
    success = (
        final_error < 3.0
        and max_error < 12.0
        and max_dock < 6.0
        and link_uptime >= 95.0
        and (not active or max_momentum < 8.0)
    )
    return MissionTrial(
        controller="closed_loop" if active else "passive",
        slope_deg=slope_deg,
        push_rad_s=push,
        payload_scale=payload_scale,
        seed=seed,
        final_pointing_error_deg=final_error,
        max_pointing_error_deg=max_error,
        max_dock_error_mm=max_dock,
        max_wheel_momentum=max_momentum,
        max_payload_accel_g=max_accel,
        recovery_time_s=recovery_time,
        link_uptime_pct=link_uptime,
        success=success,
    )


def summarize(rows: list[MissionTrial], controller: str) -> dict:
    subset = [row for row in rows if row.controller == controller]
    recovery = [row.recovery_time_s for row in subset if row.recovery_time_s is not None]
    return {
        "trials": len(subset),
        "successes": sum(row.success for row in subset),
        "success_rate": sum(row.success for row in subset) / len(subset),
        "mean_final_error_deg": float(np.mean([row.final_pointing_error_deg for row in subset])),
        "worst_final_error_deg": max(row.final_pointing_error_deg for row in subset),
        "mean_link_uptime_pct": float(np.mean([row.link_uptime_pct for row in subset])),
        "mean_recovery_time_s": float(np.mean(recovery)) if recovery else None,
    }


def write_outputs(rows: list[MissionTrial]) -> None:
    OUT.mkdir(exist_ok=True)
    active = summarize(rows, "closed_loop")
    passive = summarize(rows, "passive")
    report = {
        "project": "CubliSim Rescue Sensor Node",
        "task": "Maintain an upright sensor link while magnetically docked to disturbed sloped wreckage",
        "success_thresholds": {
            "final_pointing_error_deg": 3.0,
            "max_pointing_error_deg": 12.0,
            "max_dock_error_mm": 6.0,
            "link_uptime_pct": 95.0,
            "max_wheel_momentum": 8.0,
        },
        "summary": {"closed_loop": active, "passive": passive},
        "trials": [asdict(row) for row in rows],
    }
    (OUT / "rescue_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    with (OUT / "rescue_benchmark.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(MissionTrial.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)

    markdown = f"""# Rescue Sensor Mission Benchmark

The Cubli is a magnetically docked disaster-response sensor node. The magnetic
ball joint fixes one support point while leaving attitude free; reaction wheels
must keep the cyan sensor payload upright during slope changes and aftershocks.

| Controller | Success | Mean final error | Worst final error | Link uptime | Mean recovery |
|---|---:|---:|---:|---:|---:|
| Closed loop | {active['successes']}/{active['trials']} ({active['success_rate']:.1%}) | {active['mean_final_error_deg']:.2f} deg | {active['worst_final_error_deg']:.2f} deg | {active['mean_link_uptime_pct']:.1f}% | {active['mean_recovery_time_s']:.2f} s |
| Passive baseline | {passive['successes']}/{passive['trials']} ({passive['success_rate']:.1%}) | {passive['mean_final_error_deg']:.2f} deg | {passive['worst_final_error_deg']:.2f} deg | {passive['mean_link_uptime_pct']:.1f}% | n/a |

The matrix covers 10/20/30 degree wreckage slopes, two aftershocks per trial,
three impulse levels, and 0.75x/1.25x sensor-payload mass variants. All trials
are deterministic and machine-readable in `rescue_benchmark.json`.
"""
    (OUT / "rescue_benchmark.md").write_text(markdown, encoding="utf-8")

    active_pct = active["success_rate"] * 100.0
    passive_pct = passive["success_rate"] * 100.0
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="760" height="360" viewBox="0 0 760 360">
<rect width="760" height="360" fill="#f8fafc"/><text x="40" y="42" font-family="Arial" font-size="24" font-weight="700">Rescue mission: closed loop vs passive</text>
<text x="40" y="72" font-family="Arial" font-size="15" fill="#475569">36 deterministic slope, payload and aftershock trials</text>
<rect x="90" y="{300-active_pct*2.1:.1f}" width="190" height="{active_pct*2.1:.1f}" rx="8" fill="#0ea5a4"/>
<rect x="430" y="{300-passive_pct*2.1:.1f}" width="190" height="{passive_pct*2.1:.1f}" rx="8" fill="#ef4444"/>
<text x="185" y="{285-active_pct*2.1:.1f}" text-anchor="middle" font-family="Arial" font-size="25" font-weight="700">{active_pct:.0f}%</text>
<text x="525" y="{285-passive_pct*2.1:.1f}" text-anchor="middle" font-family="Arial" font-size="25" font-weight="700">{passive_pct:.0f}%</text>
<text x="185" y="330" text-anchor="middle" font-family="Arial" font-size="18">Closed-loop reaction wheels</text>
<text x="525" y="330" text-anchor="middle" font-family="Arial" font-size="18">Passive baseline</text>
</svg>"""
    (OUT / "rescue_benchmark.svg").write_text(svg, encoding="utf-8")


def main() -> None:
    rows = []
    trial = 0
    for slope in (10.0, 20.0, 30.0):
        for push in (0.18, 0.32, 0.46):
            for payload_scale in (0.75, 1.25):
                seed = 6200 + trial
                rows.append(run_trial(True, slope, push, payload_scale, seed))
                rows.append(run_trial(False, slope, push, payload_scale, seed))
                trial += 1
    write_outputs(rows)
    active = summarize(rows, "closed_loop")
    passive = summarize(rows, "passive")
    print(f"Closed loop: {active['successes']}/{active['trials']} ({active['success_rate']:.1%})")
    print(f"Passive: {passive['successes']}/{passive['trials']} ({passive['success_rate']:.1%})")
    print(f"Closed-loop mean final error: {active['mean_final_error_deg']:.2f} deg")
    print(f"Passive mean final error: {passive['mean_final_error_deg']:.2f} deg")


if __name__ == "__main__":
    main()
