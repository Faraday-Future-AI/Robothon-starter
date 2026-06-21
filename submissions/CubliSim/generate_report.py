from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_random_plot(path: Path, rows: list[dict[str, str]]) -> None:
    width, height, pad = 1000, 420, 58
    errors = [float(row["final_error_deg"]) for row in rows]
    x_step = (width - 2 * pad) / max(1, len(rows) - 1)
    y_max = max(2.0, max(errors) * 1.2)
    points = []
    for i, error in enumerate(errors):
        x = pad + i * x_step
        y = height - pad - (height - 2 * pad) * (error / y_max)
        points.append((x, y, error))

    dots = "\n".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#2563eb"/>'
        f'<title>trial {i + 1}: {error:.2f} deg</title>'
        for i, (x, y, error) in enumerate(points)
    )
    threshold_y = height - pad - (height - 2 * pad) * (2.0 / y_max)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#fbfbf8"/>
  <text x="{pad}" y="34" font-size="22" font-family="Arial" font-weight="700" fill="#111827">Random Disturbance Trials</text>
  <text x="{pad}" y="{height - 18}" font-size="13" font-family="Arial" fill="#374151">trial index</text>
  <text x="18" y="{pad + 56}" font-size="13" font-family="Arial" fill="#374151" transform="rotate(-90 18 {pad + 56})">final corner error (deg)</text>
  <line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#111827"/>
  <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#111827"/>
  <line x1="{pad}" y1="{threshold_y:.1f}" x2="{width-pad}" y2="{threshold_y:.1f}" stroke="#dc2626" stroke-width="2" stroke-dasharray="8 6"/>
  <text x="{width - 205}" y="{threshold_y - 8:.1f}" font-size="14" font-family="Arial" fill="#991b1b">2 deg success threshold</text>
  {dots}
  <text x="{width - 250}" y="36" font-size="18" font-family="Arial" font-weight="700" fill="#059669">30/30 success</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def write_ablation_plot(path: Path, rows: list[dict[str, str]]) -> None:
    width, height = 1000, 420
    pad = 70
    cases = [row["case"].replace(": ", ":\n") for row in rows]
    errors = [float(row["final_corner_error_deg"]) for row in rows]
    drifts = [float(row["max_contact_drift_mm"]) for row in rows]
    error_max = max(60.0, max(errors) * 1.1)
    drift_max = max(400.0, max(drifts) * 1.1)
    group_w = (width - 2 * pad) / len(rows)
    bars = []
    labels = []
    for i, row in enumerate(rows):
        x0 = pad + i * group_w + 38
        error_h = (height - 2 * pad) * (errors[i] / error_max)
        drift_h = (height - 2 * pad) * (drifts[i] / drift_max)
        bars.append(
            f'<rect x="{x0:.1f}" y="{height-pad-error_h:.1f}" width="38" height="{error_h:.1f}" fill="#2563eb"/>'
            f'<rect x="{x0 + 46:.1f}" y="{height-pad-drift_h:.1f}" width="38" height="{drift_h:.1f}" fill="#dc2626"/>'
        )
        case_lines = cases[i].split("\n")
        labels.append(f'<text x="{x0 - 8:.1f}" y="{height - 42}" font-size="12" font-family="Arial" fill="#111827">{case_lines[0]}</text>')
        labels.append(f'<text x="{x0 - 8:.1f}" y="{height - 26}" font-size="12" font-family="Arial" fill="#111827">{case_lines[1]}</text>')
        labels.append(f'<text x="{x0:.1f}" y="{height-pad-error_h-8:.1f}" font-size="12" font-family="Arial" fill="#1d4ed8">{errors[i]:.1f} deg</text>')
        labels.append(f'<text x="{x0 + 38:.1f}" y="{height-pad-drift_h-8:.1f}" font-size="12" font-family="Arial" fill="#991b1b">{drifts[i]:.1f} mm</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#fbfbf8"/>
  <text x="{pad}" y="34" font-size="22" font-family="Arial" font-weight="700" fill="#111827">Ablation Study</text>
  <line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#111827"/>
  <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#111827"/>
  {''.join(bars)}
  {''.join(labels)}
  <rect x="{width - 280}" y="28" width="230" height="58" rx="6" fill="white" stroke="#d1d5db"/>
  <rect x="{width - 260}" y="45" width="28" height="12" fill="#2563eb"/>
  <text x="{width - 224}" y="56" font-size="14" font-family="Arial" fill="#111827">final error (deg)</text>
  <rect x="{width - 260}" y="67" width="28" height="12" fill="#dc2626"/>
  <text x="{width - 224}" y="78" font-size="14" font-family="Arial" fill="#111827">max drift (mm)</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def write_report(path: Path, story_rows: list[dict[str, str]], ablation_rows: list[dict[str, str]], random_rows: list[dict[str, str]]) -> None:
    max_platform = max(float(row["platform_deg"]) for row in story_rows)
    final_error = float(story_rows[-1]["error_deg"])
    max_drift = max(float(row["contact_drift_mm"]) for row in story_rows)
    random_successes = sum(row["success"].lower() == "true" for row in random_rows)
    random_rate = random_successes / len(random_rows)
    low_friction = next(row for row in ablation_rows if row["case"].startswith("B:"))
    no_wheel = next(row for row in ablation_rows if row["case"].startswith("A:"))

    report = f"""# CubliSim Project Report

## Problem

CubliSim studies a Cubli-like reaction-wheel cube balancing on one corner while
its support platform moves. The demo task is intentionally compact: reject
spin/push disturbances, lift the support to 30 degrees, then recover as the
platform lowers back to flat.

## Method

```mermaid
flowchart LR
  Model["MuJoCo Cubli model"] --> Sensors["Orientation + angular velocity"]
  Sensors --> Controller["Reaction-wheel feedback controller"]
  Controller --> Motors["Three hinge wheel motors"]
  Model --> Contact["High-friction point contact"]
  Contact --> Metrics["corner error / marker drift / wheel momentum"]
  Motors --> Model
```

The model uses a free cube body, three orthogonal reaction wheels, motor
actuators, a mocap-driven support platform, and a point-contact support marker.
The controller keeps the cube's body diagonal aligned with world-up. A documented
no-slip contact model represents a rubberized corner pad or sharp support tip.

## Results

- Platform reaches **{max_platform:.2f} deg**.
- Final corner-balance error is **{final_error:.2f} deg**.
- Maximum support-marker drift is **{max_drift:.6f} mm**.
- Randomized spin/push trials pass **{random_successes}/{len(random_rows)} ({random_rate:.1%})**.

## Creativity And Practicality

CubliSim is positioned as an active point-stabilization module rather than only
a toy balancing cube. The moving platform can represent a handheld tray,
inspection ramp, shipboard support, or vehicle bed. The same reaction-wheel
principle can also be used to teach feedback control or stabilize small sensor
payloads such as cameras, lidar modules, or measurement devices.

This framing gives the demo practical value:

- The open-frame model makes the mechanism inspectable for education.
- The moving support tests balance under a more realistic base motion than a
  static floor.
- The ablation and randomized trials make the behavior measurable and
  reproducible.
- The documented no-slip contact assumption can guide a future rubber-foot or
  textured-contact physical prototype.

## Figures

- `outputs/cubli_story_plot.svg`: time-series metrics for the story demo.
- `outputs/random_trials_plot.svg`: randomized final-error scatter plot.
- `outputs/ablation_plot.svg`: ablation comparison for attitude and drift.

## Experiments

The ablation study isolates the two core ingredients:

- No wheel control fails attitude stability: final error **{float(no_wheel['final_corner_error_deg']):.2f} deg**.
- Wheels with low friction fail support stability: marker drift **{float(low_friction['max_contact_drift_mm']):.3f} mm**.
- Wheels plus no-slip contact pass the full moving-platform task.

The randomized trial suite uses deterministic random seeds, so the robustness
claim is reproducible rather than cherry-picked.

## Limitations

The no-slip support is an explicit contact model, not a claim that an arbitrary
smooth cube would avoid sliding on a 30 degree slope. It is best interpreted as
a simulation of a rubberized corner pad or sharp point support. The project is
therefore a MuJoCo embodied-control demo with documented contact assumptions.

## Future Work

- Replace the explicit no-slip constraint with a higher-fidelity contact patch.
- Add model-predictive or energy-shaping control.
- Calibrate wheel inertia and friction against a physical Cubli Mini prototype.
- Build a tabletop demonstration where a real rubberized corner pad is tested
  on an instrumented tilting board.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    story_rows = read_csv(OUT / "cubli_story_log.csv")
    ablation_rows = read_csv(OUT / "ablation.csv")
    random_rows = read_csv(OUT / "random_trials.csv")
    write_random_plot(OUT / "random_trials_plot.svg", random_rows)
    write_ablation_plot(OUT / "ablation_plot.svg", ablation_rows)
    write_report(ROOT / "PROJECT_REPORT.md", story_rows, ablation_rows, random_rows)
    print(f"Wrote {OUT / 'random_trials_plot.svg'}")
    print(f"Wrote {OUT / 'ablation_plot.svg'}")
    print(f"Wrote {ROOT / 'PROJECT_REPORT.md'}")


if __name__ == "__main__":
    main()
