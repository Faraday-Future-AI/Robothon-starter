from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def fmt_float(value: str, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def build_submission() -> str:
    story_rows = read_csv(OUT / "cubli_story_log.csv")
    ablation_rows = read_csv(OUT / "ablation.csv")
    random_rows = read_csv(OUT / "random_trials.csv")

    max_platform = max(float(row["platform_deg"]) for row in story_rows)
    max_error = max(float(row["error_deg"]) for row in story_rows)
    final_error = float(story_rows[-1]["error_deg"])
    max_drift = max(float(row["contact_drift_mm"]) for row in story_rows)
    max_momentum = max(float(row["wheel_momentum"]) for row in story_rows)
    random_successes = sum(row["success"].lower() == "true" for row in random_rows)
    random_rate = random_successes / len(random_rows)

    ablation_lines = []
    for row in ablation_rows:
        ablation_lines.append(
            f"| {row['case']} | {row['controller']} | {row['contact_model']} | "
            f"{fmt_float(row['final_corner_error_deg'])} deg | "
            f"{fmt_float(row['max_contact_drift_mm'], 3)} mm | "
            f"{fmt_float(row['downslope_travel_m'])} m | {row['success']} |"
        )

    return f"""# CubliSim Submission Brief

## One-Sentence Pitch

CubliSim is a MuJoCo embodied-control demo where a reaction-wheel cube rejects
visible spin and push disturbances, maintains single-corner balance as its
support platform tilts to 30 degrees, and keeps balance while the platform
lowers back to flat.

## What To Run

```powershell
.\\.venv\\Scripts\\python.exe run_demo.py
```

Generate all judging artifacts:

```powershell
.\\.venv\\Scripts\\python.exe run_all.py
```

## Judging Artifacts

- `outputs/cubli_story.mp4`: rendered demo video
- `outputs/cubli_no_slide_demo.mp4`: fixed-camera no-slide proof video
- `outputs/cubli_thumbnail.png`: submission thumbnail with metric HUD
- `outputs/cubli_story_plot.svg`: metrics over time
- `outputs/cubli_story_log.csv`: raw reproducibility log
- `outputs/ablation.md`: module-contribution study
- `outputs/random_trials.md`: deterministic randomized robustness trials
- `outputs/random_trials_plot.svg`: randomized robustness plot
- `outputs/ablation_plot.svg`: visual ablation comparison
- `SUBMISSION.md`: this rubric-oriented judging brief
- `SCORECARD.md`: score estimate, evidence table, and known-risk note
- `PROJECT_REPORT.md`: formal project report with method, experiments, and limitations
- `APPLICATIONS.md`: creative and practical use-case framing

## Main Result

- Platform tilt: **{max_platform:.1f} deg**
- Max corner-alignment error: **{max_error:.2f} deg**
- Final corner-alignment error: **{final_error:.2f} deg**
- Max no-slip contact drift: **{max_drift:.3f} mm**
- Max reaction-wheel momentum proxy: **{max_momentum:.3f}**
- Random robustness: **{random_successes}/{len(random_rows)} ({random_rate:.1%})**

## Why It Works

The controller and contact model solve two different physical problems:

- **Reaction-wheel angular momentum** produces body torque, keeping the cube from
  falling away from its one-corner balance pose.
- **Recovery-phase wheel braking** dumps accumulated wheel momentum so the cube
  can stay balanced while the platform returns to flat.
- **High-friction point contact** models a rubberized corner pad that prevents
  sliding on the inclined platform. The support corner stays on the same yellow
  platform marker throughout the lift and recovery.

The interface reports `corner error`, `contact drift`, and `wheel momentum` so
the behavior is inspectable rather than just visual.

## Random Robustness

`random_trials.py` runs deterministic random spin/push disturbances. The latest
run succeeded in **{random_successes}/{len(random_rows)}** trials.

## Creative And Practical Value

The project is framed as an active point-stabilization module: a compact
reaction-wheel system that keeps a support point stable on a moving base. This
connects the demo to robotics education, moving-platform stabilization, and
small sensor-payload stabilization rather than only a standalone cube trick.

## Ablation Study

| Case | Controller | Contact model | Final error | Max drift | Travel | Success |
|---|---|---|---:|---:|---:|---|
{chr(10).join(ablation_lines)}

## Rubric Mapping

- **Runnability:** one-command viewer, one-command full artifact generation,
  reproducible CSV logs.
- **MuJoCo depth:** free body, hinge-mounted reaction wheels, motor actuators,
  moving mocap platform, contact/friction model, sensors, offscreen rendering.
- **Task design:** balance a Cubli-like robot on a single corner through spin
  and push disturbances, a 30 degree lift, and platform recovery back to flat.
- **Control:** reaction-wheel torque controller with explicit state feedback and
  measurable angular-momentum response.
- **Engineering quality:** modular controller/state/story scripts, smoke tests,
  random robustness trials, validation thresholds, ablation scripts, generated
  plots, report, and summary artifacts.
- **Creativity/practicality:** active point-stabilization framing, moving
  support benchmark, and documented paths toward a physical rubber-foot
  prototype.
- **Presentation:** open-frame Cubli model with visible wheels, boards, rubber
  contact pad, on-screen controls, metric HUD, and generated thumbnail.

## Known Modeling Assumption

No-slip corner contact is modeled explicitly to represent a high-friction rubber
pad or sharp support tip. In the final demo, the support corner remains on the
same yellow platform marker rather than sliding along the board. The ablation
study includes a low-friction variant to show why this contact assumption is
required for zero drift on a 30 degree incline.
"""


def main() -> None:
    OUT.mkdir(exist_ok=True)
    submission = build_submission()
    path = ROOT / "SUBMISSION.md"
    path.write_text(submission, encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
