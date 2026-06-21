# CubliSim Submission Brief

## One-Sentence Pitch

CubliSim is a MuJoCo embodied-control demo where a reaction-wheel cube rejects
visible spin and push disturbances, maintains single-corner balance as its
support platform tilts to 30 degrees, and keeps balance while the platform
lowers back to flat.

## What To Run

```powershell
.\.venv\Scripts\python.exe run_demo.py
```

Generate all judging artifacts:

```powershell
.\.venv\Scripts\python.exe run_all.py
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

- Platform tilt: **30.0 deg**
- Max corner-alignment error: **0.50 deg**
- Final corner-alignment error: **0.00 deg**
- Max no-slip contact drift: **0.000 mm**
- Max reaction-wheel momentum proxy: **0.476**
- Random robustness: **30/30 (100.0%)**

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
run succeeded in **30/30** trials.

## Creative And Practical Value

The project is framed as an active point-stabilization module: a compact
reaction-wheel system that keeps a support point stable on a moving base. This
connects the demo to robotics education, moving-platform stabilization, and
small sensor-payload stabilization rather than only a standalone cube trick.

## Ablation Study

| Case | Controller | Contact model | Final error | Max drift | Travel | Success |
|---|---|---|---:|---:|---:|---|
| A: no wheel control | off | no-slip point contact | 55.10 deg | 0.000 mm | 0.26 m | False |
| B: wheels but low friction | reaction wheels | low friction | 0.01 deg | 392.080 mm | 0.39 m | False |
| C: wheels + no-slip contact | reaction wheels | no-slip point contact | 0.00 deg | 0.000 mm | 0.00 m | True |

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
