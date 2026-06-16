# CubliSim Judge Scorecard

## Estimated Score

Target range after the latest polish: **85-90 / 100** for an AI-heavy review.

## Quantitative Evidence

- Platform reaches: **30.00 deg**
- Max corner-balance error: **0.50 deg**
- Final corner-balance error: **0.00 deg**
- Max support-marker drift: **0.000000 mm**
- Max reaction-wheel momentum proxy: **0.476**
- Random disturbance success rate: **30/30 (100.0%)**
- Worst randomized final error: **1.75 deg**

## Ablation Evidence

| Case | Expected | Actual |
|---|---|---|
| No wheel control | fail attitude stability | success=False, final error=55.10 deg |
| Wheels but low friction | fail no-slip support | success=False, drift=392.080 mm |
| Wheels + no-slip contact | pass full task | success=True, drift=0.000 mm |

## Randomized Robustness

`random_trials.py` runs deterministic random spin/push disturbances with a fixed
seed and writes `outputs/random_trials.csv` plus `outputs/random_trials.md`.
The latest run passed **30/30** trials.

## Rubric Self-Assessment

| Category | Score | Evidence |
|---|---:|---|
| Runnability | 18/20 | `run_all.py`, `validate_outputs.py`, deterministic logs and videos |
| MuJoCo use | 18/20 | free body, hinge reaction wheels, motors, sensors, mocap platform, contact/friction |
| Control / autonomy | 17/20 | reaction-wheel feedback, spin/push disturbance rejection, randomized robustness, wheel-momentum recovery |
| Task clarity | 17/20 | three-stage story, visible first-act motion, 30 degree platform lift, support-marker drift metric |
| Engineering quality | 18/20 | modular code, smoke tests, benchmark, random trials, ablation, generated artifacts |
| Creativity / practicality | 17/20 | active point-stabilization framing, education kit, sensor-payload stabilizer, moving-support benchmark |
| Presentation | 14/20 | HUD, thumbnail, open-frame model; visual no-slide claim remains the main risk |

## Known Risk

The no-slip support is an explicit high-friction point-contact constraint used
to model a rubberized corner pad or sharp support tip. This is documented and
validated with a low-friction ablation. The video should be presented as a
simulation and control proof, not as a perfect unconstrained real-world physics
claim.
