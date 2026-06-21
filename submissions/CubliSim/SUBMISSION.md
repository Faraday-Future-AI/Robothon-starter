# CubliSim Rescue Sensor Node: Submission Brief

## Pitch

CubliSim turns a balancing cube into a rapid-deploy disaster sensor: it
magnetically docks to tilted wreckage and uses three reaction wheels to keep a
camera or telemetry payload upright through slope changes and aftershocks.

## Primary Commands

```bash
python run_rescue_demo.py
python rescue_benchmark.py
python record_rescue_mission.py
python validate_submission.py
```

## Primary Evidence

- `outputs/cubli_rescue_mission.mp4`: 32-second active-vs-passive mission;
- `outputs/cubli_rescue_mission.csv`: per-step telemetry;
- `outputs/rescue_benchmark.json`: 36 deterministic rollouts;
- `outputs/rescue_benchmark.svg`: closed-loop versus passive comparison;
- `JUDGE_BRIEF.md`: concise evaluation route;
- `rubric_scorecard.json`: machine-readable rubric evidence.

## Verified Results

| Metric | Closed loop | Passive baseline |
|---|---:|---:|
| Success | 18/18 | 0/18 |
| Mean final pointing error | 0.07 deg | 66.90 deg |
| Worst final pointing error | 0.12 deg | 69.32 deg |
| Mean link uptime | 100.0% | 7.7% |
| Mean recovery | 0.16 s | no recovery |

## Technical Contribution

- MuJoCo magnetic ball-joint equality constraint fixes the support point while
  leaving attitude free;
- IMU, gyro, and accelerometer sensing;
- three hinge-mounted reaction wheels with bounded motor torque;
- payload trim for long-horizon momentum management;
- randomized slope, payload-mass, and aftershock evaluation;
- active-vs-passive visual and numerical ablation;
- interactive keyboard operation and one-command artifact validation.

## Modeling Boundary

The dock is an idealized magnetic ball joint. It does not model finite magnetic
breakaway force. The rescue mission does not overwrite cube pose during control;
MuJoCo solves the dock constraint and rigid-body attitude dynamics.
