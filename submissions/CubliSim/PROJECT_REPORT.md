# CubliSim Rescue Sensor Node: Project Report

## Problem

Disaster-response and inspection sensors are often deployed on damaged,
inclined, or moving structures. A conventional tripod needs space and manual
leveling. CubliSim investigates whether a compact reaction-wheel node can dock
at one point and maintain an upright sensor axis through slope changes and
aftershocks.

## MuJoCo System

- open-frame Cubli body with three orthogonal reaction wheels;
- three hinge joints and torque motors;
- free root body and rigid-body dynamics;
- IMU frame-quaternion, gyro, and payload accelerometer sensors;
- mocap-driven wreckage platform with 0-30 degree motion;
- magnetic ball-joint dock implemented as an equality `connect` constraint;
- visible sensor payload, rescue beacon, hazard marker, and debris;
- offscreen rendering, CSV telemetry, JSON benchmark, and MP4 evidence.

The dock constrains only the support point. It does not constrain attitude. The
rescue controller does not overwrite `qpos` or `qvel`; reaction-wheel motor
torques must stabilize the payload orientation.

## Controller

The controller aligns the payload body diagonal with gravity using quaternion
orientation and gyro feedback. Wheel torque is bounded to the actuator range.
An internal 35 g trim weight places the combined center of mass close to the
support axis, avoiding continuous static wheel torque and long-horizon momentum
saturation.

## Mission

1. Deploy and acquire the communications beacon.
2. Lift the wreckage support from 0 to 30 degrees.
3. Reject repeated aftershock impulses.
4. Lower the support and upload telemetry without losing the link.

The video includes a passive baseline under the same platform and impulses.

## Evaluation

`rescue_benchmark.py` runs 36 deterministic rollouts: 18 closed-loop and 18
passive. The matrix combines 10/20/30 degree slopes, three impulse magnitudes,
and 0.75x/1.25x payload mass variants.

| Result | Closed loop | Passive |
|---|---:|---:|
| Success rate | 100% | 0% |
| Mean final pointing error | 0.07 deg | 66.90 deg |
| Worst final pointing error | 0.12 deg | 69.32 deg |
| Mean link uptime | 100.0% | 7.7% |
| Mean recovery time | 0.16 s | no recovery |

The rendered 32-second mission maintains 100% link uptime, stays below 2.93
degrees pointing error, and keeps the dock error below 2.73 mm.

## Evidence

- `outputs/cubli_rescue_mission.mp4`: active-vs-passive mission video;
- `outputs/cubli_rescue_mission.csv`: per-step mission telemetry;
- `outputs/rescue_benchmark.json`: machine-readable benchmark and thresholds;
- `outputs/rescue_benchmark.csv`: all 36 rollouts;
- `outputs/rescue_benchmark.svg`: baseline comparison plot;
- `JUDGE_BRIEF.md`: concise rubric mapping;
- `rubric_scorecard.json`: machine-readable evidence map.

## Limitations

- The magnetic dock is an ideal ball-joint constraint, not a finite-strength
  electromagnetic contact model.
- The payload axis is stabilized, but the project does not model radio propagation.
- Reaction wheels have finite momentum capacity; payload trim is required for
  long-duration operation.
- The disaster environment is illustrative rather than a scanned real site.

## Next Steps

- measured magnetic breakaway force and dock compliance;
- wheel-speed-aware dock braking for momentum unloading;
- camera image-stability metric and occlusion-aware pointing;
- hardware-in-the-loop calibration with a physical Cubli Mini;
- automatic deployment planning across multiple candidate docking surfaces.
