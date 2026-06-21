# Judge Brief: CubliSim Rescue Sensor Node

## One-Sentence Pitch

A reaction-wheel Cubli magnetically docks to unstable disaster wreckage and
keeps a camera/sensor axis online through 30 degree slopes and aftershocks.

## Watch First

`outputs/cubli_rescue_mission.mp4` (32 seconds)

The main view is the closed-loop node. The red inset is a passive node under
the same dock, slope, and impulses. Live HUD values show sensor pointing error,
dock error, payload shock, link state, uptime, and wheel momentum.

## Run First

```bash
python rescue_smoke.py
python rescue_benchmark.py
python validate_submission.py
```

## Result

- 18/18 closed-loop missions pass; 0/18 passive missions pass.
- Mean final pointing error improves from 66.90 degrees to 0.07 degrees.
- Mean data-link uptime improves from 7.7% to 100.0%.
- Mean recovery after the second aftershock is 0.16 seconds.

## Why It Is More Than A Balancing Demo

- explicit disaster-response sensor mission;
- magnetic ball-joint docking interface with attitude left free;
- IMU, gyro, and payload accelerometer feedback;
- payload-mass, slope, and aftershock test matrix;
- active-vs-passive ablation using identical conditions;
- machine-readable benchmark, per-step telemetry, video, and validator.

## Physics Integrity

The rescue mission does not assign cube position or orientation during the
simulation. MuJoCo solves the magnetic `connect` constraint, contacts, wheel
joints, actuator torques, and free-body attitude dynamics. The dock is idealized
and its finite breakaway force is listed as a limitation.
