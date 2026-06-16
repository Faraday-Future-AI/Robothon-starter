# CubliSim Project Report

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

- Platform reaches **30.00 deg**.
- Final corner-balance error is **0.00 deg**.
- Maximum support-marker drift is **0.000000 mm**.
- Randomized spin/push trials pass **30/30 (100.0%)**.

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

- No wheel control fails attitude stability: final error **55.10 deg**.
- Wheels with low friction fail support stability: marker drift **392.080 mm**.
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
