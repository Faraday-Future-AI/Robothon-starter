# Rescue Sensor Mission Benchmark

The Cubli is a magnetically docked disaster-response sensor node. The magnetic
ball joint fixes one support point while leaving attitude free; reaction wheels
must keep the cyan sensor payload upright during slope changes and aftershocks.

| Controller | Success | Mean final error | Worst final error | Link uptime | Mean recovery |
|---|---:|---:|---:|---:|---:|
| Closed loop | 18/18 (100.0%) | 0.07 deg | 0.12 deg | 100.0% | 0.16 s |
| Passive baseline | 0/18 (0.0%) | 66.90 deg | 69.32 deg | 7.7% | n/a |

The matrix covers 10/20/30 degree wreckage slopes, two aftershocks per trial,
three impulse levels, and 0.75x/1.25x sensor-payload mass variants. All trials
are deterministic and machine-readable in `rescue_benchmark.json`.
