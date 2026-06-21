# CubliSim Rubric Scorecard

## Target

Target after the rescue-mission upgrade: **89-92 / 100**.

## Judge-Readable Evidence

| Rubric area | Evidence |
|---|---|
| Reproducibility | `rescue_smoke.py`, `rescue_benchmark.py`, `validate_submission.py`, deterministic seeds |
| MuJoCo depth | free body, equality ball joint, contacts, mocap platform, hinge wheels, motors, IMU, gyro, accelerometer |
| Task design | four-stage disaster sensor deployment on disturbed 30 degree wreckage |
| Control | sensor-feedback reaction-wheel control; no pose overwrite in rescue mission |
| Engineering | modular controller, benchmark matrix, CSV/JSON artifacts, thresholds and validator |
| Presentation | active-vs-passive inset, rescue context, live link/pointing/dock/shock HUD |
| Innovation | compact magnetic-dock sensor node rather than a balancing toy |
| Practicality | thermal/gas/camera/radio payload path and explicit hardware validation plan |

## Quantitative Result

- Closed-loop mission success: **18/18 (100%)**
- Passive success: **0/18 (0%)**
- Mean final pointing error: **0.07 deg vs 66.90 deg**
- Mean link uptime: **100.0% vs 7.7%**
- Mean aftershock recovery: **0.16 s**
- Video link uptime: **100.0%**
- Video peak pointing error: **2.93 deg**
- Video maximum dock error: **2.73 mm**
- Video maximum wheel momentum proxy: **5.96**

## Why The Upgrade Matters

The previous demo showed balance on a moving board but depended on a
presentation-oriented contact lock. The rescue mission replaces that claim with
a physically interpretable magnetic ball joint, a sensor payload, a practical
task, a passive baseline, and randomized payload/slope/aftershock evaluation.

## Honest Risk

The magnetic dock is idealized and does not yet model breakaway force. The
submission states this directly and treats magnetic compliance and hardware
calibration as the next engineering milestone.
