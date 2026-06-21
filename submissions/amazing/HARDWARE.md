# Sim-to-real mapping

AMAZING is a **simulation** submission. We have **not** run it on physical hardware and report no
hardware numbers we did not measure. This maps each simulated quantity to its real equivalent so
the closed loops transfer without scripting. The compiled model is exported to
**`results/amazing_bench.xml`** (MJCF) via `python run.py --export-model`.

| Simulated quantity                        | Source in sim                          | Real-hardware equivalent               |
| ----------------------------------------- | -------------------------------------- | -------------------------------------- |
| Peg contact force                         | `mujoco.mj_contactForce()` peg↔control | end-effector force/contact sensor      |
| Control state (button depth / slider pos) | control joint `qpos`                   | switch/encoder on the panel            |
| Tip position                              | tip-site world position                | forward kinematics from joint encoders |
| Arm command                               | joint position setpoint                | servo position setpoint per joint      |

## What transfers directly

- The arm runs **closed-loop on the channels above**, not on time. A real 3-DOF arm with joint
  encoders + a fingertip force sensor replaces the sim 1:1; the IK + minimum-jerk + operate logic
  (`amazing/control.py`) is unchanged.
- The console controls carry **no actuator** — on hardware they are a passive panel moved only by
  the arm, exactly as in sim. The same teleop command stream drives both.
- **Robustness is shown across randomized button-spring / friction** (`run.py --robustness`).

## What needs real calibration (not claimed here)

- Joint encoder/servo latency and backlash (we model ideal position servos).
- Force-sensor noise/bias and contact stiffness (`solref`/`solimp`) tuned to the real panel.

We do not invent latency or noise figures. The control structure is hardware-ready and the MJCF
asset is provided; physical calibration is future work.
