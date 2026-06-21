# Sim-to-real mapping

Astralabe is a **simulation** submission. We have **not** run it on physical hardware, and
we do not report any hardware numbers we did not measure. This document maps each simulated
quantity to the real sensor/actuator it stands in for, so the closed loops transfer without
relying on teleportation or scripted joints.

The compiled model is exported to **`results/astralabe_hand.xml`** (MJCF) — a tangible asset
you can inspect or load on any MuJoCo-compatible stack (`python run.py --export-model`).

## Channel mapping

| Simulated quantity             | Source in sim                                               | Real-hardware equivalent                                               |
| ------------------------------ | ----------------------------------------------------------- | ---------------------------------------------------------------------- |
| Fingertip contact force        | `mujoco.mj_contactForce()` on the fingertip↔object contacts | Fingertip force/tactile sensor (FSR, load cell, or BioTac-class array) |
| Dial angle                     | `qpos` of the un-actuated dial hinge                        | Rotary encoder / potentiometer on the real dial shaft                  |
| Dial contact force             | `mj_contactForce()` on the dial                             | Same fingertip tactile sensor, read while turning                      |
| Finger command (`action_flex`) | position-servo target on each finger hinge                  | Tendon/servo position setpoint per joint                               |

## What transfers directly

- **Both control primitives are closed-loop on the channels above**, not on time. A real
  tactile-force loop and a real encoder loop replace the sim reads 1:1 — the controller logic
  (`astralabe/control.py`) is unchanged.
- **No task DOF is actuated.** On hardware the dial is a passive part turned only by finger
  friction, exactly as in sim — the stall proof (`run.py --audit`) holds physically.
- **Robustness is already shown across randomized friction/mass** (`run.py --robustness`),
  which is the parameter set most likely to differ on a real rig.

## What would need real calibration (not claimed here)

- Actuator latency, backlash, and tendon compliance (we model ideal position servos).
- Tactile-sensor noise/bias model — we _demonstrate graceful degradation under injected
  Gaussian noise_ (audit check 6) but the real noise spectrum must be measured on the device.
- Contact stiffness (`solref`/`solimp`) would be tuned to the real materials.

We deliberately do not invent latency or noise figures. The honest claim is: the control
**structure** is hardware-ready and the **MJCF asset** is provided; physical calibration is
future work.
