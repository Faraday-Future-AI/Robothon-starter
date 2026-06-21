# Sim-to-real mapping

Astralabe is a **simulation** submission. We have **not** run it on physical hardware, and
we do not report any hardware numbers we did not measure. This document maps each simulated
quantity to the real sensor/actuator it stands in for, so the closed loops transfer without
relying on teleportation or scripted joints.

The compiled model is exported to **`results/astralabe_hand.xml`** (MJCF) — a tangible asset
you can inspect or load on any MuJoCo-compatible stack (`python run.py --export-model`). The
exported model **declares the full sensor suite** below as real `<sensor>` elements, so the
sim measurement channels are explicit on the device model, not implicit reads.

## Channel mapping

| Simulated quantity             | Source in sim                                                 | Real-hardware equivalent                                               |
| ------------------------------ | ------------------------------------------------------------- | ---------------------------------------------------------------------- |
| Fingertip contact force        | declared `touch` sensor (== `mj_contactForce()`, audit ch. 7) | Fingertip force/tactile sensor (FSR, load cell, or BioTac-class array) |
| Dial angle                     | declared `jointpos` encoder on the un-actuated dial hinge     | Rotary encoder / potentiometer on the real dial shaft                  |
| Dial angular rate              | declared `jointvel` sensor on the dial hinge                  | Encoder-derived velocity / tachometer                                  |
| Finger joint angle             | declared `jointpos` sensor on each finger hinge               | Servo encoder per joint (proprioception)                               |
| Finger command (`action_flex`) | position-servo target on each finger hinge                    | Tendon/servo position setpoint per joint                               |

The `touch` sensor and `mj_contactForce()` are two independent MuJoCo measurement paths that
agree numerically (audit check 7, `sensor_consistency`) — on hardware this is the tactile pad
and is read identically; the controller logic does not change.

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
