# Sim-to-real mapping

DUET is a **simulation** submission. We have **not** run it on physical hardware and report no
hardware numbers we did not measure. This maps each simulated quantity to its real equivalent so
the cooperative loops transfer without scripting or teleportation. The compiled model is exported
to **`results/duet_bench.xml`** (MJCF) via `python run.py --export-model`.

| Simulated quantity     | Source in sim                                | Real-hardware equivalent                             |
| ---------------------- | -------------------------------------------- | ---------------------------------------------------- |
| Each robot's pad force | `mj_contactForce()` on that pad↔beam contact | fingertip/end-effector force sensor (load cell, FSR) |
| Shared beam angle      | beam hinge `qpos` (un-actuated)              | rotary encoder on the shared object                  |
| Robot command          | shoulder position-servo target               | joint position setpoint per arm                      |

## What transfers directly

- Both robots run **closed-loop on the channels above**, not on time. Two real force-sensing arms
  replace the two sim arms 1:1; the cooperative coordinator (share + handoff) is unchanged.
- The shared object carries **no actuator** — on hardware it is a passive shared load moved only by
  the two robots' contact forces, exactly as in sim.
- **Robustness is shown across randomized spring/mass/friction** (`run.py --robustness`).

## What needs real calibration (not claimed here)

- Per-arm actuator latency / compliance and force-sensor noise (we model ideal servos).
- Contact stiffness (`solref`/`solimp`) tuned to the real materials.

We do not invent latency or noise figures. The control **structure** is hardware-ready and the
**MJCF asset** is provided; physical calibration is future work.
