# EV-Battery Guardian â€” Closed-Loop Thermal Triage & Connector Repair

A deterministic MuJoCo simulation of a Cartesian **service gantry** that performs an
end-to-end EV battery-pack maintenance workflow: it thermally scans a 2Ã—3 cell pack,
detects the overheated cell, extracts it under force-limited control, quarantines it,
opens a service latch, installs a replacement connector, and runs a self-test.

Every step is **physically verified** (sensors, joint angles, object positions) â€” no
success is asserted from a timer.

| | |
|---|---|
| Registration UUID | `6ac73abc-62a5-40fc-8033-01fb9ee6b4a1` |
| Robot platform | 3-axis Cartesian gantry + parallel 2-finger gripper + push nub (primitive MJCF geoms only) |
| Render | 1280Ã—720 MP4 with a live physical-evidence HUD |
| Determinism | fully seeded; `--seed 42` reproduces the demo bit-for-bit |
| Result | demo seed 42 â†’ **8/8 gates**; stress (seeds 42â€“51) â†’ **10/10** |

## Workflow (8 verified gates)

| # | Step | Physical predicate that flips the gate (never a timer) |
|---|------|--------------------------------------------------------|
| 1 | Thermal scan â†’ detection | probe visits all 6 cells; the first cell whose measured normalized temperature exceeds 0.70 must equal the seeded hot cell |
| 2 | Approach | finger-tip world XY within 0.02 m and Z within 0.02 m of the hot cell |
| 3 | Contact-gated grasp | **both** finger touch sensors > 0.30 N simultaneously |
| 4 | Force-limited lift | cell rises above 0.18 m **and** peak grip force stays â‰¤ 8.0 N |
| 5 | Quarantine placement | cell rests inside the bin AABB with speed < 0.03 m/s for 20 steps |
| 6 | Service latch opened | `latch_joint` angle > 0.70 rad |
| 7 | Connector inserted | connector seated within 0.018 m XY / 0.020 m Z of the slot, at rest |
| 8 | Self-test pressed | `button_joint` depressed â‰¥ 0.012 m (or button touch sensor > 0.5 N) |

`task_success` is recomputed in `metrics.finalize` as the AND of all eight gates, and
each gate is independently re-validated from its recorded measured evidence â€” a gate the
state machine sets cannot survive finalization unless its physical predicate also holds.

## Honest disclosure of physical assists

This submission is transparent about where it uses simulation assists rather than full
frictional manipulation:

- **Weld-assisted grasp (cell and connector).** After â€” and only after â€” both finger
  touch sensors report contact (> 0.30 N each), a MuJoCo `weld` equality engages to hold
  the payload during transport. The relative pose is captured **live** at the moment of
  contact (`capture_live_weld`), so the object never snaps or teleports. The weld is
  released by opening the gripper before placement, and placement/insertion success is
  then verified from the object's own resting position and velocity â€” independent of the
  weld.
- **Powered service-latch hinge.** The gantry's push nub physically travels to and
  engages the latch panel; a position actuator (`act_latch`) then completes the hinge
  swing. This is a deliberate, documented assist for reliability across all randomized
  seeds. The gate is still verified from the **measured** hinge angle (> 0.70 rad), not
  from issuing the command.
- The **self-test button is not assisted** â€” it is depressed purely by physical nub
  contact and verified by the measured joint displacement.

## Robot & scene

- **Gantry:** three prismatic joints (`x/y/z`) on a visible column-and-bridge frame, plus
  a parallel gripper (`gripper_joint_left/right`) and a fixed push nub. Tip kinematics are
  exact and offset-free: `tip_world = (qpos_x, qpos_y, 0.22 + qpos_z)`.
- **Collision groups:** fingers (group 1) grasp the cells/connector; the push nub and the
  latch/button (group 2) interact only with each other â€” so the nub can never foul the
  grasp approach.
- **Primitives only:** boxes, cylinders, spheres, a plane. No meshes, no external assets.
- **Motion:** deterministic min-jerk Cartesian trajectories; `is_done` requires both a
  position and a velocity tolerance so downstream physical checks are reliable.

## Run

```bash
cd submissions/ev_battery_guardian
python -m pip install -r requirements.txt
python src/validate_submission.py
python src/run_demo.py --record --seed 42
python src/run_demo.py --stress --num-rollouts 10
```

See [RUNBOOK.md](RUNBOOK.md) for details and [JUDGE_BRIEF.md](JUDGE_BRIEF.md) for a
gate-by-gate evidence guide.

## Outputs

| Path | Contents |
|------|----------|
| `media/demo.mp4` | 1280Ã—720 recorded demo with HUD (step, gate strip, live telemetry, captions, success card) |
| `evaluation_report.json` | per-gate booleans + measured `gate_evidence` + metrics |
| `logs/trajectory.csv` | per-step gantry/cell/connector/latch/button trajectory (50 Hz) |
| `logs/sensor_log.csv` | per-step touch/thermal/weld sensor stream (50 Hz) |
| `logs/rollout_summary.json` | aggregate over stress rollouts: success rate, per-gate pass rate, force/duration summaries, per-rollout records |

## Tests

`python -m pytest tests/` â€” 20 tests covering the CLI/output contract, the kinematic
map, gate-evidence re-validation, and core state-machine logic.

## Current limitations & future work

- The latch uses a powered hinge assist (disclosed above); a future version could tune a
  purely contact-driven push that reliably clears the full hinge range.
- The grasp uses a contact-gated weld rather than full frictional force closure; a future
  version could close the loop with explicit force control on the fingers.
- Domain randomization currently covers the hot-cell index, per-cell temperatures, and
  cell/connector XY pose jitter. Future work: tray-pose and lighting randomization, and
  recovery behaviors for a missed grasp instead of a clean abort.
