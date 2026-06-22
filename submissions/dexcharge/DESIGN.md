# DexCharge Design

DexCharge combines three verified pieces of simulated robot evidence: a physically keyed EV connector/socket pair, a free-body tactile grasp task, and a hand-held insertion bridge.

## Robot And Object

The hand is a 20-DOF five-digit prismatic tactile prototype. It has five independently sensed fingertip pads, a palm support pad, a six-axis stage, and passive compliance between the stage and palm. The connector is a free body with mass and inertia; it is not welded or constrained to the hand.

The connector preserves the keyed nose, shoulder, key rail, and seating geometry from the fixture insertion system. The socket includes lead-ins, walls, the anti-rotation rib, seating stops, socket frame, entrance, and seat. Wrong-key insertion is rejected by permanent socket geometry, not by variant-only diagnostic blockers.

## Control

The grasp controller is deterministic and non-learned. It uses stage state, compliance state, fingertip touch, palm touch, wrist wrench, actuator force, and command history. It does not receive connector pose, hidden randomization, evaluator drift, success labels, or seed lookup.

The insertion bridge has two variants:

- Open-loop insertion baseline: uses the same grasp acquisition, handoff, preinsert trajectory, force limits, and success criteria, but follows the common nominal insertion path without tactile alignment correction.
- Tactile insertion controller: uses blind contact evidence from the four connector-nose touch sensors, wrist wrench, compliance history, and grip state to choose bounded correction hypotheses before sensor-gated axial insertion.

The recovery logic is deliberately bounded. It is a sensor-conditioned hypothesis library, not a learned policy and not a general coordinate optimizer.

## Evidence Pipeline

`run.sh evaluate` regenerates canonical evidence from submitted code:

- Phase 1 keyed-socket regression and wrong-key physical rejection
- Full 16-seed free-body grasp comparison
- 32-seed unseen free-body grasp holdout
- Nominal hand-held insertion comparison
- Eight-seed randomized hand-held insertion pilot
- Extreme-axis diagnostic stress result

Rollouts are written to raw JSONL first, reloaded, aggregated, written to CSV/JSON, and cross-checked. Release evidence is compacted into `evidence/`.

The demo uses the same episode runners with read-only render observers. MuJoCo frames are captured after physics steps from the authoritative seed-201 grasp/tug run and the paired seed-301 open-loop and tactile insertion runs; overlays and cards are added afterward without changing controller commands or simulator state.

## Physical Integrity

The validator checks:

- connector free joint
- connector-hand equality count is zero
- complete keyed-socket geometry and anti-rotation rib
- four connector-nose touch sensors
- no controller access to evaluator-only pose/error/success fields
- placeholder UUID remains unchanged for this release candidate
- video records match the authoritative seed-201 and seed-301 executions

## Known Limits

The hand-held insertion pilot is intentionally described as an eight-seed pilot. It is not a full insertion holdout suite. The extreme diagnostic axis stress result is 9/17. The pilot fails seed 307. The nominal common depth is about 33.2 mm, which is above the 32 mm success threshold but below the abandoned 35-36.5 mm engineering target. There is no latch, unplug test, or post-insertion proof load.
