# DexCharge

DexCharge is a self-contained MuJoCo benchmark in which a 20-DOF five-digit prismatic tactile prototype picks up a free EV charging connector, survives a continuous 4 N axial tug, transports the connector to a physically keyed socket, and uses blind touch and wrist feedback for hand-held insertion.

Primary result: the tactile free-body grasp succeeds on 16/16 paired randomized seeds, while the hand-held insertion pilot succeeds on 7/8 paired randomized seeds versus 3/8 for the fair open-loop insertion baseline. The pilot contains four tactile-only paired wins, zero drops, zero grip-force violations, and zero insertion-force violations.

## Run

From the repository root:

```bash
bash submissions/dexcharge/run.sh setup
bash submissions/dexcharge/run.sh quick
bash submissions/dexcharge/run.sh evaluate
bash submissions/dexcharge/run.sh demo
bash submissions/dexcharge/run.sh validate
```

`all` runs setup, evaluation, demo generation, and validation:

```bash
bash submissions/dexcharge/run.sh all
```

The canonical evidence is written under `submissions/dexcharge/evidence/`. The video is `submissions/dexcharge/media/demo.mp4`, with keyframes in `submissions/dexcharge/media/keyframes.png`. The task portions of the demo are actual MuJoCo-rendered episode footage from the authoritative seed-201 grasp and seed-301 insertion executions, with graphical title and metric cards.

## What It Does

- Grasp: a free connector rests in a cradle and is acquired by five independently sensed digits plus an open palm support surface.
- Load test: the acquired connector survives one continuous 4 N tug without welds, equality constraints, hidden joints, magnets, or runtime object-pose writes.
- Transport: the hand carries the same free connector to a keyed socket.
- Insertion: an open-loop controller follows the common nominal trajectory; the tactile controller adds blind bounded corrections from fingertip touch, palm touch, four genuine connector-nose touch sensors, wrist wrench, and compliance history.
- Integrity: the wrong-key connector is physically rejected by the permanent anti-rotation rib in the keyed socket.

## Measured Results

Free-body grasp:

- Fair fixed baseline: 13/16
- No-tactile-adaptation ablation: 11/16
- Adaptive tactile controller: 16/16
- Continuous 4 N tug survival: 16/16
- Unseen-seed holdout: 31/32
- Drops and hard-force violations: 0

Hand-held insertion:

- Nominal open-loop: 3/3
- Nominal tactile: 3/3
- Randomized pilot open-loop: 3/8
- Randomized pilot tactile: 7/8
- Tactile-only paired wins: 4
- Failed tactile pilot seed: 307
- Drops, grip-force violations, insertion-force violations: 0
- Worst successful insertion force: 7.8784746 N
- Worst successful lateral error: 2.2575 mm
- Worst successful roll/pitch/yaw errors: 2.24997875 / 1.81803296 / 1.51547128 degrees
- Minimum successful seated hold: 0.282 s

## Limitations

- The extreme diagnostic axis stress result is 9/17, not 17/17.
- Controller-side seat confidence is not calibrated across every failed extreme-axis diagnostic.
- The hand-held insertion evidence is an eight-seed randomized pilot, not a full insertion holdout suite.
- Tactile pilot seed 307 fails.
- Recovery uses a bounded sensor-conditioned hypothesis library, not learned control and not a general coordinate optimizer.
- The hand is a 20-DOF five-digit prismatic tactile prototype, not an anatomical hinge hand.
- There is no latch, physical latch completion, unplug test, or post-insertion proof load.
- The nominal common physical depth is approximately 33.2 mm, above the 32 mm success threshold and below the abandoned 35-36.5 mm engineering target.

See `evidence/limitations.json` for the machine-readable limitation record.
