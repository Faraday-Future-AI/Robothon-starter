# DexCharge Judge Brief

DexCharge is a self-contained MuJoCo benchmark in which a 20-DOF five-digit prismatic tactile prototype picks up a free EV charging connector, survives a 4 N load test, transports it to a physically keyed socket, and uses blind touch and wrist feedback to complete hand-held insertion.

The connector is a genuine free body throughout the task. There is no connector-hand weld, equality constraint, hidden joint, magnet, adhesive, or runtime object teleport. The keyed socket includes the permanent anti-rotation rib, seating stops, and physical wrong-key rejection. The bridge model also contains four genuine connector-nose touch sensors.

Measured release claims:

- Free-body grasp adaptive tactile: 16/16
- Fair fixed grasp baseline: 13/16
- No-tactile-adaptation ablation: 11/16
- Free-body grasp holdout: 31/32 with zero drops
- Continuous 4 N tug survival: 16/16
- Nominal hand-held insertion: open-loop 3/3 and tactile 3/3
- Randomized hand-held insertion pilot: tactile 7/8 versus open-loop 3/8
- Tactile-only paired insertion wins: 4
- Baseline-only insertion wins: 0
- Drops, grip-force violations, and insertion-force violations: 0
- Deterministic replay and raw/CSV/metrics cross-file audit: PASS

The release video uses actual MuJoCo-rendered task footage. It shows the seed-201 free-body grasp and tug, then seed 301 insertion with the same hidden physics for both attempts. In that seed-301 case the open-loop insertion fails on lateral alignment, while the tactile controller succeeds with a physical insertion depth of about 40.19 mm, a 0.322 s seated hold, and about 2.444 N peak connector/socket force.

Limitations are part of the submission evidence. The extreme diagnostic axis stress result is 9/17, tactile pilot seed 307 fails, and the randomized insertion evidence is an eight-seed pilot rather than a full insertion holdout. The controller is deterministic and uses a bounded sensor-conditioned hypothesis library; it is not a learned policy and not a general coordinate optimizer. The hand is a 20-DOF five-digit prismatic tactile prototype, not an anatomical hinge hand. There is no latch, unplug test, or post-insertion proof load.

Run `bash submissions/dexcharge/run.sh all` to regenerate canonical evidence, video, and validation.
