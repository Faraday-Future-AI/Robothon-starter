# RoboPlay Arcade - Judge Brief (one screen)

**Thesis.** Five tabletop physics games on ONE Franka Panda, each closing a loop on a DIFFERENT
measured observable - tilt, momentum/aim, rolling-friction aim, stack pose, contact force - and the
robot scores itself from the simulation. Remove the feedback and the result collapses. No other entry
demonstrates one control law across five distinct physics phenomena on one arm.

**Headline:** 94.0 / 100 over 50 trials (5 games x 10 seeds),
overall success 0.9. Pure CPU. Every number measured from `mj_step` /
`mj_contactForce` / sensors / body poses - nothing scripted or teleported.

## Per-game results (mean ± std over 10 seeds)
| Game | points | success | measured headline |
|------|--------|---------|-------------------|
| Domino Topple | 95.2 ± 9.6 | 0.80 | 8/10 clean cascades, mean 100% of the row toppled |
| Ten-Pin Bowling | 94.0 ± 9.2 | 1.00 | mean 9.4/10 pins, 6/10 strikes |
| Mini-Golf Putt | 91.8 ± 12.5 | 0.70 | 7/10 sunk, mean 22 mm from the cup |
| Block Stacking | 100.0 ± 0.0 | 1.00 | mean tower 4.0 tiles, grip 3.5 N (tactile) |
| Don't Crush It | 89.2 ± 1.2 | 1.00 | 10/10 handled intact, peak 2.2 N (< 3.0 N budget) |

## Closed-loop vs open-loop ablation (same seeds; per-seed open-loop trials in ablation.json)
| Game | feedback closed on | closed | open |
|------|--------------------|--------|------|
| Don't Crush It | contact force | intact 100%, 2.18 N | intact 0%, 3.67 N |
| Mini-Golf Putt | ball→cup aim | sink 70%, 22 mm | sink 40%, 28 mm |
| Block Stacking | visual-servo placement | tower 100% | tower 80% |
| Ten-Pin Bowling | pin-centroid aim | 9.4/10 pins | 8.2/10 pins |

(Domino Topple closes on measured tilt for consistent tipping; its cascade is robust by design, so it
carries no closed-vs-open gap - stated honestly rather than manufacturing one.)

## Force-control quality (the dexterity claim, honestly bounded by a ~2 N parallel jaw)
Stepped-setpoint grip-force tracking (tracking_plot.png): whole-schedule RMSE in the ~0.1 N band,
per-segment settle in tenths of a second. NOT a claim to out-precise a 16-DOF hand - this is regulation
quality on a parallel jaw, shown end-to-end.

## Robustness under domain randomization (robustness.json, 204 committed trials; dr_robustness.png)
Placement + mass/friction randomization: closed-loop crush-avoidance 100% (open-loop 0%) at +/-20 mm, degrading gracefully to 58% by +/-50 mm; force-sensor noise rejected up to sigma=1.0 N.
Plus a closed loop on stroke energy (stroke_calibration.png): commanded->achieved roll RMSE 20 mm.

## Honesty (audited; see manifest.json honesty_audit)
- Direct prop-state writes (qpos/xpos) in any game or in the arm during a task: **0** (props move only under mj_step).
- Vendored Panda XML byte-identical to mujoco_menagerie (sha256 in manifest.json).
- README headline + per-game + ablation numbers cross-checked against benchmark.json by validate_submission.py.

## Verify in 2 minutes
```bash
pip install -r requirements.txt
python validate_submission.py        # honesty + reproducibility self-audit
python -m pytest tests/               # force-control claims
python run.py --quick                 # 3-seed benchmark (full is `python run.py`)
```
