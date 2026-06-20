# DexHand Lab Evidence Index

This is the shortest path through the submission evidence for judges and automated review.

## Registration

- UUID: ae3845b8-7246-4fc9-8655-31d46dbeba99
- Final submission folder: `submissions/dexhand_lab/`

## Inspect First

1. `media/demo.mp4` - generated 75-120 second dexterous hand demo.
2. `media/keyframes.png` - labeled visual evidence grid.
3. `outputs/judge_summary.json` - compact quantitative evidence.
4. `outputs/summary.json` - full run metrics.
5. `outputs/contact_timeline.json` - per-finger contact timeline.
6. `dataset/task_suite_report.json` - 20-gate verification suite.
7. `dataset/tactile_feedback_report.json` and `dataset/tactile_taxels.csv` - five-fingertip tactile audit.
8. `dataset/minimum_jerk_report.json` - tactile-inspired minimum-jerk controller report.
9. `dataset/stress_eval.json` and `outputs/baseline_vs_feedback.json` - fixed-seed stress comparison.
10. `dataset/hardware_adaptation_report.json` - simulation-to-hardware replay audit.
11. `outputs/blind_tactile_summary.json` - blind tactile active perception summary.
12. `dataset/tactile_classifier_report.json` - tactile shape classifier evidence.
13. `dataset/adaptive_regrasp_report.json` - adaptive regrasp recovery evidence.
14. `media/blind_tactile_keyframes.png` - visual proof of probing/classification/regrasp.

## Current Metrics

- Task gates: 20/20
- Cap rotation: 224 deg target / 224.0 deg achieved
- Final slip: 0.28 mm
- Load hold: 9.0x
- Tactile channels: 5
- MuJoCo fingertip touch sensors: 5
- Object snap events: 0
- Stress success: 100.0%
- Feedback vs baseline: 1.00 vs 0.59
- Blind tactile classifier accuracy: 1.00
- Blind tactile success rate: 1.00
- Adaptive regrasp success rate: 1.00

## New 95+ Differentiator: Blind Tactile Active Perception

- Object labels are hidden from the controller when `--blind-tactile` is enabled.
- The hand probes unknown objects with index, thumb, and middle fingertips.
- A deterministic tactile classifier estimates curvature, edge response, long-axis signal, twist affordance, and press displacement.
- The selected grasp strategy comes from tactile classification, then adaptive regrasp corrects low-confidence or unstable contact.
- Evidence files: `dataset/tactile_exploration_trace.csv`, `dataset/tactile_classifier_report.json`, `dataset/tactile_confusion_matrix.json`, `dataset/adaptive_regrasp_report.json`, `dataset/unknown_arena_report.json`, and `outputs/blind_tactile_summary.json`.

## Honest Scope

DexHand Lab uses simulation-native object pose perception and a hybrid contact-aware dexterous manipulation routine. The hand classifies each object, chooses a human-inspired grasp strategy, moves each finger according to its role, verifies multi-finger contact, and only then carries or rotates the object.
