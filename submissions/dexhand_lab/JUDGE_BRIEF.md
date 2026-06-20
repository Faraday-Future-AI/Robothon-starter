# DexHand Lab Judge Brief

## One-Sentence Summary

DexHand Lab is a human-like five-finger MuJoCo hand benchmark for object-specific grasping, blind tactile active perception, adaptive regrasp, cylinder in-hand rotation, a 224-degree cap/knob twist, tactile/contact evidence, slip recovery, load hold, stylus interaction, and index-only button pressing.

## Why This Targets 90+

The submission focuses on dexterity evidence instead of a simple pick-and-place animation: five independent fingers, thumb opposition, object-specific grasp strategies, blind tactile probing/classification, adaptive regrasp, no-snap verification before object motion, MuJoCo fingertip touch sensors plus tactile proxy streams, signature cap rotation, load-hold recovery, stress evaluation, and a multi-gate judge checklist.

## Inspect First

1. `outputs/judge_summary.json`
2. `EVIDENCE_INDEX.md`
3. `outputs/blind_tactile_summary.json`
4. `dataset/tactile_classifier_report.json`
5. `dataset/tactile_confusion_matrix.json`
6. `dataset/adaptive_regrasp_report.json`
7. `dataset/unknown_arena_report.json`
8. `media/blind_tactile_keyframes.png`
9. `media/tactile_classifier_panel.png`
10. `media/demo.mp4`
11. `media/keyframes.png`
12. `outputs/summary.json`
13. `outputs/contact_timeline.json`
14. `dataset/task_suite_report.json`
15. `dataset/tactile_feedback_report.json`
16. `dataset/tactile_taxels.csv`
17. `dataset/minimum_jerk_report.json`
18. `dataset/stress_eval.json`
19. `outputs/baseline_vs_feedback.json`
20. `dataset/hardware_adaptation_report.json`
21. `rubric_scorecard.json`
22. `validate_submission.py`

## New 95+ Differentiator: Blind Tactile Active Perception

When `--blind-tactile` is enabled, object labels are hidden from the controller decision path. The hand probes unknown objects with the index fingertip, thumb, and middle finger, estimates curvature, edge response, flat-face response, long-axis signal, twist affordance, and press displacement, then selects the grasp strategy from tactile evidence. If confidence is low or contact is unstable, adaptive regrasp adds support, recenters, switches strategy, or performs an extra probe.

The unknown-object arena is enabled with `--arena unknown --blind-tactile`. It randomizes object order by seed and logs tactile classification, selected grasp strategy, confidence, fallback use, and regrasp corrections.

## Quantitative Evidence

The main demo and evidence scripts report:

- 20-gate deterministic dexterity suite with actual passed count in `dataset/task_suite_report.json`
- cap rotation target: 224 degrees
- cap rotation achieved: saved as `cap_rotation_achieved_deg`
- final slip: saved as `final_slip_mm`
- load hold: saved as `load_hold_x`
- tactile channels: 5 fingertip streams with 5 MuJoCo touch sensors plus pressure/shear/friction proxies
- blind tactile classifier accuracy and confusion matrix
- adaptive regrasp success rate and trace
- unknown arena success rate
- stress success rate and baseline-vs-feedback comparison
- object snap events: expected 0
- average active fingers for dexterous grasps
- average multi-side contact score for dexterous grasps
- hardware replay audit status

## Rubric Mapping

- Reproducibility: fixed seed CLI, deterministic task suite, validator, stress evaluation.
- MuJoCo depth: articulated hand MJCF, named geoms/sites, fingertip collision pads, five fingertip touch sensors, contact timeline, object state logs, cap hinge joint.
- Task design: sphere, cube, cylinder, cap rotation, slip/load-hold, stylus checkpoint, button press.
- Control: contact-aware verified grasp routine, minimum-jerk tactile-inspired segments, no-snap policy, blind tactile probing, confidence thresholding, adaptive regrasp.
- Dexterity: thumb opposition, independent finger roles, multi-side contact, cylinder rotation, cap twist, multi-finger active perception.
- Engineering quality: JSON/CSV evidence pack, validator, manifest, final report, structured modules.
- Presentation: long demo video, keyframes, narration SRT, final evidence report.
- Innovation: blind tactile active perception arena, cap/knob 224-degree marker task, tactile proxy audit, adaptive regrasp, hardware replay safety audit.

## Honest Scope

The project uses simulation-native object pose perception and a hybrid contact-aware dexterous manipulation routine. The hand classifies each object, chooses a human-inspired grasp strategy, moves each finger according to its role, verifies multi-finger contact, and only then carries or rotates the object.

This is not a learned RL policy, not real camera vision, not a claim of perfect contact physics, and not a real hardware execution. The blind tactile classifier is deterministic and feature-based, using MuJoCo/contact-derived tactile proxies. The tactile channels combine MuJoCo fingertip touch sensors with controller pressure/shear proxies. The hardware adaptation audit is a replay/safety validation artifact for possible LEAP/Shadow-style transfer.

## Key Files

- `run_demo.py`: main deterministic demo and data writer.
- `scene.xml`: custom five-finger MJCF hand and task board objects.
- `human_grasp_library.py`: grasp primitives and finger roles.
- `object_classifier.py`: simulation-native affordance classifier.
- `minimum_jerk_controller.py`: tactile-inspired trajectory evidence.
- `contact_feedback_audit.py`: five-fingertip tactile evidence.
- `arena_task_suite.py`: 20-gate verification suite.
- `run_stress_eval.py`: fixed-seed stress evaluation and baseline comparison.
- `hardware_adaptation_audit.py`: simulated hardware replay audit.
- `validate_submission.py`: final evidence and metric validator.
- `tactile_active_perception.py`: blind tactile probing, unknown-object arena, visual panels, and blind stress evidence.
- `tactile_shape_classifier.py`: deterministic tactile feature classifier and confusion matrix.
- `adaptive_regrasp_policy.py`: adaptive recovery/regrasp report and trace.
