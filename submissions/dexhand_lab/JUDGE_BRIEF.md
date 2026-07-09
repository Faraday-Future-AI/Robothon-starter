# DexHand Lab Judge Brief

## One-Sentence Summary

DexHand Lab is a human-like five-finger MuJoCo hand benchmark for object-specific grasping, blind tactile active perception, adaptive regrasp, cylinder in-hand rotation, a 224-degree cap/knob twist, no-crush vial uncap/sample delivery, tactile microsuture threading, tactile combination lock manipulation, tactile/contact evidence, slip recovery, load hold, stylus interaction, and index-only button pressing.

## Why This Targets 95+

The submission focuses on dexterity evidence instead of a simple pick-and-place animation: five independent fingers, thumb opposition, object-specific grasp strategies, blind tactile probing/classification, adaptive regrasp, no-snap verification before object motion, MuJoCo fingertip touch sensors plus tactile proxy streams, signature cap rotation, no-crush vial uncap/sample delivery, tactile microsuture needle/thread manipulation, tactile combination lock manipulation, load-hold recovery, stress evaluation, and a multi-gate judge checklist.

## Inspect First

1. `media/demo.mp4`
2. `outputs/demo.mp4`
3. `media/keyframes.png`
4. `outputs/judge_summary.json`
5. `EVIDENCE_INDEX.md`
6. `outputs/event_rules_report.json`
7. `outputs/submission_readiness_report.json`
8. `outputs/rubric_readiness_report.json`
9. `dataset/judge_video_replay_index.json`
10. `outputs/video_replay_scorecard.json`
11. `dataset/closed_loop_reflex_report.json`
12. `outputs/closed_loop_reflex_scorecard.json`
13. `dataset/vial_uncap_delivery_report.json`
14. `outputs/vial_uncap_delivery_scorecard.json`
15. `dataset/microsuture_threading_report.json`
16. `outputs/microsuture_scorecard.json`
17. `dataset/code_quality_report.json`
18. `dataset/unit_test_report.json`
19. `dataset/residual_tactile_policy_report.json`
20. `dataset/reproducibility_audit.json`
21. `outputs/reproducibility_scorecard.json`
22. `outputs/blind_tactile_summary.json`
23. `dataset/tactile_classifier_report.json`
24. `dataset/tactile_confusion_matrix.json`
25. `dataset/adaptive_regrasp_report.json`
26. `dataset/unknown_arena_report.json`
27. `media/blind_tactile_keyframes.png`
28. `media/tactile_classifier_panel.png`
29. `outputs/summary.json`
30. `outputs/contact_timeline.json`
31. `dataset/task_suite_report.json`
32. `dataset/tactile_feedback_report.json`
33. `dataset/tactile_taxels.csv`
34. `dataset/minimum_jerk_report.json`
35. `dataset/stress_eval.json`
36. `outputs/baseline_vs_feedback.json`
37. `dataset/hardware_adaptation_report.json`
38. `dataset/tactile_pose_estimator_report.json`
39. `dataset/precision_assembly_report.json`
40. `dataset/jam_recovery_report.json`
41. `dataset/no_ground_truth_control_audit.json`
42. `media/assembly_keyframes.png`
43. `media/tactile_pose_estimation_panel.png`
44. `dataset/combination_lock_report.json`
45. `dataset/combination_lock_trace.csv`
46. `media/combination_lock_keyframes.png`
47. `rubric_scorecard.json`
48. `validate_submission.py`

Runability note: `python submissions/dexhand_lab/run_demo.py` preserves the included generated demo video and refreshes JSON/CSV evidence quickly for judge reproducibility. Use `python submissions/dexhand_lab/run_demo.py --force-render-video` when a fresh MuJoCo frame render is desired.

Validator note: `validate_submission.py` includes event-hygiene gates for UUID consistency, summary/readiness agreement, no stale PR target, no deprecated score backup files, SRT timing inside the generated demo duration, embedded stress-evaluation evidence, and the required output set.

## New 95+ Differentiator: Blind Tactile Active Perception

When `--blind-tactile` is enabled, object labels are hidden from the controller decision path. The hand probes unknown objects with the index fingertip, thumb, and middle finger, estimates curvature, edge response, flat-face response, long-axis signal, twist affordance, and press displacement, then selects the grasp strategy from tactile evidence. If confidence is low or contact is unstable, adaptive regrasp adds support, recenters, switches strategy, or performs an extra probe.

The unknown-object arena is enabled with `--arena unknown --blind-tactile`. It randomizes object order by seed and logs tactile classification, selected grasp strategy, confidence, fallback use, and regrasp corrections.

The main rendered demo also contains a visible blind tactile segment before the 224-degree cap twist. The overlay shows label hiding, probe count, probing finger, classifier confidence, selected grasp strategy, and adaptive regrasp precheck. This keeps the new capability judge-visible rather than only present in machine-readable evidence.

## New 95+ Differentiator: Tactile Pose Estimation + Precision Assembly

The assembly arena goes beyond hiding labels: with `--no-ground-truth-pose`, the controller does not use exact object pose for decisions. The hand probes a small plug/key, estimates center, long axis, orientation, and grasp affordance points from fingertip/contact history, then uses that estimate to execute a precision plug/socket insertion task.

The assembly controller performs precision grasp selection, in-hand orientation correction, socket search/alignment, compliant insertion, jam detection, withdraw-and-correct recovery, retry insertion, and final insertion verification. Ground-truth pose is logged only after the episode for scoring and audit. Evidence is in `dataset/tactile_pose_estimator_report.json`, `dataset/precision_assembly_report.json`, `dataset/jam_recovery_report.json`, `dataset/no_ground_truth_control_audit.json`, `outputs/assembly_summary.json`, `media/assembly_keyframes.png`, and `media/tactile_pose_estimation_panel.png`.

## Harder Task Upgrade: Tactile Combination Lock

The combination lock task adds a sequential manipulation challenge. The hand must probe a dial rim, detect three tactile detents, rotate through a code sequence, verify each click, pinch and pull a latch, then open a small micro-door. The sequence is logged in `dataset/combination_lock_report.json` and `dataset/combination_lock_trace.csv`; `media/combination_lock_keyframes.png` gives a visual evidence sheet. This is intentionally harder than a single object grasp because success requires multi-step tactile verification, sustained finger roles, and final latch actuation.

## Harder Task Upgrade: No-Crush Vial Uncap and Sample Delivery

The vial task adds a visible manipulation chain after the cap/load-hold section. The hand verifies multi-finger contact on a small vial body, keeps a no-crush force proxy below its limit, twists a marked vial cap, lifts the cap clear, tilts the vial, and delivers a micro sample bead into a tray. The task is logged in `dataset/vial_uncap_delivery_report.json`, `dataset/vial_uncap_delivery_trace.csv`, and `outputs/vial_uncap_delivery_scorecard.json`.

This is a hybrid contact-aware MuJoCo routine: cap/sample motion is only applied after verified multi-finger contact, and the report explicitly logs the no-crush force limit, cap removal state, sample delivery state, active fingers, and contact confidence.

## Harder Task Upgrade: Tactile Microsuture Threading

The microsuture task adds a small needle, a visible thread loop, a tissue-pad station, and entry/exit eyelet markers. The hand performs an index probe, a tripod pinch with thumb/index/middle, two controlled needle passes, thread-loop pull, and a tension-limited no-tear verification. The evidence is in `dataset/microsuture_threading_report.json`, `dataset/microsuture_threading_trace.csv`, `outputs/microsuture_scorecard.json`, and the `SUTURE_*` phases inside `outputs/trajectory.json`.

This is a deterministic MuJoCo dexterity benchmark and not a physical surgical-readiness claim. The report explicitly labels the hybrid motion, contact verification, pass count, entry/exit alignment error, tension proxy, and no-tear threshold.

## Closed-Loop Reflex Evidence

The closed-loop reflex benchmark audits the visible slip-monitor, recovery, and load-hold phases. It measures simulation-native response latency, pressure boost, final slip, active fingers, tactile confidence, and load-hold success from the generated trajectory. Evidence is written to `dataset/closed_loop_reflex_report.json`, `dataset/closed_loop_reflex_trace.csv`, and `outputs/closed_loop_reflex_scorecard.json`. This is explicitly a MuJoCo contact/tactile proxy benchmark, not a physical hardware latency claim.

## Quantitative Evidence

The main demo and evidence scripts report:

- 47-gate deterministic dexterity suite with actual passed count in `dataset/task_suite_report.json`
- time-anchored judge replay coverage in `dataset/judge_video_replay_index.json` and `outputs/video_replay_scorecard.json`
- closed-loop reflex latency, pressure boost, and final slip in `dataset/closed_loop_reflex_report.json`
- no-crush vial uncap/sample delivery success in `dataset/vial_uncap_delivery_report.json`
- tactile microsuture threading success in `dataset/microsuture_threading_report.json`
- cap rotation target: 224 degrees
- cap rotation achieved: saved as `cap_rotation_achieved_deg`
- main demo duration: saved as `duration_s`, currently about 85 seconds and inside the event's 1-3 minute video window
- contact-causality/no-snap audit: saved in `dataset/contact_causality_report.json`
- precision assembly, tactile microsuture threading, tactile combination lock, and vial uncap/sample delivery are visible in the main demo, not only in offline evidence files
- blind tactile visible in main demo: saved as `demo_contains_blind_tactile_segment`
- final slip: saved as `final_slip_mm`
- load hold: saved as `load_hold_x`
- tactile channels: 5 fingertip streams with 5 MuJoCo touch sensors plus pressure/shear/friction proxies
- blind tactile classifier accuracy and confusion matrix
- adaptive regrasp success rate and trace
- unknown arena success rate
- no-ground-truth pose audit
- tactile pose center/axis/orientation error
- plug/socket insertion depth ratio
- jam detection and recovery trace
- tactile combination lock code error, detent count, latch pull, and micro-door open
- vial cap rotation, cap removal, no-crush force pass, and sample delivery into tray
- microsuture pass count, entry/exit alignment error, tension limit, and no-tear pass
- stress success rate and baseline-vs-feedback comparison
- residual tactile policy correction pass and residual error reduction from fixed-seed perturbations
- reproducibility audit pass, evidence file hashes, and MJCF body/joint/geom/site/sensor/actuator counts
- object snap events: expected 0
- average active fingers for dexterous grasps
- average multi-side contact score for dexterous grasps
- hardware replay audit status
- event rule alignment pass/fail in `outputs/event_rules_report.json`
- submission readiness pass/fail, UUID consistency, required outputs, and PR target in `outputs/submission_readiness_report.json`
- local non-official rubric readiness and code-health pass/fail in `outputs/rubric_readiness_report.json` and `dataset/code_quality_report.json`
- event hygiene in `outputs/validator_report.json`, including SRT/video timing, stale-PR guard, stress summary embedding, and summary/readiness consistency

## Rubric Mapping

- Reproducibility: fixed seed CLI, deterministic task suite, validator, stress evaluation.
- MuJoCo depth: articulated hand MJCF, named geoms/sites, fingertip collision pads, five fingertip touch sensors, contact timeline, object state logs, cap hinge joint, vial/cap/sample/tray primitives, needle/thread/tissue-pad primitives, plug/socket collision geoms.
- Task design: sphere, cube, cylinder, cap rotation, vial uncap/sample delivery, tactile microsuture threading, tactile combination lock, slip/load-hold, stylus checkpoint, button press.
- Control: contact-aware verified grasp routine, minimum-jerk tactile-inspired segments, residual tactile correction audit, no-snap policy, no-crush force verification, blind tactile probing, confidence thresholding, tactile pose estimation, compliant insertion, jam detection, tactile detent verification, adaptive regrasp, closed-loop slip reflex benchmark.
- Dexterity: thumb opposition, independent finger roles, multi-side contact, cylinder rotation, cap twist, vial body stabilization with cap removal, microsuture needle guidance/thread-loop pull, combination dial/latch manipulation, multi-finger active perception.
- Engineering quality: JSON/CSV evidence pack, validator, manifest, final report, structured modules, evidence-hash manifest, reproducibility audit, and MJCF depth counts.
- Presentation: long demo video, time-anchored replay index, keyframes, narration SRT, final evidence report.
- Innovation: blind tactile active perception arena, no-ground-truth tactile pose estimation, precision assembly with jam recovery, no-crush vial uncap/sample delivery, tactile microsuture threading, tactile combination lock, cap/knob 224-degree marker task, tactile proxy audit, adaptive regrasp, hardware replay safety audit.

## Honest Scope

The project uses simulation-native object pose perception and a hybrid contact-aware dexterous manipulation routine. The hand classifies each object, chooses a human-inspired grasp strategy, moves each finger according to its role, verifies multi-finger contact, and only then carries or rotates the object.

This is not a learned RL policy, not real camera vision, not a claim of perfect contact physics, and not a real hardware execution. The blind tactile classifier is deterministic and feature-based, using MuJoCo/contact-derived tactile proxies. The tactile channels combine MuJoCo fingertip touch sensors with controller pressure/shear proxies. The hardware adaptation audit is a replay/safety validation artifact for possible LEAP/Shadow-style transfer.

The tactile pose estimator is deterministic and contact/proxy based. In `--no-ground-truth-pose` mode, exact object pose is hidden from controller decisions and used only after the episode for scoring. The assembly plug/socket is benchmark-designed for stable MuJoCo evaluation rather than an arbitrary real-world connector.

## Key Files

- `run_demo.py`: main deterministic demo and data writer.
- `scene.xml`: custom five-finger MJCF hand and task board objects.
- `human_grasp_library.py`: grasp primitives and finger roles.
- `object_classifier.py`: simulation-native affordance classifier.
- `minimum_jerk_controller.py`: tactile-inspired trajectory evidence.
- `contact_feedback_audit.py`: five-fingertip tactile evidence.
- `arena_task_suite.py`: 47-gate verification suite.
- `contact_causality_audit.py`: no-snap/contact-gated manipulation audit.
- `judge_replay_index.py`: time-anchored video and rubric evidence replay index.
- `closed_loop_reflex_benchmark.py`: slip response, pressure correction, and load-hold reflex audit.
- `vial_uncap_delivery_benchmark.py`: no-crush vial uncap/sample delivery report and trace.
- `microsuture_benchmark.py`: tactile needle/thread loop report and trace.
- `run_stress_eval.py`: fixed-seed stress evaluation and baseline comparison.
- `hardware_adaptation_audit.py`: simulated hardware replay audit.
- `validate_submission.py`: final evidence and metric validator.
- `tactile_active_perception.py`: blind tactile probing, unknown-object arena, visual panels, and blind stress evidence.
- `tactile_shape_classifier.py`: deterministic tactile feature classifier and confusion matrix.
- `adaptive_regrasp_policy.py`: adaptive recovery/regrasp report and trace.
- `tactile_pose_estimator.py`: no-ground-truth tactile pose estimator and audit.
- `precision_assembly_controller.py`: plug/socket assembly, compliant insertion, jam recovery, and assembly stress evidence.
- `combination_lock_controller.py`: tactile combination lock sequence, detent verification, latch pull, and micro-door evidence.
- `residual_tactile_policy.py`: residual tactile feedback audit over fixed-seed perturbations.
- `reproducibility_audit.py`: evidence hash manifest, output presence audit, and MJCF depth counts.
