# Micro Suture Lab

Micro Suture Lab is a compact, runnable MuJoCo dexterity submission for Robothon 2026. A three-finger wrist/gantry hand grasps a surgical needle, threads it through three tissue hoops, draws a suture tail, cinches a knot over a target tray, presses a verification button, and exports a trajectory dataset with controller evidence.

The project is intentionally simple to reproduce but built around the eight scoring criteria: a real MJCF model, collision geometry, free bodies, sensors, actuators, a multi-stage task, a closed-loop residual controller, generated video, stress evaluation, and judge-facing JSON artifacts.

## Robot Platform

- Procedural MJCF micro-surgery workcell with a slide-joint gantry, wrist yaw, and three independently actuated fingers.
- Free-joint needle and suture tail bodies, three fixed pass-through hoops, a target tray, and a verification button.
- Position actuators for gantry, wrist, fingers, and button.
- MuJoCo frame-position, joint-position, and touch sensors exported in the trajectory.

## Task Goal

The robot must complete a miniature suturing workflow:

1. Scan the sterile pad.
2. Pinch-grasp the needle.
3. Pass through entry, middle, and exit hoops.
4. Draw the suture tail.
5. Cinch the knot on the target tray.
6. Press the verification button.
7. Export video, trajectory, report, evaluation, and manifest artifacts.

## Technical Approach

The high-level plan is deterministic for reproducible judging. At each frame, a residual policy observes a synthetic but deterministic pose disturbance, computes closed-loop gantry correction and grip residuals, and records raw-vs-corrected servo error, confidence, hoop pass status, knot tension, and button depth. A fixed-seed robustness sweep compares the residual policy to an open-loop stage prior.

## How To Run

From the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 submissions/micro_suture_lab/run_micro_suture_lab.py
```

Quick smoke test:

```bash
python3 submissions/micro_suture_lab/run_micro_suture_lab.py --quick
```

Outputs are written to `submissions/micro_suture_lab/artifacts/`.

## Generated Artifacts

- `artifacts/demo.mp4` or `artifacts/quick_demo.mp4`
- `artifacts/trajectory.json`
- `artifacts/report.json`
- `artifacts/evaluation.json`
- `artifacts/submission_manifest.json`
- `rubric_scorecard.json`
- `judge_brief.md`

The runner uses MuJoCo offscreen rendering when available. In headless environments without an X display, it falls back to a deterministic schematic renderer driven by the same MuJoCo state and sensor export, so the submission remains runnable.

## Rubric Highlights

| Criterion | Evidence |
|---|---|
| Runnability | One Python command generates all artifacts; quick mode completes in seconds. |
| Depth of MuJoCo Use | MJCF bodies, free joints, slide/hinge joints, collision geoms, actuators, frame sensors, touch sensors, and camera rendering/fallback. |
| Task Design | Surgical suturing is clear, high-precision, and meaningful. |
| Control | Deterministic stage planner plus closed-loop residual correction and fixed-seed stress evaluation. |
| Dexterous Manipulation | Three-finger pinch, needle threading, suture draw, knot cinch, and verification press. |
| Engineering Quality | Self-contained folder, structured artifacts, minimal dependencies, clear docs. |
| Presentation | Generated video plus machine-readable report and trajectory. |
| Innovation | Micro-surgical hoop threading and audit-button verification in a small MuJoCo workcell. |

## Current Limitations

- The residual policy is deterministic and analytical rather than learned.
- The suture is represented as a free-joint capsule instead of a fully deformable cable.
- The schematic fallback is functional rather than cinematic when hardware rendering is unavailable.

## Future Improvements

- Replace the analytical residual with a learned visuomotor policy.
- Add randomized hoop positions and automatic dataset generation.
- Model the thread as a chain of capsule links with tendon constraints.
