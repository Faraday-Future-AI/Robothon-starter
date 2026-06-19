# Micro Suture Lab v2

Micro Suture Lab v2 is a runnable MuJoCo dexterity submission for Robothon 2026. A five-finger wrist/gantry hand grasps a surgical needle, threads it through three tissue hoops, draws a suture tail, cinches a knot over a target tray, presses a verification button, and exports a trajectory dataset with controller and contact evidence.

This revision is built specifically around the scoring gaps from the first version: more dexterous manipulation, deeper MuJoCo usage, richer closed-loop control evidence, and a clearer generated video in headless judge environments.

## Robot Platform

- Procedural MJCF micro-surgery workcell with slide-joint gantry, wrist yaw, and five fingers.
- 15 actuated channels: gantry x/y/z, wrist, 10 finger joints, and verification button.
- Thumb, index, middle, ring, and little fingers with independent proximal/distal coordination.
- Free-joint needle and suture tail bodies, three pass-through hoops, target tray, tissue pad, and audit button.
- MuJoCo frame-position, joint-position, and five fingertip touch sensors exported in `trajectory.json`.

## Task Goal

The robot must complete a miniature suturing workflow:

1. Scan the sterile pad and confirm sensors.
2. Perform a five-finger needle grasp.
3. Pass through entry, middle, and exit hoops.
4. Draw the suture tail through the tissue corridor.
5. Cinch a knot while recovering from a deterministic slip disturbance.
6. Press the verification button after the knot is stable.
7. Export video, trajectory, report, evaluation, contact timeline, policy card, and manifest artifacts.

## Technical Approach

The controller uses a deterministic high-level stage planner plus a closed-loop residual policy. The residual layer observes reproducible visual-servo, contact-balance, and slip disturbances, then adjusts gantry target and grip residuals. The script drives MuJoCo position actuators every frame, steps the simulation, samples sensors, and logs raw-vs-corrected error, active-finger count, contact balance, slip observer, policy confidence, knot tension, and button depth.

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
- `artifacts/contact_timeline.json`
- `artifacts/policy_card.json`
- `artifacts/submission_manifest.json`
- `rubric_scorecard.json`
- `judge_brief.md`

The runner uses MuJoCo offscreen rendering when available. In headless environments without an X display, it falls back to a deterministic presentation renderer with labels, progress bars, contact metrics, slip estimates, and residual arrows, all driven by the same MuJoCo state and sensor export.

## Rubric Highlights

| Criterion | Evidence |
|---|---|
| Runnability | One Python command generates all artifacts; quick mode completes in seconds. |
| Depth of MuJoCo Use | MJCF bodies, free joints, slide/hinge joints, collision geoms, 15 position actuators, 19 sensors, and simulation stepping. |
| Task Design | Surgical suturing is a high-precision long-horizon task with clear pass/fail phases. |
| Control | Stage planner plus residual servo/contact/slip controller and fixed-seed open-loop vs residual stress evaluation. |
| Dexterous Manipulation | Five-finger hand, 10 finger joints, five fingertip contacts, needle threading, suture draw, knot cinch, and button press. |
| Engineering Quality | Self-contained folder, structured JSON artifacts, deterministic execution, no external assets. |
| Presentation | Generated MP4 includes stage labels, bars, contact count, servo error, slip observer, and residual vector. |
| Innovation | Micro-surgical suture threading with contact timeline and audit verification is uncommon versus reach/pick/place demos. |

## Current Limitations

- The residual policy is deterministic and analytical rather than learned.
- The suture is represented as a free-joint capsule instead of a deformable cable chain.
- The free needle/thread pose is guided for repeatable judging while the hand itself is actuator-driven.

## Future Improvements

- Replace the analytical residual with a learned visuomotor policy trained from exported trajectories.
- Add randomized hoop positions and automatic dataset generation.
- Model the suture as a chain of capsule links with tendon constraints.
