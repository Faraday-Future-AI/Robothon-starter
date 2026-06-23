## Micro Suture Lab v4

**Registration UUID:** `d4d194e1-f169-424e-ad86-ec2dc1953d52`

### Project Summary

Micro Suture Lab v4 is a self-contained MuJoCo dexterity submission for FFAI Robothon 2026. A five-finger wrist/gantry hand grasps a surgical needle, passes it through three tissue hoops, draws the suture tail, cinches a knot while recovering from a deterministic slip disturbance, presses a verification button, and exports video and structured controller evidence.

### Key Innovations

- **Five-finger manipulation:** Ten proximal/distal finger joints coordinate a precision pinch with ring/little-finger stabilization.
- **Long-horizon suturing task:** Nine stages cover sterile scan, grasp, three hoop passes, thread draw, knot cinch, verification, and export.
- **Sensor-rich MuJoCo model:** 15 actuators, 19 frame-position/joint-position/touch sensors, free-joint task objects, and 34 geoms.
- **Residual control:** A deterministic stage planner applies bounded servo-error, grip, contact, and slip corrections.
- **Robustness evidence:** Forty fixed-seed perturbation cases compare the residual controller with an open-loop baseline.
- **Headless rendering:** A deterministic telemetry-rich schematic video is generated when MuJoCo offscreen rendering is unavailable.

### Recorded Results

- Runtime task success: 100%
- Hoops passed: 3/3
- Peak active fingers: 5
- Stable five-finger samples: 147
- Final knot tension: 1.0
- Median servo error: 11.76 mm raw, 3.90 mm corrected
- Servo-error reduction: 66.84%
- Residual-policy success: 100% across 40 robustness cases
- Open-loop success: 17.5%
- Median endpoint error: 53.053 mm open loop, 8.216 mm with residual control

### Run Instructions

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r submissions/micro_suture_lab/requirements.txt
.venv/bin/python submissions/micro_suture_lab/run_micro_suture_lab.py
```

Quick smoke test:

```bash
.venv/bin/python submissions/micro_suture_lab/run_micro_suture_lab.py --quick
```

The convenience entrypoint `submissions/micro_suture_lab/run.sh` accepts the same arguments.

### Submission Files

- `micro_suture_scene.xml` — MuJoCo robot, surgical workcell, objects, actuators, and sensors
- `run_micro_suture_lab.py` — Controller, simulation, rendering, artifact export, and robustness evaluation
- `run.sh` — Shell entrypoint
- `requirements.txt` — Python dependencies
- `README.md` — Full project documentation and evidence disclosures
- `evaluation_report.json` — Rubric-aligned evidence index
- `registration.json` — Participant and registration metadata
- `artifacts/demo.mp4` — Full generated demonstration
- `artifacts/quick_demo.mp4` — Short generated demonstration
- `artifacts/trajectory.json` — Sampled actions, state, metrics, and all MuJoCo sensor values
- `artifacts/report.json` — Runtime result, model statistics, and aggregate metrics
- `artifacts/evaluation.json` — Forty open-loop/residual perturbation comparisons
- `artifacts/contact_timeline.json` — Grip/contact proxy and slip events
- `artifacts/policy_card.json` — Controller topology and closed-loop metrics


