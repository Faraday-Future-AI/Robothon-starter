# FF EAI Valet Arena — Scoring Evidence

This file maps the submitted code, video, README, and metrics directly to the Robothon scoring rubric.

## 01 Runability

- Install: `python3 -m pip install -r requirements.txt`
- Smoke render: `python submissions/ff_eai_valet_arena/run_demo.py --duration 10 --fps 8 --width 640 --height 360`
- Fast validation: `python submissions/ff_eai_valet_arena/run_demo.py --validate-only --duration 10 --fps 20`
- Randomized validation: `python submissions/ff_eai_valet_arena/run_demo.py --validate-only --episodes 5 --randomize --seed 42`
- Expected: `success: true` for a single run and `success_rate >= 0.8` for randomized batch validation.

## 02 Depth of MuJoCo Use

Evidence in `run_demo.py`:

- Loads FF Master MJCF (`assets/Master/ff_master_ultra.xml`).
- Builds the garage, EV, service cart, plug, gripper, charge port, button, cones, lights, sites, and sensors programmatically in MJCF.
- Uses free joints for robot base, plug, gripper, and insert-depth indicator.
- Adds tri-finger gripper slide joints and position actuators.
- Adds fingertip sites and touch sensors.
- Reads MuJoCo contacts through `data.contact` and records named contact pairs.
- Uses frame sensors/sites for plug tip, EV port, gripper, and button.
- Runs one small `mj_step` probe per frame while restoring the deterministic pose for reproducibility.

Key metrics:

- `contact_events`
- `clamp_plug_contact_frames`
- `plug_port_contact_frames`
- `touch_sensor_peaks`
- `physics_probe_substeps_per_frame`
- `tri_finger_gripper`

## 03 Task Design

- Task is an EV charging valet workflow: scan, navigate, grasp plug, lift, carry, align, insert, verify charge, and press completion.
- Real-world relevance: humanoid service robotics for EV charging operations.
- `--randomize` perturbs cart position, charge-port y/z, cone positions, and plug dock yaw to test repeatability beyond one fixed animation.

## 04 Control

Controller mode: `sensor_contact_gated_fsm`.

FSM states are recorded in `state_sequence` and `state_events`. Gate checks are recorded in:

- `gate_events`
- `gate_failures`
- `plug_stationary_violation_count`
- `insertion_gate_violation_count`

Success requires state completion plus sensor/contact gates: gripper↔plug contact, alignment threshold, plug↔port contact, charge verification, button press, and no keep-out collision.

## 05 Dexterous Manipulation

- The end effector is a task-specific tri-finger service gripper with three coordinated actuated slide joints.
- Fingertip sites and touch/contact proxies report grasp evidence.
- Plug insertion is fine manipulation: the plug tip must align within 4 cm lateral/vertical error and contact the charge port.
- Metrics: `tri_finger_gripper`, `touch_sensor_peaks`, `clamp_plug_contact_frames`, `plug_port_contact_frames`, `alignment_error_m`, `insert_depth_m`.

## 06 Engineering Quality

- Single-command CLI with reproducible defaults.
- `--validate-only` avoids video cost for quick CI-style verification.
- `--episodes` and `--randomize` provide batch evaluation and success-rate metrics.
- JSON outputs are structured for automated judging: metrics and trajectory include states, gates, contacts, scenario geometry, and output paths.
- No external API, cloud service, or network dependency.

## 07 Presentation

- The HUD shows the FSM state, checklist, hand-to-plug distance, grasp/attach state, alignment error, insert depth, clearance, and contact-gated objective.
- The video demonstrates startup, garage layout, gripper contact grasp, lift, carry, alignment, port insertion, verification, and final success pose.

## 08 Innovation

- Combines FF humanoid service robotics with EV charging valet operations.
- Uses sensor/contact-gated manipulation instead of a purely visual scripted scene.
- Adds randomized validation to show the task is a repeatable simulation benchmark, not a one-off render.
