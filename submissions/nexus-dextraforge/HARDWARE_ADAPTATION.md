# Nexus DextraForge Hardware Adaptation

Registration UUID: `37a42d17-c108-4186-9199-bcd7ea26b3ef`

This entry is simulation-first and does not claim a physical robot run. The
hardware path is still executable and inspectable: the submitted telemetry is
converted into a 50 Hz command stream, then checked against LEAP-style and
Shadow-style hand constraints.

## Artifacts

- `hardware_transfer.json` maps the 15 simulated joints to hand-facing command packets.
- `dataset/hardware_command_stream.csv` contains 698 replay packets at 50 Hz.
- `dataset/hardware_adaptation_report.json` audits range, velocity, pressure, quantization, and slip-abort limits.
- `hardware_replay_bridge.py` validates a dry-run LEAP/Shadow-style device adapter packet path.
- `dataset/device_adapter_report.json` records schema, watchdog, and drop-test safety-stop results.
- `dataset/device_packet_preview.jsonl` shows serial/ROS2-style replay packets.
- `dataset/sim2real_safety_case.json` lists startup calibration and emergency-stop conditions.

## Latest Audit Result

- Overall pass: `true`
- Joints checked: `15`
- Packets checked: `698`
- Range violations: `0`
- Rate violations: `0`
- Max joint velocity: `1.122 rad/s` against a `1.8 rad/s` limit
- Max pressure target: `5.9445 N` against a `6.0 N` limit
- Max slip estimate: `2.0925 mm` against a `2.5 mm` abort threshold
- Max 12-bit position quantization error: `0.00022 rad`
- Safety-stop packets: `0`
- Device adapter dry-run: `pass`
- Drop-test safety stop: `pass`

## Replay Plan

1. Home all 15 joints and run a low-pressure vial touch check.
2. Run `python3 hardware_replay_bridge.py` and inspect `dataset/device_adapter_report.json`.
3. Replay `dataset/hardware_command_stream.csv` in dry-run mode with motors disabled.
4. Enable low-torque mode and monitor motor current or fingertip taxels.
5. Estimate cap friction from the first 20 degrees of twist.
6. Enable slip recovery only after stable five-finger contact.
7. Abort on slip above 2.5 mm, pressure above 6.0 N, watchdog timeout above 80 ms, or any joint target outside calibrated limits.

## Why It Matters For The Challenge

The Robothon task is judged from submitted code and evidence, so this file avoids
overclaiming real hardware. It gives judges a practical transfer bridge: a
bounded command protocol, safety thresholds, tactile feedback substitutes, and a
machine-checkable report generated from the same telemetry as the demo video.
