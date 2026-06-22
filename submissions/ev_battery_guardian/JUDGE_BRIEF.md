# Judge Brief — EV-Battery Guardian

**One-line:** a deterministic Cartesian service gantry runs a complete EV battery
thermal-triage and connector-repair workflow in MuJoCo, with every success gate verified
from a measured physical quantity (never a timer) and every simulation assist disclosed.

## What to watch in `media/demo.mp4` (≈50 s, 1280×720)

1. **Thermal scan (top-down):** all six cells start identical blue. The probe sweeps the
   pack and the heat map is revealed; the overheated cell turns **red**. Detection is
   accepted only when the measured hottest cell equals the seeded hot cell.
2. **Approach + contact-gated grasp:** the gripper centers above the red cell, descends,
   and closes — the weld assist engages only after **both** finger touch sensors fire
   (HUD shows "WELD: ENGAGED (ASSIST)").
3. **Force-limited lift:** the red cell rises clear of the tray; the HUD grip-force gauge
   stays under the 8 N limit (actual peak ≈ 3.1 N).
4. **Quarantine:** the red cell is lowered into the orange bin and released; it must come
   to rest inside the bin's footprint.
5. **Service latch:** the gantry nub engages the latch panel and the hinge swings open
   (verified angle > 0.70 rad).
6. **Connector pickup + insertion:** the green connector is grasped (same dual-contact
   rule) and seated into the slot; seating is verified by position + low velocity.
7. **Self-test:** the nub depresses the spring-return button (verified joint travel).
8. **TASK SUCCESS card:** 8/8 gates, with the four physical end-states called out.

## Gate-by-gate evidence (see `evaluation_report.json → gate_evidence`)

| Gate | Measured evidence field(s) | Pass condition |
|------|----------------------------|----------------|
| `thermal_scan_correct` | `detected_cell_idx`, `hot_cell_idx`, `visited_count` | detected == hot and all 6 visited |
| `approach_hot_cell` | `xy_error_m`, `z_error_m` | < 0.02 m each |
| `contact_gated_grasp` | `left_touch_n`, `right_touch_n`, `weld_active` | both > 0.30 N, weld then engaged |
| `force_limited_lift` | `cell_height_m`, `max_grip_force_n` | height > 0.18 m and force ≤ 8.0 N |
| `quarantine_placement` | `inside`, `speed_m_s`, `cell_xyz` | inside AABB and at rest |
| `service_latch_opened` | `latch_angle_rad` | > 0.70 rad |
| `replacement_connector_inserted` | `seat_xy_error_m`, `seat_z_error_m`, `speed_m_s` | within tol and at rest |
| `self_test_pressed` | `button_depth_m`, `button_touch_n` | depth ≥ 0.012 m or touch > 0.5 N |

`metrics.finalize` recomputes every gate from this evidence and asserts
`task_success == all(gates)`. A timer can never produce a pass.

## Disclosed assists (transparency)

- **Weld-assisted grasp** for the cell and connector — engages **only after** dual
  finger-sensor contact, captures the live relative pose (no teleport), releases before
  placement, and placement is verified from the object's own rest pose.
- **Powered latch hinge** (`act_latch`) — the gantry physically engages the latch, then a
  position actuator completes the swing; the gate is verified from the measured angle.
- The **self-test button is unassisted** (pure physical nub contact).

## Reproduce

```bash
cd submissions/ev_battery_guardian
python src/validate_submission.py                 # structural + contract checks
python src/run_demo.py --record --seed 42         # -> 8/8 gates, media/demo.mp4
python src/run_demo.py --stress --num-rollouts 10 # -> 10/10, logs/rollout_summary.json
python -m pytest tests/                            # 20 tests
```

Determinism: seed *i* uses `np.random.default_rng(seed + i)`; results are reproducible.
Stress varies the hot-cell index, per-cell temperatures, and cell/connector pose jitter.
