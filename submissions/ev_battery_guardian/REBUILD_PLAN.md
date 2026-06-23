# EV-Battery Guardian â€” Clean Rebuild Plan

**Project:** EV-Battery Guardian â€” Closed-Loop Thermal Triage & Connector Repair
**Platform:** MuJoCo (Robothon 2026), Cartesian gantry service robot, primitive geoms only
**Contest UUID:** `6ac73abc-62a5-40fc-8033-01fb9ee6b4a1`
**Goal:** A clean, judge-friendly submission whose demo video clearly communicates:
thermal scan â†’ hot cell detection â†’ contact-gated grasp â†’ force-limited lift â†’ quarantine placement â†’ service latch opening â†’ connector insertion â†’ self-test â†’ task success.

> Scope rule: do not touch anything outside `submissions/ev_battery_guardian/`.

---

## 0. Why the old demo failed (verified by reading the code)

The previous build "passed" because **its success gates were decoupled from physics**, and separately **the video had no captions at all** in a clean environment.

1. **HUD silently never rendered.** `src/render_video.py` needs `cv2`/`PIL`; neither is in `requirements.txt` (only `mujoco numpy imageio[ffmpeg]`). Clean install â‡’ zero on-screen text. The whole story was invisible.
2. **No thermal "detection" beat.** `run_demo.py` paints the hot cell red at init (before any scan); there is no heatmap, no detection moment.
3. **Fake gates.** `service_latch_opened`, `replacement_connector_inserted`, `self_test_pressed`, etc. were flipped `True` on timers in `state_machine.py`. The latch hinge and self-test button have joints but **no actuators and are never driven** â€” props sit motionless while metrics claim success.
4. **`logs/rollout_summary.json` never written** (a required output), and stress mode overwrites `evaluation_report.json` every rollout.
5. **Unreadable scene.** Tiny geoms (fingers 0.005Ã—0.01Ã—0.04, cells 0.03Ã—0.05Ã—0.04), a single off-center static camera, and a gantry base floating at z=0.5 with no column.
6. **Gripper physically cannot grasp + inverted open/close.** Finger gap ~0.03 m vs cell 0.06 m wide; `set_gripper(0.04)` "open" actually drives fingers shut. Every "grasp" relied on the weld teleporting the cell.
7. **`--seed` parsed but never applied** â‡’ stress not reproducible.

Two additional blockers were caught during design review and are **resolved in this plan**:

- **X-reach violation.** Spread-out stations placed the latch handle (~x=0.64) and connector slot (x=0.55) beyond the gantry's `x_joint` reach of Â±0.50 â‡’ demo would ABORT at step 6/8. **Resolved** by moving all stations inside the Â±0.50 / Â±0.45 envelope (Â§2).
- **Validator/kinematics contradiction.** A leftover `z=0.50` assertion would fail a *correct* scene. **Resolved:** the single source of truth is `Z_OFFSET = 0.22`, tip_z = `0.22 + qpos_z`; the validator asserts against that (Â§2, Â§4, Â§8).

**Core philosophy shift:** every gate is grounded in a measured sensor / joint / object-position, and every gate has a visible on-screen counterpart â€” so the video and the metrics tell the same true story.

---

## 1. Folder & file architecture

```
submissions/ev_battery_guardian/
â”œâ”€â”€ README.md                      # rewrite â€” honest project summary + weld-assist disclosure
â”œâ”€â”€ JUDGE_BRIEF.md                 # rewrite â€” what to look for, gate-by-gate physical evidence
â”œâ”€â”€ RUNBOOK.md                     # rewrite â€” exact 3 commands, env notes (MUJOCO_GL), outputs
â”œâ”€â”€ registration.json              # KEEP (UUID already correct)
â”œâ”€â”€ requirements.txt               # MODIFY â€” add `pillow`
â”œâ”€â”€ rubric_scorecard.json          # rewrite â€” self-scores tied to real evidence
â”œâ”€â”€ models/
â”‚   â””â”€â”€ scene.xml                  # REPLACE â€” new gantry + physically-interactive props
â”œâ”€â”€ configs/
â”‚   â”œâ”€â”€ task_config.json           # REPLACE â€” station coords + z_offset + thresholds (single source)
â”‚   â”œâ”€â”€ controller_config.json     # MODIFY â€” tolerances, velocity gate, grip kp
â”‚   â””â”€â”€ stress_tests.json          # REPLACE â€” seed-driven randomization ranges
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ run_demo.py                # REPLACE â€” seed-everything, rollout loop, heatmap recolor, mirroring
â”‚   â”œâ”€â”€ state_machine.py           # REPLACE â€” physically-gated FSM, (done,success) tuple, ABORT
â”‚   â”œâ”€â”€ controller.py              # REPLACE â€” non-inverted gripper, correct ranges, velocity-aware is_done
â”‚   â”œâ”€â”€ sensors.py                 # REPLACE â€” touch L/R, button touch, thermal probe framepos
â”‚   â”œâ”€â”€ metrics.py                 # REPLACE â€” gate_evidence, rollout_summary, predicate re-validation
â”‚   â”œâ”€â”€ randomize.py               # REPLACE â€” rng-based, correct body names, returns realized params
â”‚   â”œâ”€â”€ render_video.py            # REPLACE â€” Pillow HUD (always-on) + numpy fallback, camera cuts
â”‚   â””â”€â”€ validate_submission.py     # REPLACE â€” file/UUID/scene + name-contract + kinematic checks
â”œâ”€â”€ media/        (run output)     # demo.mp4
â”œâ”€â”€ logs/         (run output)     # trajectory.csv, sensor_log.csv, rollout_summary.json,
â”‚                                  #   evaluation_report.json, rollout_i/
â””â”€â”€ evaluation_report.json (output)
```

**Stale artifacts to delete before/at rebuild:** `src/__pycache__/`, `MUJOCO_LOG.TXT`, old `logs/rollout_*/`, old `media/demo.mp4`, old `logs/evaluation_report.json`.

---

## 2. MJCF scene design (`models/scene.xml`) â€” primitives only, all reachable

**Frame:** table top = z=0; +x right, +y far, +z up. Table slab reaches the floor (nothing floats).

**Gantry (visible Cartesian machine):** two columns at x=Â±0.55 rising to a bridge beam at z=0.70; a blue x-carriage rides under the beam, a y-carriage on it, a long steel z-mast telescopes down to a 2-finger gripper. A small **push-nub** geom on `gripper_base` gives a reliable, on-camera contact point for the latch and button.

### Joints / actuators â€” the reach envelope (every commanded target must respect this)

| Joint | Range | Actuator | kp |
|---|---|---|---|
| `x_joint` (slide x) | **[-0.50, 0.50]** | `act_x` | 300 |
| `y_joint` (slide y) | **[-0.45, 0.45]** | `act_y` | 300 |
| `z_joint` (slide z) | **[-0.60, 0.05]** | `act_z` | 400 |
| `finger_left_joint` / `finger_right_joint` | [0.0, 0.05] | `act_grip_left` / `act_grip_right` | **100** |

### Kinematic contract (single source of truth â€” no magic numbers)

```
finger_tip_world = (qpos_x, qpos_y, 0.22 + qpos_z)      # Z_OFFSET = 0.22
inverse:           qpos = [wx, wy, wz - 0.22]
attachment_site home z = 0.34
```
Store `"z_offset": 0.22` in `task_config.json` so no source file hardcodes it. (The old `0.32` magic number and a stray `0.50` design-branch value are both gone.)

### Gripper semantics (fixes the inversion)

Both fingers receive the **same** command `g` = commanded half-gap; **larger g = wider gap**.

| Preset | g | gap | vs object | purpose |
|---|---|---|---|---|
| open | 0.045 | 0.074 | > cell 0.050 | clears the cell |
| cell grip | ~0.018 | ~0.020 | < cell 0.050 | squeezes cell, ~1.5â€“2.5 N/finger @ kp 100 |
| connector grip | ~0.011 | ~0.006 | < connector 0.036 | squeezes peg |

`init = open (0.045)`. Target grasp force comfortably above the 0.3 N contact threshold and well under the 8 N force limit. Codex must confirm these in a headless sim and tune `g`/`kp` within these bounds; close symmetrically on a centered object so the free peg is not kicked.

### Stations â€” RESOLVED inward so every grasp/push target satisfies |x| â‰¤ 0.50, |y| â‰¤ 0.45

| Station | Position | Interaction & physical verification |
|---|---|---|
| Battery pack (3Ã—2) | cells xâˆˆ{âˆ’0.16, 0, 0.16}, yâˆˆ{âˆ’0.18, 0.08}, center z=0.07 | free-joint cells; **all start neutral blue** (no pre-reveal) |
| Connector pickup | x=âˆ’0.40, y=âˆ’0.32 | free-joint green peg, contact-grasped |
| Quarantine bin | x=0.40, y=âˆ’0.32 | open box (floor + 4 walls); placement = cell inside AABB **and** at rest |
| Service latch | base x=0.28, y=0.20; handle â‰ˆx=0.44 (reachable) | hinged door, **horizontal hinge axis** â†’ swings vertically on screen; pushed open by the nub; verified `latch_joint qpos > 0.7 rad` |
| Connector slot | x=0.46, y=âˆ’0.02 | hollow receptacle, **low/translucent walls** so the peg is visibly seating; verified by seated depth + rest |
| Self-test button | x=0.30, y=0.32 | spring-return plunger, **stroke ~0.03 m**; pressed by nub; verified `button_joint qpos â‰¤ âˆ’0.012` or touch sensor |

### Sensors / welds / cameras / physics

- **Sensors:** `touch_left`, `touch_right` (grip), `button_press_touch`, `thermal_probe_pos` (framepos of `attachment_site` for scan-over-cell logic).
- **Equality welds:** `weld_cell_0..5`, `weld_connector` â€” all `active="false"`, **no compile-time relpose** (captured live at the moment of contact).
- **Cameras:** `main_cam` hero 3/4 (pos [0, âˆ’1.05, 0.85], lookat â‰ˆ [0, 0, 0.18]); `top_cam` straight-down (heatmap + final state); `wrist_cam` documented but unused.
- **Physics:** `timestep 0.002`, `solref "0.02 1"`, `solimp "0.9 0.95 0.001"`, cell mass 0.05 kg; carriage/column/bridge geoms `contype=conaffinity=0` (no self-collision); fingers/nub/props collide.

> **Latch reliability decision.** Primary = pure physical push (honest, verified by hinge angle). **Documented fallback** kept ready: an `act_latch` position actuator clearly labeled as an assist, used only if the headless contact test cannot reliably reach 0.7 rad. Codex must run that test before locking waypoints.

---

## 3. State-machine design (`src/state_machine.py`)

11 states; `update(t)` returns **`(done, success)`**. Every gate flips **only** on a measured predicate. On a safety-cap timeout **without** the predicate, the SM sets `failed`/`fail_reason` and routes to **ABORT** â€” never a fake pass.

| State | Action | Gate & physical predicate |
|---|---|---|
| `INIT` | home, open gripper | â€” |
| `SCAN_THERMAL` | sweep probe over all 6 cells (boustrophedon) | `thermal_scan_correct`: 6/6 cells visited (probe within 0.04 XY) **and** first cell over `HOT_THRESHOLD=0.7` == seeded `hot_cell_idx` |
| `APPROACH_HOT_CELL` | move over hot cell, descend to z=0.07 | `approach_hot_cell`: `â€–tip.xy âˆ’ cell.xyâ€– < 0.02` **and** `|tip.z âˆ’ 0.07| < 0.02` |
| `CONTACT_GATED_GRASP` | close to cell grip | `contact_gated_grasp`: **both** `touch_left > 0.3` and `touch_right > 0.3` in the same frame â‡’ weld engaged that frame (live relpose) |
| `FORCE_LIMITED_LIFT` | lift to zâ‰ˆ0.24 | `force_limited_lift`: cell `z > 0.18` **and** running max grip force â‰¤ 8.0 N |
| `PLACE_IN_QUARANTINE` | move to bin, **open fingers ~0.3 s, then release weld** | `quarantine_placement`: cell inside AABB **and** `â€–vâ€– < 0.02` (settled) |
| `OPEN_SERVICE_LATCH` | push handle with nub | `service_latch_opened`: `latch_joint qpos > 0.7 rad` |
| `PICK_CONNECTOR` | grasp green peg (contact-gated, `weld_connector`) | internal contact check (touch L/R > 0.3) |
| `INSERT_CONNECTOR` | lower into slot, open then release | `replacement_connector_inserted`: seated XY err < 0.015 **and** `|z âˆ’ seat| < 0.015` **and** at rest |
| `PRESS_SELF_TEST` | descend nub onto cap, hold 0.4 s | `self_test_pressed`: `button_joint qpos â‰¤ âˆ’0.012` or touch > 0.5 |
| `REPORT_SUCCESS` / `ABORT` | terminal | success = all 8 gates True **and** not failed |

Each gate writes the **measured value** that triggered it into `gate_evidence` (e.g. `latch_angle_rad`, `button_depth_m`, `max_grip_force_n`, `connector_seat_err_*`) for the audit trail.

---

## 4. Motion / control design (`src/controller.py`)

- **Min-jerk quintic** Cartesian moves in joint space; `move_to(qpos_target, duration, t)`.
- **Correct gripper:** `set_gripper(g)` stores `g` directly (remove the old `width/2`); both actuators get `g`; init `0.045` (open). Larger `g` = wider gap (non-inverted).
- **Correct clips:** xâˆˆ[âˆ’0.50, 0.50], yâˆˆ[âˆ’0.45, 0.45], **zâˆˆ[âˆ’0.60, 0.05]** (the old [âˆ’0.5, 0.2] was wrong).
- **`is_done`:** time-elapsed **and** position tol (0.006 m) **and** velocity tol (`â€–qvel_xyzâ€– < 0.02`) â€” "done" means *settled*, making downstream physical gates reliable.
- **Force-limited lift** is a *verification* (monitored max grip force â‰¤ 8 N), achieved naturally by a gentle grip command + soft contacts, not an active force controller.
- **Determinism:** controller is a pure function of `t`/`qpos`; all RNG lives in `run_demo` (Â§7).
- **Transit height** z=0.24 (qpos 0.02) clears all props with headroom under the z-range top.

---

## 5. Rendering / video design (`src/render_video.py`) â€” the clarity fix

- **1280Ã—720, 30 fps, target ~70â€“80 s.** Decouple video-time from sim-time with a **deterministic accumulator** (`video_time += rtf(phase)*dt`; emit a frame when `floor(video_time*30)` increments) â€” no wall clock, so `--seed 42` reproduces an identical frame count. Fast-sweep cool cells; **hold** on detection, contact, and final success.
- **HUD via Pillow (always renders):** add `pillow` to requirements; font via `truetype("DejaVuSans-Bold.ttf")` â†’ `load_default(size=N)` fallback (no external .ttf needed). **Numpy block-bar fallback + stderr warning** if PIL is ever absent â€” the old silent no-op is structurally impossible.
- **HUD content:** top banner (`STEP k/8 â€” NAME`), 8-pip **gate strip** (gray â†’ green on physical pass; **red + "ABORTED at step k â€” reason"** on abort), bottom caption (plain-language narration), left telemetry panel with live gauges + threshold markers (grip force L/R, cell height, latch angle, seat error, button depth), persistent footer (`seed=42 uuid=â€¦ t=â€¦`), and event flashes (`DETECTED` / `CONTACT` / `PASS`).
- **HUD sync (review fix):** the renderer receives the **exact per-frame snapshot** the metrics logger produced for the current `data` state; caption is a pure function of `(state, gates)` at render time; assert `hud_state['t'] == data.time`. HUD numbers therefore equal `evaluation_report.json` by construction.
- **Visual-clarity musts (review fixes):**
  - Hot cell unmistakable: **emissive red hot-material + red halo geom + HUD "HOT 71Â°C" marker**, dim the other cells, and **park the gripper off the cell** during the 2â€“3 s reveal.
  - Weld reads mechanical: fingers stay visibly compressing while welded; **"WELD: engaged (assist)"** HUD tag; open fingers before/with release so objects settle as a gentle drop, not a snap.
  - **Camera cuts** (deterministic hard cuts): top-down during detection; closer angles for latch / connector mate / button press; top-down final state.
  - Connector seating visible: low/translucent slot walls; the peg protrudes above the rim when seated.
- **Final success hold (3â€“4 s):** one frame showing **all four physical end-states simultaneously** (quarantined cell, seated connector, open latch, pressed button) with leader callouts + all-green pips + `TASK SUCCESS â€” 8/8 (all physically verified)`.

---

## 6. Metrics schema (`src/metrics.py`)

**`evaluation_report.json`** (root + `logs/`, per rollout):
`schema_version, uuid, project_name, seed, rollout_index, hot_cell_idx, detected_cell_idx, task_success, success_gates{8 bools}, gate_evidence{measured value per gate}, metrics{max_force_n, latch_angle_rad, button_depth_m, connector_seat_error_m, duration_s, sim_steps, final_state}, physics, notes(weld disclosure)`.

**Rule:** `finalize()` **recomputes** `task_success = all(gates)`. A gate is True only if (the SM set it) **and** (its predicate holds on recorded evidence) **and** (the evidence was actually measured this run â€” per-gate `measured` flag, which fixes the zero-default edge case). Floats rounded to 6 dp; never emit NaN/Inf. `assert task_success == all(success_gates.values())`.

**`logs/trajectory.csv`** (one row per sim step; read by header name):
`time, state, tip_x, tip_y, tip_z, qpos_x, qpos_y, qpos_z, grip_cmd, finger_l_qpos, finger_r_qpos, hot_cell_x, hot_cell_y, hot_cell_z, connector_x, connector_y, connector_z, latch_angle, button_depth`.

**`logs/sensor_log.csv`:**
`time, state, touch_left_n, touch_right_n, grip_force_n, button_touch_n, probe_x, probe_y, probe_z, over_cell_idx, read_temp_norm, weld_active`.

**`logs/rollout_summary.json`** (the previously-missing required file; **always** written, even for the single record run):
`base_seed, num_rollouts, seeds_used[], success_count, success_rate, per_gate_pass_rate{8}, force{mean_max_force_n, max_max_force_n, force_limit_n, any_exceeded_limit}, duration{mean, min, max}, connector_seat_error{mean, max}, latch_angle{mean, min}, button_depth{mean, min}, per_rollout[â€¦compact recordsâ€¦], notes`.

---

## 7. Stress-test design (`--stress --num-rollouts 10`)

- **Deterministic per-rollout seeding:** `rollout_seed = base_seed + i`; `seed_everything(rollout_seed)` sets `random.seed` + `np.random.seed` and builds `rng = np.random.default_rng(rollout_seed)`. **All** draws use `rng`. `--record --seed 42` is exactly rollout 0 (seed 42) â‡’ the recorded video matches the first stress rollout.
- **`randomize.py` (rewritten):** correct body names (`cell_0..5`, `connector`, static `pack_tray`); asserts `mj_name2id != -1`. Randomizes: hot-cell index, per-cell normalized temps (cool 0.05â€“0.35, hot 0.85â€“1.0, + noise), cell XY jitter (Â±0.01 m), connector XY jitter (Â±0.005 m). Grasp targets read the **actual jittered** body xpos at runtime. Returns realized params into the per-rollout report.
- **Output layout:**
  - `logs/rollout_i/{trajectory.csv, sensor_log.csv, evaluation_report.json}` per rollout.
  - **Rollout 0 mirrored unconditionally** to `logs/trajectory.csv`, `logs/sensor_log.csv`, `logs/evaluation_report.json`, and `./evaluation_report.json`.
  - Aggregate `logs/rollout_summary.json` after the loop (also written with `num_rollouts=1` for the single record run).
  - Only rollout 0 records video.
- **Honest partial success:** a rollout that genuinely misses a beat reports < 8/8 with `fail_reason`, lowering `success_rate` truthfully.

---

## 8. Validation checklist (`src/validate_submission.py`)

Run from the submission dir; exits non-zero with a clear message on any failure.

1. All required source/doc files exist.
2. `requirements.txt` lists `mujoco, numpy, imageio[ffmpeg]`, **and** `pillow` if `render_video.py` imports PIL.
3. `registration.json` UUID == `6ac73abc-62a5-40fc-8033-01fb9ee6b4a1` and `project_name` present.
4. `mujoco.MjModel.from_xml_path("models/scene.xml")` loads.
5. **Name-contract check:** `mj_name2id != -1` for every joint / actuator / body / geom / site / sensor / equality / camera the modules index (collect all misses into one message).
6. **Kinematic sanity:** at home qpos, assert finger-tip world z â‰ˆ **0.22** (and `attachment_site` â‰ˆ 0.34) within 0.01 â€” **NOT 0.50**; print the measured value.
7. Confirm `logs/` and `media/` dirs exist/creatable and **print the required-output contract** (do not create files).
8. Optional `--smoke`: ~200 zero-ctrl steps, assert no NaN / no divergence.

---

## 9. Documentation checklist

- **README.md** â€” name, platform (Cartesian gantry), task goal, approach, core features, **honest "Grasp model: weld-assisted, contact-gated"** section (weld engages only on dual-touch contact, captures live relpose so no teleport, released before placement; the latch and button use *no* weld/actuator and are pure physical contact), limitations, future work, exact run commands.
- **JUDGE_BRIEF.md** â€” the 8-step workflow with the **physical evidence per gate** (which sensor/joint/position confirms it) and where to find it in `evaluation_report.json` â€” explicitly telling judges nothing is timer-faked.
- **RUNBOOK.md** â€” the 3 required commands, the exact 5 output paths, env notes (headless may need `MUJOCO_GL=egl`).
- **rubric_scorecard.json** â€” self-scores keyed to real evidence.

---

## 10. Exact implementation instructions for Codex

Build in this order. **Do not touch anything outside `submissions/ev_battery_guardian/`.**

1. **`requirements.txt`** â€” append `pillow`.
2. **`models/scene.xml`** â€” author per Â§2. **Enforce the reach rule:** every interaction target's (x, y) must satisfy |x| â‰¤ 0.50, |y| â‰¤ 0.45. Use `Z_OFFSET = 0.22`. Include the push-nub, low/translucent slot walls, deeper button stroke, horizontal latch hinge, and both weld sets (`active="false"`, no relpose).
3. **`configs/*.json`** â€” `task_config.json` carries `z_offset: 0.22`, all station coords (Â§2), thresholds, `force_limit_n: 8.0`, `hot_threshold_norm: 0.7`. `controller_config.json`: `position_tolerance: 0.006`, `velocity_tolerance: 0.02`, grip `kp: 100`. `stress_tests.json`: jitter/temperature ranges (Â§7).
4. **`controller.py`** â€” non-inverted gripper, correct clips, velocity-aware `is_done`.
5. **`sensors.py`** â€” touch L/R, button touch, thermal probe framepos, `grip_force` helper.
6. **`state_machine.py`** â€” the 11-state FSM (Â§3); `update â†’ (done, success)`; weld on dual-contact + `mj_forward` (live relpose); no timer gates; ABORT path with `fail_reason`.
7. **`randomize.py`** â€” rng-based (Â§7), correct names, asserts.
8. **`metrics.py`** â€” CSV streamers, `gate_evidence`, `finalize` (predicate re-validation + `measured` flag + `assert task_success == all(gates)`), `aggregate_rollouts â†’ rollout_summary.json`.
9. **`render_video.py`** â€” Pillow HUD + numpy fallback + stderr warning; deterministic video clock; per-frame snapshot sync (`assert hud_state['t'] == data.time`); camera-cut schedule; mandatory hot-cell / weld / success visual cues.
10. **`run_demo.py`** â€” arg parse; rollout loop with `seed_everything(base + i)`; randomizer before the first `mj_forward`; **`done, success = sm.update(t)` then `if done: break`**; owns heatmap recolor + per-beat rgba flips; mirror rollout 0 to top-level paths; always write `rollout_summary.json`.
11. **`validate_submission.py`** â€” Â§8 (assert tip â‰ˆ 0.22, not 0.50).
12. **Docs** â€” Â§9.

### Verification gauntlet before declaring done (run all three required commands from the submission dir)

```bash
cd submissions/ev_battery_guardian
python src/validate_submission.py                       # exits 0
python src/run_demo.py --record --seed 42               # 8/8 gates, all 5 outputs, captions visible
python src/run_demo.py --stress --num-rollouts 10       # rollout_summary.json, sensible success_rate
```

- **Required outputs (relative to the submission dir):** `media/demo.mp4`, `evaluation_report.json`, `logs/trajectory.csv`, `logs/sensor_log.csv`, `logs/rollout_summary.json`.
- **Headless pre-checks:** confirm both touch sensors > 0.3 N (target 1â€“3 N) and max grip < 8 N at grasp; confirm `latch_joint` reaches > 0.7 rad by physical push (else switch to the documented `act_latch` fallback); render a single detection frame and a single quarantine/pickup frame to confirm the hot cell is unmistakable and no action region is hidden behind the caption bar; run `--record --seed 42` twice and assert an identical frame count.

---

## Which old files to replace

| File | Action |
|---|---|
| `models/scene.xml` | **Replace** â€” new reachable gantry + physically-interactive props |
| `src/run_demo.py`, `state_machine.py`, `controller.py`, `sensors.py`, `metrics.py`, `randomize.py`, `render_video.py`, `validate_submission.py` | **Replace** â€” all 8 rewritten |
| `configs/task_config.json`, `configs/stress_tests.json` | **Replace** |
| `configs/controller_config.json` | **Modify** â€” tolerances, velocity gate, grip kp |
| `requirements.txt` | **Modify** â€” add `pillow` |
| `README.md`, `JUDGE_BRIEF.md`, `RUNBOOK.md`, `rubric_scorecard.json` | **Replace** â€” honest content |
| `registration.json` | **Keep** (UUID correct) |
| `src/__pycache__/`, `MUJOCO_LOG.TXT`, old `logs/*`, old `media/demo.mp4`, old `evaluation_report.json` | **Delete / regenerate** (stale artifacts) |

Effectively the entire `src/` tree, the scene, and the configs/docs are rebuilt; only `registration.json` survives unchanged.
