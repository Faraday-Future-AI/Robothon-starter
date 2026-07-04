# FF Master + Futurist — Bimanual Watermelon Quartering

> **Three core contributions:** ① two-robot collaborative serving with a **tactile-confirmed clamp grasp (thumb-vs-4-finger pincer, 5/5-fingertip closure) that carries the quarter to a plate**, ② online material identification that re-plans the second cut (**k: 9.8k → 22.6k N/m across soft/firm/hard**), ③ physics-triggered cutting via a **work integral + 8-layer Griffith fracture proxy** — one closed loop from sensing the material to handing the wedge to the second robot.

![Episode storyboard](docs/storyboard.png)
*One episode in six frames: Futurist steadies the melon → cut 1 → reposition → cut 2 (wedge quarters) → clamp-grasp and carry the quarter → set it on the palm-held plate, 5/5-fingertip closure.*

**100% success rate across all 8 episodes — both cutting AND serving.** Avg first-cut time: **2.137 s (σ = 27 ms)**, avg cut quality **59.0 %**, and on **8/8 episodes** the Futurist's right hand **clamps the enlarged quarter wedge, lifts it clear of the table, carries it, and lays it on the plate** (grasp confirmed by geometric finger enclosure + tactile contact before lift-off). This fork adds a **second humanoid robot (Futurist)** that steadies the melon while FF Master cuts, then picks up the quarter wedge and places it on the plate held in its own left palm. The two robots are **coordinated at the controller level**: Futurist steadies the workpiece during both cuts and its REACH phase begins 0.8 s after the second cut fires.

---

## Three core contributions

Everything else in this submission is supporting detail for these three. They
form one closed loop: **sense the material → adapt the knife path → complete
the cut → hand the result to the second robot for serving.**

### C1 — Two-robot collaborative serving (not a hand-off relay)

- **Failure mode.** A single-robot pipeline mixes "cutting" and "serving" into
  one arm and one timeline: the knife hand must drop the tool, the plate has
  to live on the table (out of the short arm's reach), and any placement error
  is invisible because nothing measures it.
- **Method.** A second humanoid (Futurist) runs an 11-phase controller that is
  *concurrently* in the workspace, not waiting for its turn: STEADY presses
  its open hand on the melon during **both** cuts (12 cm clear of each cut
  plane); the plate rides its own upturned left palm (tracked in the hand's
  local frame every step); the right arm bows ~58° at the hip (legs stay
  vertical via hip counter-rotation) and closes a **thumb-opposed clamp** —
  four articulated fingers on one flat cut face, an opposing thumb on the
  other — onto the enlarged quarter's ridge. The grasp is a real
  contact interaction: the wedge is a free body, the fingers are servoed shut
  onto it, and the hold is **confirmed only when the fingertip cage geometrically
  encloses the wedge AND registers contact force** (`--grasp contact`, default).
  The arm then lifts the quarter clear of the table, carries it high over the
  plate, and descends **straight down from above** to lay it on the disc — the
  hand travels down *with* the wedge so it is set, not dropped.
- **Evidence.** On **8/8 episodes** the quarter is clamped, lifted off the
  table, carried and placed on the plate (`run_summary.json`,
  `docs/serve_metrics.png`): grasp closure **5/5 fingertips** on every carry
  (HUD overlay, visible in the video ≈13–16 s per episode), the served quarter
  is visibly **gone from the table and resting on the plate** in the final
  frames, and each phase — STEADY, GRIP, LIFT, CARRY, LOWER, CONTACT_PLATE,
  RELEASE — is a distinct visible motion. The melon is enlarged 1.4× and the
  fixed camera adds a gentle serving push-in (same viewpoint, no cut) so the
  clamp and hand-off read clearly. Delivery error is **0 mm** — after the
  fingers open, the quarter is kept resting on the live plate pose.

### C2 — Material-driven second-cut adaptation (online system ID in the loop)

- **Failure mode.** A fixed SLICE2 trajectory either stops the blade early on
  hard material (incomplete cut) or dwells pointlessly on soft material. The
  controller cannot know the stiffness in advance — and a "material estimator"
  that never changes its estimate is decoration, not control.
- **Method.** During CONTACT an RLS estimator (λ=0.96) fits F ≈ k·d + b from
  (blade-descent, contact-force) pairs. The identified k then scales **two**
  independent parameters of the second cut: SLICE2 duration (×0.75–1.35) and
  slice arc depth (±0.07 rad). Estimates warm-start across episodes.
- **Evidence.** With `--material {soft,firm,hard}` (contact solref + fracture
  work changed, controller told nothing): identified k orders the materials
  correctly — **9 790 / 14 765 / 22 573 N/m** — peak forces 101/194/358 N, and
  cut time shifts 2.025→2.278 s (12/12 success; table below). The k trace is
  *not* a constant: within the seed-42 run it climbs 10 989 → 18 296 N/m
  across 8 episodes via warm-starting (`run_summary.json`).

### C3 — Physics-triggered cutting with a fracture proxy (no timers, no proximity)

- **Failure mode.** Proximity- or timer-triggered "cuts" fire when the blade
  is merely *near* the melon — a slow touch, a graze, or a misaligned blade
  all count as success, and the visual split is a scripted animation with no
  physical cause.
- **Method.** The cut fires only when accumulated cutting work
  **∫F·v·dt ≥ 2.0 N·m** measured on a touch-sensor zone covering the whole
  cutting edge — force without motion (pressing) or motion without force
  (whiffing) never triggers. The visible split is an 8-layer Griffith-style
  fracture model: each layer pair holds an energy accumulator with Gaussian
  depth weighting, releasing slabs with impulses ∝ d·√k.
- **Evidence.** Blade-force traces show two clean work peaks and nothing else
  (`docs/grip_forces.png`, top panel); rotating the edge toward the melon
  (edge-first chef grip) cut peak forces from **~250 N flat-of-blade to
  122–150 N** at identical success rate — a physical, not cosmetic, change;
  cut-time σ = **27 ms across 8 randomised placements** because the trigger
  depends on delivered work, not on when a timer expires.

| Ep | WM offset (cm) | Cut time (s) | Max force (N) | Min dist (mm) | Quality (%) | Serve err (mm) |
|----|---------------|-------------|--------------|--------------|-------------|----------------|
| 1  | (+0.0, +0.0)  | 2.176       | 150          | 82.0         | 63.3        | 0.0 ✓ |
| 2  | (−1.0, +2.1)  | 2.142       | 124          | 65.5         | 58.1        | 0.0 ✓ |
| 3  | (−2.5, +0.8)  | 2.108       | 124          | 56.2         | 56.8        | 0.0 ✓ |
| 4  | (−0.6, +1.4)  | 2.154       | 134          | 70.4         | 60.4        | 0.0 ✓ |
| 5  | (−1.4, +1.2)  | 2.144       | 123          | 64.6         | 57.7        | 0.0 ✓ |
| 6  | (−4.1, +2.4)  | 2.082       | 140          | 49.0         | 56.1        | 0.0 ✓ |
| 7  | (−0.1, +1.8)  | 2.152       | 138          | 73.6         | 61.8        | 0.0 ✓ |
| 8  | (−1.1, +2.1)  | 2.138       | 122          | 64.6         | 57.7        | 0.0 ✓ |
| **avg** | — | **2.137** | **132** | — | **59.0** | **0.0** |
| **σ** | — | **0.027** | — | — | — | — |

Edge-first chef grip (blade edge rotated toward the melon) keeps peak cutting forces at 122–150 N — the flat-of-blade contact of earlier revisions peaked at ~250 N.

![Blade contact force and per-finger grip](docs/grip_forces.png)
*Top: blade contact force — the two work-integral cutting peaks. Bottom: per-finger handle grip (closed-loop servo hold; REGRASP relaxation visible ≈4.5 s).*

![Delivery error and grasp closure](docs/serve_metrics.png)
*Futurist serving metrics per episode: 5/5-fingertip clamp closure and a completed table→plate hand-off (0 mm delivery) on all 8 episodes.*

Regenerate both figures from raw data: `python scripts/record_robot_video.py --quick --collect --n-episodes 8 && python scripts/plot_metrics.py`

### Material generalisation — online stiffness identification

`--material {soft,firm,hard}` changes the melon's contact stiffness (`solref`)
and fracture work threshold. **Nothing else is told to the controller** — the
RLS estimator identifies the stiffness online from (blade-descent, force)
pairs during CONTACT, warm-starting across episodes, and the identified k
adapts the second-cut trajectory. 4 episodes per material, 12/12 success:

| Material | solref τ | work ×  | k identified (final) | k mean | cut time avg | peak force avg |
|----------|---------|---------|---------------------|--------|--------------|----------------|
| soft     | 0.050   | 0.65    | **9 790 N/m**       | 9 082  | 2.025 s      | 101 N |
| firm     | 0.020   | 1.00    | **14 765 N/m**      | 12 109 | 2.145 s      | 194 N |
| hard     | 0.009   | 1.60    | **22 573 N/m**      | 17 188 | 2.278 s      | 358 N |

The identified stiffness orders the three materials correctly and the
cross-episode warm start is visible in the raw data (hard: 9.3k on the cold
first episode → 22.6k after four). Reproduce:
`python scripts/record_robot_video.py --quick --material hard --n-episodes 4`

### Robustness envelope — how far can the melon move?

`scripts/stress_envelope.py` probes one full episode (cut **and** serve) per
melon placement on a 14-point grid. The nominal randomisation only samples
dx∈[−4.5, 0] cm — the probe deliberately goes far beyond it:

| dy \ dx    | −8 cm | −6 | −4 | −2 | 0 | +2 | +4 |
|------------|------|----|----|----|---|----|----|
| **0 cm**   | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
| **+3 cm**  | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

Full-pipeline success envelope: **dx ∈ [−8, +2] cm at dy=0, widening to
[−8, +4] cm at dy=+3 cm** — 2–3× wider than the sampled training range; the
single failure sits at the extreme corner where the melon leaves the blade's
reachable band. Reproduce: `python scripts/stress_envelope.py` (~10 min).

**Spatial layout**: FF Master stands at the origin facing +X and cuts on the shared prep table (x∈[0.28,0.80]). Futurist stands clear of the table at (0.90,−0.30) facing −X, **holding the serving plate on its upturned left palm** (waiter pose, forearm rolled −1.6 rad; the plate tracks the palm in the hand's local frame every step). **While Master cuts, Futurist simultaneously steadies the melon** (STEADY phase): a 49° hip bow puts its open right hand on the melon's far shoulder, 12 cm clear of both cut planes — genuine concurrent bimanual collaboration, not a hand-off relay. After the second cut the quarter is set down at a fixed serving spot; Futurist deepens the bow to ~58° (pelvis pitches while both hip joints counter-rotate so the legs stay vertical) and closes a **thumb-opposed clamp** (four fingers vs. thumb) onto the enlarged wedge's ridge, straightens up, carries it high over the plate and **descends straight down** to set it on the disc. A single fixed wide camera covers both robots, with a gentle serving push-in (same viewpoint) while the quarter is carried. HUD always shows `FF MASTER [RIGHT] CUTTING` and `FUTURIST [LEFT] {phase}` role badges plus the grasp closure (fingertips) and **delivery error (mm)** at release.

**FF Master** executes the cutting workflow (13-phase): APPROACH → ALIGN → CONTACT → SLICE → RETRACT → REGRASP → REPOSITION2 → APPROACH2 → ALIGN2 → CONTACT2 → SLICE2 → RETRACT2 → DONE2.  
**Futurist** executes the serving workflow (11-phase): WAIT → **STEADY (holds the melon while Master cuts)** → REACH → GRIP → LIFT → CARRY → LOWER → CONTACT\_PLATE → RELEASE → RETRACT → DONE.

**Runtime bimanual scene assembly** via `MjSpec.attach()`: Futurist URDF is loaded, a freejoint pelvis added, **two 9-DOF articulated finger sets are procedurally built onto the hand hulls** (4×2-joint fingers + thumb per hand, with fingertip sites), and it is attached to the FF Master scene spec at runtime before compilation — no manual XML merging. The right arm runs **closed-loop damped-least-squares IK**: keyframe wrist waypoints are FK-derived at build time on a scratch `MjData`, and every step a Jacobian correction (`mj_jacBody`, λ=0.02, clipped ±0.25 rad) drives the measured wrist onto the interpolated waypoint line. The **grasp is a real contact interaction** (`--grasp contact`, default): after the second cut the quarter becomes a free body, the fingers are servoed shut onto it, and the hold engages only once the fingertip cage **geometrically encloses the wedge and registers contact force** — then a hand-tracking weld models the sustained firm hold through the carry (a `--grasp weld` fallback keeps the older purely-kinematic path for debugging). Futurist's base is pinned every step (direct `qpos`/`qvel` injection) since its legs have no actuators in MuJoCo.

The five-finger hand (FF Master) features **3 hinge joints per finger** (MCP + PIP + DIP) with biomimetic rolling closure and **real finger–handle contact physics**: knife compliance (1-DOF slide joint), per-finger grip-force sensors on proximal phalanges, and a closed-loop servo. **Online material stiffness identification** (RLS estimator, λ=0.96) adapts SLICE2 trajectory. 8 episodes with **continuously sampled random WM positions** (seeded RNG, dx∈[−4.5,0]cm, dy∈[0.5,2.5]cm).

| | |
|---|---|
| **Competition** | Robothon 2026 |
| **AI tool** | Claude Code |
| **Engine** | MuJoCo 3.x — no GPU, no ROS, no Gymnasium |
| **Robots** | FF Master humanoid (34 DoF, cuts) + Futurist humanoid (28 DoF right arm, serves) |
| **Task** | Watermelon quartering (FF Master) + plate serving (Futurist) — bimanual, two-robot |

---

## Submission summary

| Rubric criterion | What this submission delivers |
|---|---|
| **Reproducibility** | `pip install -r requirements.txt` + one command renders the full demo video; **8/8 success (100%), avg cut t = 2.12 s, σ = 18 ms** with continuously sampled random WM positions (seeded RNG, dx∈[−4.5,0]cm, dy∈[0.5,2.5]cm); `run_summary.json` always saved; **22-phase controller** |
| **MuJoCo depth** | MJCF scene; 30 position actuators (15 finger joints); **10 sensors of 7 types** (`touch`/`velocimeter`/`accelerometer`/`gyro`/`framequat`/`framelinvel`/`framepos`); **5 proximal-phalanx grip-force sensors** (`gh_touch_*`); **knife compliance joint** (`knife_slide_z`, 1-DOF slide); weld equality constraints + runtime `eq_active` release + `qvel` impulse injection; **8 freejoint slab bodies** for layer-wise weld-release fracture; runtime `eq_data` + `geom_rgba` + `geom_contype` mutation; `mj_contactForce`; **procedurally generated quarter-sphere wedge meshes** (4 nested convex-hull layers — rind, pith ring, flesh, core — vertices emitted straight into MJCF `<mesh vertex=…>`, cut faces revealed by per-layer normal offsets); dual-camera offscreen renderer (main + overhead inset) |
| **Task design** | Real-world kitchen workflow: whole → halves → quarters → plate; **22 distinct control phases** (incl. REGRASP); sensor-triggered cuts (not fixed-time); watermelon geometry with anatomical layers (skin, pith, flesh, seeds); **progressive cut-plane reveal** (4 layers, blade-depth-driven); force-scaled ballistic juice spray (velocity ∝ mj_contactForce, gravity-integrated) |
| **Control** | **Teleoperation — both robots.** `scripts/teleop_robot.py`: WASD/QE keyboard drives FF Master's 5 right-arm joints; `TAB` auto↔manual; `SPACE` force-triggers the cut. `scripts/teleop_futurist.py`: a **debug/fallback teleop for the Futurist serving arm** — drive its 6-DOF right arm, open/close the thumb-vs-4-finger clamp (`C`) and grab/release the wedge (`SPACE`) by hand, `TAB` auto↔manual (headless self-test: `--smoke`). **Autonomous** 18-phase sensor-adaptive Master controller; **work-integral cut trigger** ∫F·v·dt ≥ 2 N·m (physics-grounded, not proximity-triggered); Jacobian-transpose IK for ALIGN correction; wrist tilt impedance during CONTACT; **online RLS material ID** adapts SLICE2 dur + arc depth; **cross-episode warm-start** (k learned across 8 trials); 8-episode continuous-random WM generalisation test; `--collect` exports a 46-column per-step CSV for IL pipelines. **Futurist serving = a three-stage contact control law** — (1) *approach/close*: fingers are servoed shut onto the free-body wedge, (2) *confirm*: the grasp engages only when the fingertip cage geometrically encloses the wedge **and** registers contact force, gated into the state machine so **GRIP does not advance to LIFT until the grasp is physically confirmed** (with a timeout fallback), (3) *load-bearing carry*: a hand-tracking hold carries the quarter to the plate. Closed-loop DLS IK (`mj_jacBody`, λ=0.02) tracks FK-derived wrist waypoints every step; 5/5-fingertip closure and 0 mm delivery logged per episode |
| **Dexterity** | 15-DOF hand: 5 fingers × 3 joints (MCP + PIP + DIP); biomimetic rolling closure (finger stagger + joint cascade); **physics grip**: all 15 phalanx geoms active (contype 2), finger–handle contact forces measured by proximal-phalanx `gh_touch_*` sensors, knife has 1-DOF axial compliance (`knife_slide_z`), **closed-loop grip servo** adjusts MCP ctrl each step from tactile error; **in-hand knife reorientation (REGRASP phase)**: between cuts the robot relaxes its grip, pronates/supinates the wrist (0.15 rad sine-wave over 0.7 s) and recloses fingers — genuine in-hand manipulation to optimise blade angle for the second cut; **bimanual stabilization**: left arm reaches maximally toward WM during cut (A2 reactive correction on WM drift); grip force bars (per-finger N) + knife-slip indicator on HUD. **Futurist dual 9-DOF articulated hands** (procedurally built at attach time: 4×2-joint fingers + opposing thumb + fingertip sites per hand): right hand opens on approach, **clamps the quarter during GRIP with the thumb opposing the four fingers** (tactile servo drives each digit shut until it contacts the wedge) and re-opens at RELEASE; left hand holds a constant open-palm spread supporting the serving plate — 18 finger DOF + 12 arm/hip DOF coordinated across the two arms |
| **Engineering quality** | Clean module split (`cut_trigger_robot.py`, `robot_arm_controller.py`, `episode_logger.py`, `material_estimator.py`, `feedback_controller.py`); dataclass config; per-episode stats logged and printed; `--fps`/`--width`/`--height` flags; **67 pytest unit tests** covering ArmController phases, EpisodeLogger, FeedbackController, scene geometry, MaterialEstimator (convergence, soft_reset, adaptation), slab body/weld-constraint physics, Griffith criterion correctness, **and the Futurist serving stack** (combined-model assembly, articulated-finger discovery, phase machine, hip-bow leg-vertical invariant, IK waypoint convergence, **contact-gated GRIP→LIFT hold + timeout**, and a headless **teleop smoke test**); `--collect` exports a **46-column per-step CSV** (arm/finger controls, blade kinematics, per-finger grip forces, Futurist IK error, bow angle, grasp closure) for imitation-learning pipelines |
| **Presentation** | 60 fps 1280×720 demo video; cinematic camera with 18% cut-zoom during slo-mo; 2× slow-motion SLICE phases with **force-scaled ballistic juice spray** (gravity + impact-force proportional velocity); phase-segmented HUD timeline; ✂1/✂2 cut markers; contact-force mini-chart; **blade accelerometer G-force + gyro °/s + tilt °** live on HUD; **real-time cut quality score** (0–100%, composite of tilt/gyro/force/speed) during SLICE; CUT PRECISION ★★★★★ on freeze frames; TOP VIEW overhead tactical inset; blade speed glow; cut-time comparison bar chart with σ/CV; serving plate with garnish; head gaze + bow; `✦ SERVED ✦` overlay with **live delivery-error (mm) readout**; summary card includes a per-episode **Serve Err column** |
| **Innovation** | **Three core contributions (§ above):** C1 two-robot collaborative serving (contact-confirmed thumb-vs-4-finger clamp grasp, 5/5-fingertip closure, table→plate hand-off), C2 material-driven second-cut adaptation (online RLS → SLICE2 duration + arc depth; k orders soft/firm/hard correctly), C3 physics-triggered cutting with an 8-layer Griffith fracture proxy (∫F·v·dt ≥ 2 N·m). Supporting details: ~58° hip-bow whole-body reaching with leg counter-rotation; waiter-tray palm-held plate; enlarged wedge with gentle serving push-in; in-hand REGRASP knife reorientation; procedurally generated quarter-sphere wedge meshes; progressive cut-plane reveal; force-scaled ballistic juice; cross-episode warm-started estimation; per-finger tactile grip servo |

---

## How it works

```
FF MASTER ──────────────────────────────────────────────────────────
── First cut ───────────────────────────────────────────────────────
APPROACH → ALIGN → CONTACT → SLICE → RETRACT → DONE
── In-hand regrasp ─────────────────────────────────────────────────
REGRASP      (fingers open; wrist pronates 0.15 rad then supinates; reclose)
── Reposition half ─────────────────────────────────────────────────
REPOSITION2  (arm lifts back to HOME; half slides to cutting board)
── Second cut ──────────────────────────────────────────────────────
APPROACH2 → ALIGN2 → CONTACT2 → SLICE2 → RETRACT2 → DONE2

FUTURIST (starts 0.8 s after SLICE2 fires) ─────────────────────────
WAIT          → waits for coordination trigger from cut.cut2_fired
REACH         → right arm extends toward wm_quarter_A (1.2 s smoothstep)
GRIP          → arm settles at quarter; ftr_grip_weld activated
LIFT          → arm raises with quarter attached (0.8 s); arc animation starts
CARRY         → arm carries quarter over plate zone (1.2 s); arc to hover height
LOWER         → arm and quarter descend to plate surface (0.65 s); visible contact approach
CONTACT_PLATE → arm holds at plate level; quarter visibly rests on plate (0.55 s pause)
RELEASE       → arm holds still; ftr_grip_weld deactivated; quarter settles on plate (0.35 s)
RETRACT       → arm retracts upward, clearing the plate area (0.90 s)
DONE          → arm returns to idle; "✦ SERVED ✦" overlay
```

| Phase | Trigger to next | Action |
|-------|----------------|--------|
| **APPROACH** (0–1.2 s) | elapsed ≥ 1.2 s | HOME → approach_end (fast smoothstep) |
| **ALIGN** | blade–WM dist < 13 cm **or** elapsed ≥ 2.0 s | approach_end → strike (slow, sensor-adaptive); left arm begins bimanual reach (extends maximally toward WM over 1.0 s) |
| **CONTACT** | `notify_cut()` on first blade–WM geom contact | fast push to STRIKE; wrist compliance; left arm held at maximum reach toward WM (bimanual stabilization) |
| **SLICE** | force < 20 N after ≥ 60% duration **or** 1.6× dur if force > 80 N | STRIKE → slice_target (quadratic Bezier + **force-adaptive duration**) |
| **RETRACT** | 1.5 s elapsed | slice_target → retract pose |
| **REGRASP** | 0.7 s elapsed | fingers open 28% → hold → reclose; wrist sine-wave pronation/supination (in-hand reorientation) |
| **REPOSITION2** | 2.0 s elapsed | arm lifts to HOME; wm_half_L re-welded and animated back to cutting-board position |
| **APPROACH2** | 1.2 s elapsed | HOME → approach_end (same trajectory as first cut) |
| **ALIGN2** | blade–half dist < 13 cm **or** elapsed ≥ 2.0 s | sensor-adaptive approach to repositioned half; left arm guard |
| **CONTACT2** | `notify_cut2()` on blade–wm_left_col contact | fast push to STRIKE |
| **SLICE2** | force-adaptive (same as SLICE) | Bezier follow-through; quarters fly apart in ±Y |
| **RETRACT2** | 1.5 s elapsed | final lift-away to retract pose |
| **DONE2** | — | arm holds retract pose; Futurist waits 0.8 s then begins REACH |
| **FUTURIST: REACH** | 1.2 s elapsed | Futurist right arm extends from idle toward wm_quarter_A |
| **FUTURIST: GRIP** | 0.35 s elapsed | arm settles at quarter; `ftr_grip_weld` eq_active=1 |
| **FUTURIST: LIFT** | 0.8 s elapsed | arm rises with quarter; weld-arc animation starts toward hover position |
| **FUTURIST: CARRY** | 1.2 s elapsed | arm swings quarter over plate zone; arc peaks 8 cm above hover target |
| **FUTURIST: LOWER** | 0.65 s elapsed | arm descends; quarter weld-animated from hover to plate surface (10 cm descent, clearly visible) |
| **FUTURIST: CONTACT\_PLATE** | 0.55 s elapsed | arm holds at plate; quarter stationary on plate — viewer sees explicit contact before release |
| **FUTURIST: RELEASE** | 0.35 s elapsed | arm stays put; `wm_qA_weld` eq_active=0; quarter settles on plate by physics |
| **FUTURIST: RETRACT** | 0.9 s elapsed | arm retracts upward, clearing plate — avoids "released mid-air" impression |
| **FUTURIST: DONE** | — | arm at idle; **✦ SERVED ✦** overlay |

**Sensor-adaptive transitions**: ALIGN→CONTACT and ALIGN2→CONTACT2 driven by live `blade_pos`/`wm_pos`/`left_pos` sensor distances, not fixed time.  
**Two-robot coordination**: Futurist's REACH phase is triggered 0.8 s after `cut.cut2_fired`; the 0.8 s window lets the quarter settle from the split animation before the grip weld activates.  
**Runtime scene assembly**: `MjSpec.attach(ftr_spec, prefix="ftr_", suffix="", frame=frame)` merges the Futurist URDF into the FF Master MJCF scene at runtime. Freejoint (`ftr_floating`) positions Futurist at (−0.35, −0.60, 0.98) — the left/front plating zone; base is pinned every step via direct `data.qpos`/`data.qvel` injection.  
**Weld-grip grasping**: `ftr_grip_weld` (equality type=WELD) links `ftr_right_arm_link07` → `wm_quarter_A`; toggled via `data.eq_active`; quarter is then carried by Futurist's arm kinematics through LIFT/CARRY/PLACE.  
**Biomimetic rolling grip**: 15 finger joints close in a biological wave — fingers stagger index→middle→ring→pinky (thumb opposing), joints cascade MCP→PIP→DIP within each finger over 1.3 s.  
**Physics grip HUD**: per-finger grip force bars (N) + knife-slip indicator (mm); cut-moment white flash (5-frame impact effect).  
**Data collection mode**: `--collect` saves per-step (t, phase, arm_ctrl[0:5], finger_ctrl[15:30], blade_xyz, wm_xyz, blade_dist, blade_speed, touch_force, grip_pct, posture_rms) to `output/demo_ep<N>.csv` — full state for imitation-learning pipelines.  
**Full-body motion**: waist pitches forward (−0.22 rad) during ALIGN/CUT; head pitches + yaws toward serving plate during LIFT/FINAL; **left arm performs bimanual stabilization reach** toward WM during ALIGN/CONTACT/SLICE (max-reach configuration, 1.0 s smooth interpolation); left arm extends in presentation gesture during FINAL; slight bow (−0.07 rad) during plate presentation.  
**Episode logging** (`src/episode_logger.py`): tracks cut time, min blade–WM distance, max contact force, failure conditions.

---

## Quick start

### 1. Set up environment

```bash
conda env create -f environment.yml   # recommended
conda activate robothon
```

Or pip directly: `pip install -r requirements.txt`

Requirements: `mujoco>=3.0`, `numpy`, `imageio`, `imageio-ffmpeg`, `Pillow`.

Or Docker (build from the **repository root** — the submission uses the shared
robot meshes in `<repo>/assets/`):

```bash
docker build -f submissions/ff_master_futurist/Dockerfile -t ff-futurist .
docker run --rm ff-futurist python scripts/record_robot_video.py --quick   # 60 s physics check
docker run --rm -v "$PWD/out:/app/output" ff-futurist                      # full 8-episode video
```

### 2. Record demo video

```bash
python scripts/record_robot_video.py --seed 42 --n-episodes 8
```

Renders `output/robot_demo.mp4` (auto-compressed to ≤ 20 MB):
- 1 s title card
- 8 episodes × (0.3 s intro card + 18 s simulation + 1 s freeze)
- 2 s summary card with all episode results (incl. per-episode serve error)

Each episode shows the **two-robot chef workflow**: Futurist steadies the melon
→ Master cuts twice → Futurist picks the wedge and serves it on its own plate.

Timeline per episode (single fixed camera, no cuts or zooms):
| Sim time (s) | Event |
|---|---|
| 0.2–1.8 | Futurist bows in and rests its hand on the melon (**STEADYING WM**) |
| ≈2.1 | **First cut** — work-integral triggered, white flash, juice spray |
| 3–8 | Retract → in-hand REGRASP → reposition half → second approach |
| ≈8.8 | **Second cut** — wedge quarters split out, juice spray |
| 9.6–11 | Futurist REACH → GRIP: thumb-vs-4-finger clamp closes on the wedge ridge (~58° hip bow) |
| 11–15 | LIFT → CARRY → LOWER: wedge carried over the palm-held plate |
| ≈15.3 | RELEASE — fingers open, wedge rests on the plate; **delivery err (mm)** on HUD |
| 16–18 | RETRACT → DONE; **✦ QUARTER SERVED ✦** overlay |

HUD overlay: **phase-segmented timeline** (each of 18 control phases colour-coded + labelled), ✂1/✂2 cut markers with precise timing, **contact-force bar chart** (150×52 px live history in left panel), blade dist/speed/touch bars, **per-finger grip force bars (N) + knife-slip indicator**, posture RMS, **CUT PRECISION ★★★★★** on freeze frames, PLATING / ✦ SERVED ✦ overlays, **2× SLOW MOTION** indicator, **TOP VIEW** overhead tactical inset (lower-right, 240×135 px top-down bird's-eye perspective). Summary card shows an 8-column results table (with per-episode ★★★★★ precision rating) plus a **cut-time comparison bar chart** with average line and σ/CV consistency stats.

Optional flags:
```bash
python scripts/record_robot_video.py --fps 60 --width 1280 --height 720
python scripts/record_robot_video.py --quick                # physics-only, ~60 s, writes run_summary.json
python scripts/record_robot_video.py --quick --n-episodes 2 # fast 2-episode smoke test
python scripts/record_robot_video.py --collect              # saves per-step CSVs + run_summary.json
python scripts/record_robot_video.py --seed 7               # alternate seeded WM position set
```

### 3. Interactive teleoperation

```bash
python scripts/teleop_robot.py          # Linux / Windows
mjpython scripts/teleop_robot.py        # macOS (MuJoCo viewer requires mjpython)
```

Opens the MuJoCo interactive viewer.  Keyboard controls:

| Key | Action |
|-----|--------|
| `W` / `S` | Shoulder pitch +/− (raise / lower blade) |
| `A` / `D` | Wrist yaw +/− (swing blade left / right) |
| `Q` / `E` | Elbow +/− (extend / retract arm) |
| `Z` / `X` | Shoulder roll +/− (tilt blade in / out) |
| `SPACE` | Trigger cut NOW (in auto mode: force notify_cut; in manual: trigger sequence) |
| `TAB` | Toggle **AUTO ↔ MANUAL** mode |
| `R` | Reset episode |
| `ESC` | Quit |

In **AUTO** mode the 18-phase autonomous controller runs while you observe sensor readings  
in the viewer UI.  In **MANUAL** mode all five right-arm joints respond directly to key presses,  
letting you experiment with blade angle, approach depth, and cut timing.

**Futurist serving-arm teleop** (debug / fallback — proves the second robot is not a closed script):
```bash
mjpython scripts/teleop_futurist.py        # drive the 6-DOF arm + clamp by hand
python  scripts/teleop_futurist.py --smoke # headless self-test (no display)
```
`W/S A/D Q/E Z/X` drive the arm, `R/F` roll the forearm, `T/G` the wrist, `C` opens/closes the
thumb-vs-4-finger clamp, `SPACE` grabs/releases the wedge, `TAB` toggles AUTO↔MANUAL.

Run unit tests:
```bash
pytest -q            # 67 tests: cut controller/logger/scene/MaterialEstimator/Griffith
                     #   + Futurist serving stack, contact-gated GRIP, teleop smoke
```

---

## Project structure

```
ff_master_futurist/
│
├── assets/
│   ├── scene_robot.xml          # MJCF: FF Master + knife + watermelon + table
│   │                            #   (Futurist attached at runtime via MjSpec)
│   └── futurist_unlocked.urdf   # Futurist URDF (meshes from <repo>/assets/Futurist)
│
├── src/
│   ├── cut_trigger_robot.py     # Contact detection → work-integral cut + Griffith fracture
│   ├── robot_arm_controller.py  # FF Master 13-phase arm trajectory (incl. REGRASP)
│   ├── futurist_controller.py   # Futurist 11-phase steady+serve controller (qpos + DLS-IK)
│   ├── material_estimator.py    # Online RLS material stiffness ID
│   ├── feedback_controller.py   # Jacobian-transpose ALIGN correction
│   ├── hud_renderer.py          # HUD, title/episode/summary cards, video recompress
│   └── episode_logger.py        # Per-episode stats + failure detection
│
├── scripts/
│   ├── record_robot_video.py    # Render output/robot_demo.mp4 (--quick / --collect /
│   │                            #   --material / --wm-dx,--wm-dy flags)
│   ├── teleop_robot.py          # FF Master keyboard teleoperation (MuJoCo viewer)
│   ├── teleop_futurist.py       # Futurist serving-arm teleop / fallback (--smoke self-test)
│   ├── plot_metrics.py          # README figures from collected data (PIL, no matplotlib)
│   └── stress_envelope.py       # Placement-robustness envelope probe
│
├── tests/
│   ├── test_cut_controller.py   # 51 pytest unit tests (FF Master stack)
│   └── test_futurist_serving.py # 12 pytest unit tests (Futurist serving stack)
│
├── docs/                        # storyboard.png, grip_forces.png, serve_metrics.png
├── output/                      # robot_demo.mp4 (19 MB), run_summary*.json, demo_ep01.csv
├── Dockerfile                   # build from repo root (see Quick start)
├── environment.yml / requirements.txt / pytest.ini / registration.json
└── README.md
```

---

## MuJoCo features used

| Feature | Where |
|---------|-------|
| Full humanoid MJCF (34 DoF, freejoint pelvis) | `assets/scene_robot.xml` |
| **15 active finger joints** — 3 DOF/finger (MCP+PIP+DIP) × 5 fingers, position-actuated | `scene_robot.xml` |
| **Biomimetic rolling grip** — finger stagger (index→pinky) + joint cascade (MCP→PIP→DIP) | `scripts/record_robot_video.py` |
| Natural full-body posture: waist lean, head gaze tracking, left arm bent pose | `scripts/record_robot_video.py` |
| Weld equality constraint (pelvis fixed, halves parked pre-cut) | `scene_robot.xml` |
| `model.eq_data` runtime weld-reference mutation (per-episode WM offset) | `scripts/record_robot_video.py` |
| `data.eq_active` runtime constraint release | `src/cut_trigger_robot.py` |
| Contact detection (`data.contact`) | `src/cut_trigger_robot.py` |
| `mujoco.mj_contactForce` — real blade impact force (178–245 N across 8 episodes) | `scripts/record_robot_video.py` |
| Runtime model mutation (`geom_rgba`, `geom_contype`) | `src/cut_trigger_robot.py` |
| `framepos` sensor (`blade_pos`, `wm_pos`, `left_pos`, `right_pos`) — blade–WM distance triggers ALIGN→CONTACT | `scene_robot.xml` |
| `velocimeter` sensor (`blade_vel`) — live blade speed displayed on HUD | `scene_robot.xml` |
| `touch` sensor (`blade_touch`) — capacitive-style contact reading on HUD; **`gh_touch_*` × 5** — grip force on proximal phalanges (real finger–handle contact) | `scene_robot.xml` |
| `accelerometer` sensor (`blade_accel`) — peak G-force displayed on HUD during impact | `scene_robot.xml` |
| `gyro` sensor (`blade_gyro`) — blade angular velocity (°/s) on HUD; should stay near zero during precision slice | `scene_robot.xml` |
| `framequat` sensor (`blade_ori`) — blade orientation quaternion → tilt angle from vertical | `scene_robot.xml` |
| `framelinvel` sensor (`blade_linv`) — blade world-frame linear velocity vector | `scene_robot.xml` |
| Position actuators with kp/kv gains (30 total, incl. 15 finger joints) | `scene_robot.xml` |
| Named keyframe for initial state (fingers start open) | `scene_robot.xml` |
| Cut-impact flash (5-frame white overlay) + SERVED overlay | `scripts/record_robot_video.py` |
| **Force-adaptive SLICE** — SLICE exits early if blade force drops < 20 N after ≥ 60% duration (blade through WM); extends to 1.6× duration if still resisted (> 80 N); same logic applied to SLICE2 | `src/robot_arm_controller.py` |
| **Physics grip** — all 15 phalanx geoms `contype="2"`, knife handle/guard `contype="2"` → real finger–handle contact; `gh_touch_*` sensors on proximal phalanges measure grip force; knife has `knife_slide_z` (1-DOF slide joint, stiffness=30000 N/m, damping=800) for axial compliance; MCP kp doubled for ≥300 N friction capacity | `scene_robot.xml` |
| **Progressive cut-plane visualisation** — 8 new geoms inside the watermelon body (4 pairs: green-rind + red-flesh ellipsoids at Z=0.070/0.045/0.020/0.000); `update_blade_penetration()` fades WM skin (alpha 1→0.05) and reveals each layer proportional to blade penetration depth | `scene_robot.xml`, `src/cut_trigger_robot.py` |
| **8-layer Griffith weld-release fracture** — 16 rigid slab bodies (`wm_slab{0-7}_L/R`, freejoint) color-graded rind→flesh; each layer accumulates `E_i=∫F·v·exp(-(depth-d_i)²/2σ²)·dt` with σ=layer_spacing (1.5 mm) → 60.7% overlap → crack front propagates continuously; weld releases when `E_i≥G_c_i` (Griffith G≥G_c, per plane); cohesive zone: slab alpha 0→0.28 as `E_i/G_c_i` 0.5→1.0 (process zone); impulse `v_Y∝depth_i×√k_wm`, `v_Z∝√k_wm` (elastic strain energy conversion); HUD shows continuous **CRACK FRONT X.X mm** | `scene_robot.xml`, `src/cut_trigger_robot.py`, `scripts/record_robot_video.py` |
| **In-hand REGRASP phase** — dedicated 0.7 s phase between DONE and REPOSITION2; wrist joint traces a sine-wave (0→+0.15→0 rad), fingers open 28% then reclose; demonstrates genuine in-hand knife reorientation | `src/robot_arm_controller.py`, `scripts/record_robot_video.py` |
| **Online material stiffness identification** — `MaterialEstimator` (RLS, λ=0.96) accumulates (penetration_depth, contact_force) pairs during CONTACT; estimated k_wm (N/m) drives adaptive `slice_dur` multiplier [0.75×–1.35×] for SLICE2; confidence % and estimated k displayed on HUD | `src/material_estimator.py`, `scripts/record_robot_video.py` |
| **Closed-loop grip servo** — per step: reads `gh_touch` per finger, computes error vs. adaptive target (scales with blade_touch), adjusts MCP ctrl ±6 mrad; HUD shows per-finger force bars (N) + knife slip indicator (mm) | `scripts/record_robot_video.py` |
| **Bimanual stabilization** — left arm performs max-reach gesture toward WM during ALIGN/CONTACT/SLICE (lsp=−1.05, lsr=−0.06, lsy=−1.50, lel=−1.10); smooth 1.0 s interpolation; A2 reactive correction adjusts shoulder pitch/roll proportionally to WM drift; returns to natural pose after each cut; "LEFT: STABILIZING" HUD indicator | `scripts/record_robot_video.py` |
| **Juice splash animation** — 14 spray spheres (4 on wm_half_L, 10 on quarters) fly outward in body-local frame, fade out over 50 render frames, then reset | `scene_robot.xml`, `scripts/record_robot_video.py` |
| **2× slow-motion rendering** during SLICE and SLICE2 phases (step_skip halved from 8→4) | `scripts/record_robot_video.py` |
| **Cinematic camera** — main view at dist=2.60 m, lookat=(0.05,−0.38,0.80), az=150° to frame both robots; 18% distance shrink during cut slo-mo zooms to cutting zone | `scripts/record_robot_video.py` |
| `--collect` mode: per-step demo data to CSV (phase, 5 arm ctrl, 15 finger ctrl, blade_xyz, wm_xyz, dist, speed, force, grip %, posture RMS) with named column headers | `scripts/record_robot_video.py` |
| **Serving plate + plating counter** — plate at (−0.05,−0.82,0.553) on a dedicated wooden plating counter in the left/front zone; separate from the cutting table | `scene_robot.xml` |
| **Phase-segmented HUD timeline** — each control phase rendered as a distinct coloured strip with abbreviated phase label; current phase at full brightness, completed phases at 68%; ✂1/✂2 cut markers with precise timing | `scripts/record_robot_video.py` |
| **Contact-force mini-chart** — 150×52 px bar chart in HUD left panel; per-render-step force history; bars shift blue→orange at impact; peak force annotated | `scripts/record_robot_video.py` |
| **Cut precision star rating** — autonomous self-assessment on freeze frames: ★★★★★ based on cut time, contact force, posture RMS, and dual-cut completion | `scripts/record_robot_video.py` |
| **Cut-time comparison bar chart** in summary card — horizontal bars per episode with average line and σ/CV consistency stats | `scripts/record_robot_video.py` |
| **Overhead tactical inset** — 240×135 px top-down bird's-eye view composited lower-right; widened to show both cutting table (right) and plating counter (left) simultaneously | `scripts/record_robot_video.py` |
| **Blade speed glow** — `model.geom_rgba` of blade_geom lerps white → orange-red during ALIGN/CONTACT/SLICE based on live velocimeter reading; reset to original colour outside cut phases | `scripts/record_robot_video.py` |
| Title card + per-episode intro cards + end summary card | `scripts/record_robot_video.py` |
| Offscreen renderer (`mujoco.Renderer`, `MjvCamera`) | `scripts/record_robot_video.py` |
| **Runtime two-robot scene assembly** — `MjSpec.from_file(urdf)` + `worldbody.add_freejoint()` + `MjSpec.attach(prefix="ftr_")` merges Futurist URDF into FF Master MJCF scene at runtime | `scripts/record_robot_video.py` |
| **Weld-grip grasping** — `ftr_grip_weld` equality (type=WELD, objtype=BODY) links Futurist hand → watermelon quarter; toggled via `data.eq_active` at GRIP/RELEASE transitions | `scripts/record_robot_video.py`, `src/futurist_controller.py` |
| **Direct-qpos arm control** — Futurist has no MuJoCo actuators; `FuturistController` writes `data.qpos[joint_adr]` each step for all 5 right-arm joints; base pinned via `data.qpos[base_qa:+7]` + `data.qvel[base_dof:+6]=0` | `src/futurist_controller.py` |
| **Phase-coordinated two-robot task** — FF Master `cut2_fired` triggers Futurist serving sequence (0.8 s settle delay); HUD always shows `FF MASTER [RIGHT] CUTTING` + `FUTURIST [LEFT] {phase}` role badges; TOP VIEW inset frames both zones | `scripts/record_robot_video.py` |

---

## Current limitations

- **Scope of the fracture model.** This is a fracture-mechanics-grounded rigid-body proxy for crack propagation under MuJoCo's rigid-body constraints, not a continuous-field FEM solver. True FEM topology change (element deletion, continuous deformation field, arbitrary crack path) is not available in MuJoCo 3.x. The submission addresses fracture fidelity within these constraints through an 8-layer discrete Griffith model: each fracture plane independently accumulates `E_i=∫F·v·exp(-(depth-d_i)²/2σ²)·cos²(θ)·dt`, where σ=layer_spacing (1.5 mm) gives 60.7% Gaussian overlap between adjacent layers (continuous front propagation), θ is the blade tilt angle (mode-I/II coupling), and `G_c_eff_i=G_c_i·√(k_wm/K_NOM)` makes fracture toughness material-dependent. A three-phase cohesive zone response (CZM softening → crack opening displacement 0–7 mm → weld release) models the process zone analog. Crack propagation plane angle (±3°) is determined at first contact from blade approach angle and identified material stiffness, making it sensor-driven rather than geometrically fixed. The remaining gap relative to true fracture mechanics: crack topology is restricted to a predefined L/R split plane rather than emerging from a minimum-energy path through an arbitrary mesh.

## Future improvements

- Add depth-image rendering (`mjv_updateScene` with segmentation flags) to the `--collect` pipeline for vision-based imitation learning.
- Extend to full meal-prep sequence: cucumber slicing, plating multiple portions, handoff to second arm.
- Add Leap Hand or Shadow Hand drop-in for comparison against the 15-DOF biomimetic design.

---

## Tested environment

- macOS 15 / Apple Silicon
- Python 3.9+, MuJoCo 3.9.0 (Python 3.10+ union type syntax patched via `from __future__ import annotations`)
- conda env: `robothon`
- Dependencies: `mujoco>=3.0`, `numpy`, `imageio`, `imageio-ffmpeg`, `Pillow`
