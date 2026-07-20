# franka-stacking-data

## 1. Project name

**franka-stacking-data** — a submission for FFAI Robothon 2026.

## 2. Robot platform

**Franka Emika Panda** (7-DOF arm + 2-finger parallel gripper), vendored unmodified from the
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda)
(Apache-2.0) at `vendor/mujoco_menagerie/franka_emika_panda/`, matching the path convention used in
the starter repo's `model_catalog.json`.

## 3. Task goal

Autonomous 3-block stacking — built as a **dataset generator**, not a one-off demo. A scripted
policy picks up 3 randomized cuboid blocks and stacks them into a single tower, fully unattended,
across many episodes, producing a labeled dataset of outcomes (including *how* and *when* things
go wrong) for downstream ML use.

## 4. Technical approach

- **Simulation**: the vendored Panda's `panda.xml` included directly into a custom scene
  (`scenes/stacking_scene.xml`) that adds a table and 3 free-jointed blocks. The vendored
  `scene.xml`'s visual/asset/floor content is replicated inline rather than included — see
  *Current limitations* for why.
- **IK**: a small custom damped-least-squares Jacobian solver for the arm's 7 joints (no external
  IK dependency). The `home` keyframe's orientation is reused as a fixed top-down grasp pose
  throughout — confirmed that its local +Z axis points straight down in the world frame, so no
  separate orientation needs solving for.
- **Scripted policy per block**: approach → descend → close → lift-and-transport (one smooth
  diagonal move, not an L-shaped path) → descend → release → retract, with settle-and-verify
  checkpoints after grasping and before releasing.
- **Randomization**: applied by mutating the already-compiled model at runtime
  (`geom_size` / `geom_rgba` / `geom_friction`, and `qpos` for position) — no XML regeneration or
  model reload per episode.
- **Failure detection**: built on measurable simulation state — gripper-block contact for
  grasp/transit checks, position deltas for misplacement, and continuous position/orientation
  monitoring through the settling window (not a single end-of-episode check).
- **Logging**: one JSON (episode-level) + one compressed `.npz` (per-timestep) per episode.
- **Dependencies**: exactly `mujoco`, `numpy`, `imageio[ffmpeg]` — matching the starter repo's
  baseline with no additions.

## 5. Core features

- Fully scripted, autonomous 3-block stacking — no teleoperation, runs unattended in batches
- 4-factor per-episode randomization: block position, size, color, and a 2-way friction preset
  (`normal` / `low`)
- 6-label failure taxonomy with precise, step-indexed failure timestamps
- **Continuous post-settling-window stability monitoring** — checked every few steps through the
  full ~1.5s window after placement, not just once at the end — which is what makes
  `delayed_collapse` detectable with a precise `failure_timestep` at all
- Full per-timestep logging: arm joint positions/velocities, gripper state, control action, all 3
  object poses, and gripper-object contact forces

## 6. Highlights

- **`delayed_collapse` is empirically confirmed, not just implemented**: 9 occurrences across a
  250-episode validation batch, each with a stack that looked fine at placement and only toppled
  later in the settling window.
- All 6 taxonomy labels were observed in that same batch.
- Building this surfaced (and required fixing) several non-obvious MuJoCo behaviors worth calling
  out directly: `panda.xml`'s own `<compiler meshdir="assets">` silently stops applying once the
  file is pulled in via `<include>` from a different directory — worked around by handing MuJoCo
  the vendored meshes as an in-memory asset dictionary instead of fighting path resolution. The
  vendored `home` keyframe only carries values for the Panda's own 9 degrees of freedom, so
  applying it to the full 30-DOF scene (Panda + 3 free-jointed blocks) silently zeroed the blocks'
  positions unless corrected explicitly. And solving IK directly against the live simulation state
  was kinematically "teleporting" the arm mid-grasp — bypassing the real contact dynamics that
  keep a held object with the gripper — which dropped blocks that a smoother, scratch-copy-based
  IK solve held onto reliably.

## 7. Current limitations

- Overall episode success rate in the validation batch was **40.4% (101/250)**; `misplacement` (38.8%) and
  `drop_in_transit` (15.2%) are common outcomes, not rare edge cases.
- The `normal` / `low` friction presets are not yet cleanly separated: `delayed_collapse` occurred
  under both (5 low / 4 normal in the batch) rather than being an almost-exclusively-low-friction
  signal.
- Grasping a small, light block (50g) via a pure friction pinch has a narrower margin than
  expected — larger blocks in the randomized size range needed a stiffer gripper actuator (boosted
  4x from the vendored default) plus a higher friction preset to hold reliably through transport.
- Placing the 3rd (top) block is measurably harder than the 2nd, likely due to the taller,
  more-extended reach required.
- Stack location is fixed (not randomized); block orientation at spawn is always upright
  (identity quaternion).

## 8. Future improvements

- Further grip-reliability engineering — motion smoothing, gripper stiffness, and replacing an
  L-shaped lift-then-transport path with a single diagonal move each produced real, measured
  gains, but reliability (especially for the 3rd block) has more room to improve.
- Sharper friction-preset separation, so `delayed_collapse` becomes a reliably
  low-friction-specific signal rather than an occasional normal-friction event too.
- Randomize stack location and initial block orientation.
- Size-adaptive grip force instead of a single fixed actuator gain.

## 9. How to run

```bash
cd submissions/franka-stacking-data
pip install -r requirements.txt
# If pip refuses due to an "externally managed environment": use a virtualenv, or
# pip install -r requirements.txt --break-system-packages

# Headless rendering (no display / no GPU) needs the software rasterizer:
# Linux/Mac:
export MUJOCO_GL=osmesa
# If osmesa isn't already on the system: apt-get install -y libosmesa6-dev
# Windows (PowerShell):
$env:MUJOCO_GL = "osmesa"

# Sanity check: confirms the vendored Panda loads standalone, prints the
# real simulation timestep, and tests offscreen rendering
python scripts/verify_panda_load.py

# Generate a batch of episodes (episode-level records only, for speed;
# see src/episode.py's log_dir argument to also write full per-timestep
# .npz logs for every episode instead of just a sample)
cd src
python run_batch.py --start 0 --count 250 --out ../data/batch_results.jsonl

# Render a demo video from a single randomized episode -- pass different
# --seed values to land on different outcomes (see Section 10), and
# --episodes N to stitch N consecutive seeds into one clip
python render_demo.py --out ../demo.mp4 --seed 0
```

A handful of fully-logged sample episodes — one for each of the 6 outcome labels — are already
included at `data/sample_episodes/` so the data format can be inspected without running anything.

Note: developed and tested on Windows; the Linux commands above follow MuJoCo's standard headless-rendering setup but haven't been independently verified in that environment.
## 10. Demo video

See demo.mp4 in this folder — recorded from real, live runs of the submitted pipeline (via src/render_demo.py), not staged. It's four short labeled clips stitched together, one per outcome, in this order:

- SUCCESS — all 3 blocks stacked and stable through the full settling window
- DROP IN TRANSIT — the block loses gripper contact mid-carry, before reaching the stack
- MISPLACEMENT — the block reaches the stack location but settles too far from the intended target
- DELAYED COLLAPSE — the stack looks stable immediately after placement, then topples partway through the post-settling monitoring window; this is the system's signature failure case, discussed in Section 6

Each segment is labeled on-screen throughout with the outcome name.
