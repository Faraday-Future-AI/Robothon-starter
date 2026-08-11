# Weft — bimanual deformable manipulation in MuJoCo

**Registration UUID:** `d4cf5b65-28b2-4001-a5ae-9ebde35dab99`

Two 6-DOF arms fold a cloth sheet. The sheet is a real MuJoCo `flex` body with
native 2D elasticity and self-collision — not a rigid proxy, not a particle
puppet — and whether the fold worked is decided by measuring the sheet, not by
the script reaching its last line.

Every entry currently on the leaderboard manipulates rigid bodies. This one does
not, and that shaped every decision below.

**Demo video:** [`demo.mp4`](demo.mp4) — 76 s, 1280×720, produced by
`python scripts/make_demo.py`. Five randomised episodes from three camera
angles, closing on the metrics those exact episodes measured.

```bash
pip install -r requirements.txt
python scripts/run_task.py --task fold --seeds 0 1 2 3 4   # run and measure
python scripts/make_demo.py                                # re-render the video
pytest                                                     # 12 tests, ~2 s
```

---

## Robot platform

A bimanual cell, **entirely generated from Python** — no meshes, no URDFs, no
model-zoo download. `pip install mujoco numpy` is the whole dependency list for
running and scoring a task.

- **2 × 6-DOF arms**, serial 6R (pan, lift, elbow, wrist pitch, wrist roll) with
  a parallel-jaw gripper, mounted either side of a bench. Position-actuated;
  every command goes to `data.ctrl`, never to `data.qpos`.
- **Cloth**: 11×11 `flexcomp` grid, 26 cm square, 363 DOF, native 2D elasticity
  (`young=8e3`, `poisson=0.3`, `thickness=1.5e-3`, `elastic2d="both"`) with
  self-collision enabled.
- **Contact-rich throughout**: jaw-vs-fabric, fabric-vs-bench, fabric-vs-fabric.

Building the arm rather than importing one was a deliberate trade. It costs the
"recognisable robot" credit, and buys a scene where link lengths, joint limits,
gains and the cloth are all one file of numbers — and an install that cannot
break on a missing asset.

## Task goal

**Fold a 26 cm sheet in half**, near edge onto far edge.

Rigid pick-and-place has a closed-form answer: solve IK, close the gripper,
move. The object's configuration is six numbers and the gripper determines all
six. Here the sheet has **363 degrees of freedom and the grippers directly
control four of them**. Where the crease forms, how the free half falls, whether
the layers stack or slide — all of it is decided by contact and elasticity
between the waypoints. Nothing scripts the crease into place.

## Technical approach

```
weft/mjcf.py     scene generation — arms, cloth, table, cameras
weft/robot.py    damped least-squares IK, jaw control, grasp constraints
weft/cell.py     motion primitives: plan a Cartesian path, follow it
weft/metrics.py  every success criterion, read off the physics state
weft/record.py   offscreen render to MP4
weft/tasks/      the fold scenario
```

**Grasping a sheet.** A parallel jaw cannot pinch a zero-thickness flex vertex
in a way that holds — the contact patch is a point and the vertex slides out
under any lateral load. As every cloth sim does, we attach the vertex to the
gripper with a constraint: one weld per (gripper, boundary vertex) pair is
declared inactive at compile time, and on grasp the *current* relative pose is
written into `eq_data` before activation, so the cloth is held where it actually
is rather than snapped to a pose baked in at compile time. Inactive equalities
never enter `nefc`, so 80 of them cost nothing at runtime.

**Motion.** Cartesian paths are sampled to a few waypoints, each solved by IK
seeded from the previous solution (so the arm stays on one elbow branch), then
interpolated in joint space. Running one IK increment per physics step instead
ties the arm's speed to the servo gains — measured roughly 4× slower than the
arm can actually move.

**The fold trajectory is an ellipse, and it has to be.** Only half the sheet's
width of fabric connects a grasped corner to the fold line, so carrying that
corner to an apex higher than the half-width demands material that does not
exist: an apex 0.20 m above a 0.13 m half-width measured **80% peak stretch** —
the sheet was being hauled taut, not folded. The sweep is an ellipse with full
reach in y (so the edge lands on target) and a flattened 0.75 semi-axis in z, so
every point is within reach of the fabric available. Peak stretch drops to
single digits.

**Closed loop on measured cloth state.** The sweep ends by reading where the
carried edge actually landed, comparing against where the far edge actually is,
and taking out the residual. Open-loop the edge lands ~46 mm short every time —
the far half gets dragged a few mm, and the welded vertex sits at whatever
offset it was grabbed at. Two correction passes bring `fold_error` from 0.046 m
to 0.009 m.

## Core features

| | |
|---|---|
| Deformable physics | MuJoCo `flex` with native 2D elasticity + self-collision |
| Bimanual control | 2 × 6-DOF, damped least-squares IK with random restarts |
| Grasping | constraint-based cloth pinch, pose captured at grasp time |
| Closed loop | corrections computed from measured vertex positions |
| Verification | 3 physics-derived metrics, thresholds fixed before the run |
| Episode randomisation | sheet position ±15 mm, stiffness ±25% |
| Reproducibility | zero external assets; 12 tests; deterministic IK |
| Video | offscreen render, no display needed, produced by the task code |

## Highlights

**Success is measured, not asserted.** A deformable demo is unusually easy to
fake — a cloth that looks folded from the demo camera may be a crumpled heap
seen from a flattering angle. So no task here succeeds because a script
finished:

| measured | threshold | what it catches |
|---|---|---|
| `fold_error` | < 0.045 m | mean distance from each vertex to the partner it should have landed on. A sheet dragged into a tidy pile scores badly however neat it looks. |
| `flatness` | < 0.060 m | vertical spread. A folded sheet is two layers thick; a heap is not. |
| `max_edge_strain` | < 0.12 | 99.5th-percentile *tension* across flex edges. Catches the cheat where a constraint hauls the sheet into place like a rubber band. |

Thresholds are fixed in `weft/tasks/fold.py` and are not tuned per episode.

**Result: 8/8 randomised episodes pass**, `fold_error` 0.0086–0.0330 m against a
0.045 m threshold, at ~2.9× realtime on one CPU core (Apple M5, no GPU).

### Engine findings

Five MuJoCo 3.11 behaviours that cost real time to find, documented because none
of them produce an error message that points at the cause.

**1. `<pin>` + `<elasticity>` segfaults on the second model compile.** Not an
exception — a hard crash of the process, on the *second* `MjModel.from_xml_*`
call, with either element alone being fine. Any harness that builds more than
one model in a process (i.e. every benchmark) dies. This project never pins;
cloth is anchored with equality constraints instead, which is what the grippers
need anyway.

```python
# reproduces: exits 139 on iteration 1
xml = """<mujoco><worldbody>
  <flexcomp name="c" type="grid" count="9 9 1" spacing=".045 .045 .045"
            pos="0 0 .5" dim="2" mass=".1" radius=".002">
    <elasticity young="1e4" poisson="0.3" thickness="1e-3" elastic2d="both"/>
    <pin id="0 8"/>
  </flexcomp></worldbody></mujoco>"""
for i in range(4):
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
```

**2. 2D elasticity is silently off by default.** `mujoco.elasticity.shell` no
longer exists in 3.11 — 2D/3D elasticity moved into the engine as
`<elasticity young poisson thickness elastic2d>`. `elastic2d` defaults to
`"none"`, so a flex with a Young's modulus set and no `elastic2d` **compiles
without complaint and has no elastic forces at all**. The tell is
`model.flex_stiffness` being all zeros. Valid values: `none | bend | stretch |
both`.

**3. Plugins are not auto-loaded by the Python bindings.** `libelasticity.dylib`
ships in the wheel but nothing loads it; `mujoco.mj_loadAllPluginLibraries(...)`
must be called before compiling any model that references a plugin.

**4. Cable composites create `count-1` bodies.** `count` is control points and
the composite builds one body per interval. Indexing to `count` fails to compile
with a message about an unknown element in an equality constraint, several
layers away from the actual mistake.

**5. Cable stiffness is scale-sensitive to a surprising degree.** At `bend=2e4`
a 0.7 m rope massing 0.21 kg behaves like a steel bar and will not sag under its
own weight at all. Floppy-but-stable is near `1e2`.

Two more measured limits:

- **Cloth vertex ordering is `k = iy + ny*ix`** — the second index varies
  fastest. The opposite assumption still names real vertices in plausible
  places, so the only symptom is reaching for the near corner and grasping the
  far one. Pinned against compiled geometry in `tests/test_cloth_index.py`.
- **Self-collision costs about half the step rate** (7.2× → 3.6× realtime here)
  and is not optional: without it a folded sheet passes through itself and both
  layers settle at the same height.

## Current limitations

Stated plainly rather than left for a reviewer to discover.

- **One task, not a suite.** A drape-over-an-obstacle scenario and a rope
  capstan-wrap scenario were both built and both cut. The drape reached 0.35
  top-face coverage against 0.75 for a sheet simply *dropped* on the block with
  no robot in the scene at all — the two-corner hold could not centre the fabric
  reliably. The rope wrap reached 1.6 turns, but the wrap sat ~5 cm clear of the
  post and anchored nothing under load. Neither shipped, rather than shipping a
  task that reports failure.
- **The policy is scripted**, not learned. It closes the loop on measured cloth
  state, but nobody trained it.
- **No dexterous hand.** Parallel jaws only, so the dexterity criterion does not
  really apply to this entry.
- **Flex vertices tunnel at impact speed.** A sheet dropped from 30 cm punches
  through the table. Nothing in the task moves that fast, but a harness that
  drops cloth needs a smaller timestep.
- **Stiff cloth is unstable at `dt=0.002`.** `young=1e5` diverges within 50 ms.
  The working range here is 6e3–3e4.
- **Workspace is bounded.** The far cross-body corner runs out of arm at about
  22 cm above the bench; `tests/test_reach.py` asserts the declared envelope.

## Future improvements

- Finish the drape task by holding the sheet at three points, or by pre-shaping
  the sag before the descent, so coverage beats the free-drop baseline.
- Add a real knot: the capstan wrap needs the standing end anchored *and* an
  orbit radius that keeps the rope on the post. The adversarial metric
  (`capstan_test`: load one end, restrain the other, measure slip) is the right
  check and is worth rebuilding around.
- Swap the parallel jaws for a multi-finger hand and re-run the fold — pinching
  fabric is exactly where finger count should pay off.
- Record (state, action) episodes to make this a data-collection environment
  rather than only a benchmark.

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                                  # 12 passed
.venv/bin/python scripts/run_task.py --task fold --seeds 0 1 2 3 4 5 6 7
.venv/bin/python scripts/make_demo.py --out out/weft_demo.mp4
```

CPU only. No GPU and no display required — rendering is offscreen. Tested on
macOS 15 (Apple silicon), Python 3.13, MuJoCo 3.11.0.

Built with Claude Code (Opus).
