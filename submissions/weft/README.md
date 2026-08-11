# Weft — bimanual deformable manipulation in MuJoCo

Two 6-DOF arms fold a cloth sheet. The sheet is a real MuJoCo `flex` body with
native 2D elasticity and self-collision — not a rigid proxy, not a particle
puppet — and whether the fold worked is decided by measuring the sheet, not by
the script reaching its last line.

Everything in the scene is generated from Python. There are no meshes, no URDFs,
no downloaded model zoo. Install is `pip install mujoco numpy`.

```bash
pip install -r requirements.txt
python scripts/run_task.py --task fold --seeds 0 1 2 3 4   # run and measure
python scripts/make_demo.py                                # render the video
pytest                                                     # 12 tests, ~2 s
```

Demo video: `out/weft_demo.mp4` (76 s, produced by `scripts/make_demo.py`).

---

## Why deformables

Rigid-body pick-and-place has a closed-form answer: solve IK, close the gripper,
move. The object's configuration is six numbers and the gripper determines all
six. A 26 cm cloth sheet in this scene has **363 degrees of freedom**, and the
two grippers directly control four of them. Everything that makes a fold a fold
— where the crease forms, how the free half falls, whether the layers stack or
slide — is decided by contact and elasticity between the waypoints.

That also makes it easy to fake, which is why the metrics below are adversarial
about it.

## The task

**Fold** — bring the near edge of the sheet onto the far edge.

| measured | threshold | why |
|---|---|---|
| `fold_error` | < 0.045 m | mean distance from each vertex to the partner it should have landed on. A sheet dragged into a tidy pile scores badly however neat it looks. |
| `flatness` | < 0.060 m | vertical spread. A folded sheet is two layers thick; a heap is not. |
| `max_edge_strain` | < 0.12 | 99.5th-percentile *tension* across flex edges. Catches the cheat where a constraint hauls the sheet into place like a rubber band. |

Thresholds are fixed in `weft/tasks/fold.py` and are not tuned per episode.
Each episode randomises the sheet's resting position (±15 mm) and stiffness
(±25%), so a policy cannot memorise one set of coordinates.

**Result: 8/8 randomised episodes pass**, `fold_error` 0.0086–0.0330 m against
a 0.045 m threshold, at ~2.9x realtime on one CPU core (Apple M5, no GPU).

## How it works

```
weft/mjcf.py     scene generation — arms, cloth, rope, table, cameras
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
ties the arm's speed to the servo gains — measured about 4x slower than the arm
can actually move.

**Closed loop.** The fold sweep ends with a measured correction: read where the
carried edge actually landed, compare against where the far edge actually is,
and take out the residual. Open-loop the edge lands ~46 mm short every time
(the far half is dragged a few mm by the sweep, and the welded vertex sits at
whatever offset it was grabbed at). Two correction passes bring `fold_error`
from 0.046 m to 0.009 m.

## Engine notes

Five things about MuJoCo 3.11 that cost real time to find. Documented because
none of them produce an error message that points at the cause.

**1. `<pin>` + `<elasticity>` segfaults on the second model compile.** Not an
exception — a hard crash of the process, on the *second* `MjModel.from_xml_*`
call, with either element alone being fine. Any harness that builds more than
one model in a process (every benchmark) dies. This project never pins; cloth is
anchored with equality constraints instead, which is what the grippers need
anyway.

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
`"none"`, so a flex with a Young's modulus set and no `elastic2d` compiles
without complaint and has **no elastic forces at all**. The tell is
`model.flex_stiffness` being all zeros. Valid values: `none | bend | stretch |
both`.

**3. Plugins are not auto-loaded by the Python bindings.** `libelasticity.dylib`
ships in the wheel but nothing loads it; `mujoco.mj_loadAllPluginLibraries(...)`
must be called before compiling any model that references a plugin.

**4. Cable composites make `count-1` bodies.** `count` is control points, and
the composite builds one body per interval. Indexing to `count` fails to compile
with a message about an unknown element in an equality constraint, several
layers away from the actual mistake.

**5. Cable stiffness is scale-sensitive to a surprising degree.** At
`bend=2e4` a 0.7 m rope with 0.21 kg of mass behaves like a steel bar and will
not sag under its own weight at all. Floppy-but-stable is near `1e2`.

Two more measured limits, in case they save someone a day:

- **Cloth vertex ordering is `k = iy + ny*ix`** — the second index varies
  fastest. The opposite assumption still names real vertices in plausible
  places, so the only symptom is reaching for the near corner and grasping the
  far one. Pinned in `tests/test_cloth_index.py`.
- **Self-collision costs about half the step rate** (7.2x → 3.6x realtime here)
  and is not optional: without it a folded sheet passes through itself and both
  layers settle at the same height.

## Things this does not do

Stated plainly rather than left for a reviewer to discover.

- **One task, not a suite.** A drape-over-an-obstacle scenario and a rope
  capstan-wrap scenario were both built and both cut. The drape reached 0.35
  top-face coverage against 0.75 for a sheet simply dropped on the block with no
  robot at all — the two-corner hold could not centre the fabric reliably. The
  rope wrap reached 1.6 turns but the wrap sat ~5 cm clear of the post and
  anchored nothing under load. Neither was shipped rather than shipping a task
  that reports failure.
- **The fold policy is scripted, not learned.** It is closed-loop on measured
  cloth state, but it is not a policy anyone trained.
- **Flex vertices tunnel at impact speed.** A sheet dropped from 30 cm punches
  through the table. Nothing in the task moves that fast, but a harness that
  drops cloth needs a smaller timestep.
- **Stiff cloth is unstable at `dt=0.002`.** `young=1e5` diverges within
  50 ms. The working range here is 6e3–3e4.

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                                  # 12 passed
.venv/bin/python scripts/run_task.py --task fold --seeds 0 1 2 3 4 5 6 7
.venv/bin/python scripts/make_demo.py --out out/weft_demo.mp4
```

Runs on CPU. No GPU, no display required — rendering is offscreen. Tested on
macOS 15 (Apple silicon) with Python 3.13 and MuJoCo 3.11.0.

Built with Claude Code (Opus).
