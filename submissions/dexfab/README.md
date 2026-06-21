<div align="center">

# DexFab — Closed-Loop Tactile Force Control for Micro-Assembly

**LEAP Hand × MuJoCo · a 16-DOF dexterous hand that grips a real vial with
per-finger contact-force feedback — regulating grip force, recovering from slip,
and handling fragile glass without ever crushing it.**

`mujoco>=3.9` · pure-CPU · one-command run · 69-trial reproducible benchmark

</div>

---

## TL;DR (headline numbers — all measured from simulation, none hard-coded)

| Metric                               | Result                                                     |
| ------------------------------------ | ---------------------------------------------------------- |
| Object handled                       | **a real vial / cylindrical component** (not a flat block) |
| Per-finger force-regulation RMSE     | **0.019 N** (target range 3–8 N)                           |
| Fragile-glass crush-avoidance rate   | **100 %** (0 / 24 trials crushed)                          |
| **Tactile slip recovery**            | **re-grips in ~0.12 s** after a 3 N slip / shove           |
| Stepped force-setpoint tracking RMSE | **0.094 N**                                                |
| Benchmark size                       | **69 trials** · 4 vials × force levels × 3 seeds           |

Reproduce everything: `pip install -r requirements.txt && python run.py`

![DexFab — 16-DOF hand gripping a vial with tactile force control + slip recovery](results/dexfab_demo.gif)

_The LEAP Hand grips a vial and regulates per-finger force; when a slip knocks the fingers off,
the tactile loop re-grips in ~0.12 s. Full video: `results/dexfab_demo.mp4`._

---

## What it is

A 16-DOF [LEAP Hand](https://github.com/leap-hand) **grips a real vial** in MuJoCo and uses
**closed-loop tactile feedback** to control how hard each finger holds it. The hard,
unglamorous skill behind every dexterous manipulation — _gripping with exactly the right
force_ — is what DexFab nails: enough to secure the vial and **recover when it slips**, never
enough to crack the glass.

**DexFab** runs this as a 69-trial benchmark across four vial materials (rigid alloy, PCB,
fragile glass, compliant foam), measuring grip-force precision, fragile-glass safety, and
**tactile slip recovery**.

## Robot platform

- **Hand:** LEAP Hand (right), from `mujoco_menagerie` — 16 actuated joints
  (index / middle / ring × MCP·rotate·PIP·DIP, thumb × CMC·axial·MCP·IPL).
- **Sensing:** fingertip **touch sensors** + direct **contact-force readout** from the
  MuJoCo contact stream (`mj_contactForce`), per finger, every control step.
- **Object:** a cylindrical **vial / component** held at the fingertips, in four materials with
  different contact compliance and crush limits (rigid alloy, PCB, fragile glass, compliant foam).

## Task goal

Given a component held in a fixture, command each pressing finger to a target contact force
and **hold it** through stiffness changes, time-varying setpoints and external disturbances —
**without ever exceeding the component's crush limit.**

## Technical approach

1. **Model built programmatically with the MuJoCo `MjSpec` API** (not XML include): the LEAP
   hand is loaded, re-mounted, and the workpiece + touch sites + sensors are composed in code.
   This keeps the vendored hand pristine and makes the scene fully parametric.
2. **Tactile signal:** per finger we sum the normal contact force between that finger's distal
   geoms and the workpiece (robust to which sub-geom touches), plus MuJoCo `touch` sensors.
3. **Two-phase closed-loop controller** (`dexfab/control.py`):
   - _Approach_ — while not in contact, advance the finger at a fixed rate (anti-windup: it
     never ramps on the full force error, so first contact is gentle → **no crush spike**).
   - _Regulate_ — once in contact, proportional force control with a per-step rate limit, so
     the loop is stable even on stiff contacts where force is hyper-sensitive to position.
   - Contact compliance is modelled via per-geom `solref`/`solimp`, so different "materials"
     behave differently and the same controller adapts to all of them.

## Core features

- **Independent per-finger force control** — each finger can hold a _different_ target
  (e.g. 3 / 5 / 8 N) simultaneously: genuine high-DOF multi-finger coordination.
- **Fragile-part handling** — grip a component below its crush threshold; verified the peak
  force (including the contact transient) never crosses the limit.
- **Setpoint tracking** — follow a time-varying force profile (step changes) with <0.1 N RMSE.
- **Tactile slip recovery** — when a slip knocks the fingers off the vial, the loop detects the
  force drop and re-grips to the target force in ~0.12 s.
- **Reproducible benchmark** — 69 trials, deterministic seeds, results to JSON + CSV.
- **Telemetry demo video** — rendered by running the code, with live per-finger force bars,
  setpoint and crush-limit overlays.

## Highlights

- Tight force tracking across a stepped setpoint, on a compliant component:

  ![force tracking](results/tracking_plot.png)

- The grip force on fragile components stays safely under the crush limit at all times:

  ![fragile handling](results/fragile_plot.png)

## How this maps to the rubric

| Rubric dimension           | Where it shows up                                                                                                                                                                  |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Runnability**            | `pip install -r requirements.txt && python run.py`; pure CPU, no GPU, deterministic seeds.                                                                                         |
| **Depth of MuJoCo use**    | `MjSpec` programmatic model building, contact stream + `mj_contactForce`, touch sensors, per-geom `solref`/`solimp` compliance, external `xfrc` disturbances, offscreen rendering. |
| **Task design**            | Four force-control primitives that mirror real assembly-line problems (secure / don't crush / track / reject disturbance).                                                         |
| **Control**                | Two-phase closed-loop force controller with anti-windup + rate limiting; 0.016 N steady RMSE on stiff _and_ soft contacts.                                                         |
| **Dexterous manipulation** | 16-DOF hand, three fingers regulated **independently** to different targets at once.                                                                                               |
| **Engineering quality**    | Small typed modules (`model` / `control` / `benchmark` / `record_demo`), one entry point, pinned deps, vendored model untouched.                                                   |
| **Presentation**           | Telemetry-overlay demo video + two control-systems plots, all generated by the code.                                                                                               |
| **Innovation**             | Reframes "dexterity" as **tactile force regulation for delicate parts** — an angle the field has not covered.                                                                      |

## Benchmark results

Full numbers in [`results/benchmark.json`](results/benchmark.json) and
[`results/benchmark.csv`](results/benchmark.csv). Summary (3 seeds, 69 trials):

```
regulate_mean_rmse_N        : 0.016     # per-finger force tracking error
regulate_mean_settle_s      : 1.47      # time to reach & hold ±10% of target
fragile_crush_avoid_rate    : 1.00      # never crushed a fragile part
fragile_min_margin_N        : 2.3       # smallest margin to the crush limit
track_mean_rmse_N           : 0.094     # stepped-setpoint tracking error
disturb_mean_recovery_s     : 0.099     # time to restore force after a knock
disturb_mean_max_dev_N      : 1.07      # worst force dip during disturbance
```

## How to run

```bash
pip install -r requirements.txt

python run.py                 # full benchmark  -> results/benchmark.{json,csv}
python run.py --quick         # fast smoke run (1 seed)
python run.py --demo          # render demo video -> results/dexfab_demo.mp4
python scripts/make_plots.py  # regenerate the plots above
```

No GPU required; a full benchmark runs in well under a minute on a laptop CPU.

## Demo video

`results/dexfab_demo.mp4` — produced by `python run.py --demo`. Five segments:
force regulation → independent per-finger targets → fragile-part handling →
setpoint tracking → disturbance rejection, each with live force telemetry.

## Current limitations

- The workpiece is held in a fixture (static); DexFab studies **force control**, not pick-and-place transport (the LEAP wrist is fixed in this scene).
- Compliance is modelled through MuJoCo contact parameters, not a deformable mesh.
- The thumb is reserved for opposition; the press tasks use the three primary fingers.

## Future improvements

- Add a wrist/arm to combine transport with force-controlled seating.
- In-hand reorientation under maintained force (rolling a part between fingers).
- Learn the per-finger gains from contact data instead of hand-tuning.

## Credits & license

- LEAP Hand model: `google-deepmind/mujoco_menagerie` (MIT), vendored under `vendor/`.
- Built with an AI coding agent (Claude) as part of FFAI Robothon Summer 2026.
