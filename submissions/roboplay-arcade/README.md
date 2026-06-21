<div align="center">

# RoboPlay Arcade

### A Franka Panda that plays — and scores itself at — a tabletop physics-games arcade

**Franka Emika Panda · 7-DOF + parallel gripper · fingertip touch + wrist force/torque sensors · MuJoCo**

`mujoco>=3.9` · pure-CPU · one-command run · 4 games · 40-trial benchmark · **tactile force sensing** · **closed-vs-open-loop ablation** · trajectory export · narrated demo

> **Judges, start here:** every score on screen — dominoes toppled, pins downed, millimetres to the
> cup, tiles stacked, **grip force in newtons** — is **measured from the simulation** (`mj_step`,
> `mj_contactForce`, touch/force sensors, body poses) as it runs. Nothing is `smoothstep(t)`, no object
> is teleported to follow the hand. Run `python run.py` and the scoreboard regenerates itself.

![the Panda playing all four games](results/gameplay.png)

![gameplay demo](results/demo.gif)

</div>

> _**v2 (supersedes [#183](https://github.com/Faraday-Future-AI/Robothon-starter/pull/183)).**
> Adds fingertip touch + wrist force/torque sensors and grasp-force telemetry (3.5 N, read from the
> contact stream), an explicit closed-loop-vs-open-loop ablation, and the gameplay visuals embedded
> above so the result is visible without running anything._

---

## Highlights / TL;DR (every number measured from physics — none hard-coded)

| Metric                | Result                                                                                                            |
| --------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Games the robot plays | **4** — Domino Topple, Ten-Pin Bowling, Mini-Golf Putt, Block Stacking                                            |
| Benchmark             | **40 trials** (4 games × 10 deterministic seeds)                                                                  |
| Overall arcade score  | **93.5 / 100** mean · **92 %** win rate                                                                           |
| Domino Topple         | one tap cascades **100 %** of the row (8–9 dominoes), 10/10 seeds                                                 |
| Ten-Pin Bowling       | mean **8.2 / 10** pins, **2/10** clean strikes, 10/10 strong rolls                                                |
| Mini-Golf Putt        | **7 / 10** sunk, mean **22 mm** from the cup                                                                      |
| Block Stacking        | mean tower **4.0 / 4** tiles (88 mm), 10/10 towers stood                                                          |
| Tactile force sensing | grasp force **3.5 N** (read from `mj_contactForce`); fingertip touch **1.8 N/finger**; wrist force/torque sensors |
| Control ablation      | closed-loop **beats** open-loop: stacking **100 % → 80 %**, putt-sink **70 % → 40 %** (blind)                     |
| Runtime               | full benchmark + ablation in **~80 s** on a CPU; no GPU                                                           |

Reproduce everything: `pip install -r requirements.txt && python run.py && python run.py --demo`

---

## Task goal (what it is)

**Make one Franka Panda autonomously play — and win — four tabletop physics games**, where each game
has a clear win condition and every score is measured from the running simulation, never scripted.

Most robot-manipulation benchmarks are grey boxes on grey tables. **RoboPlay Arcade** reframes the
same skills as **games** — the kind of physics you'd demo to a classroom. The Faraday Future-endorsed
**Franka Emika Panda** sits at an arcade table and autonomously plays four tabletop games, each with a
clear win condition and a score read straight out of the physics engine:

- **Domino Topple** — tip the first domino; the chain reaction does the rest.
- **Ten-Pin Bowling** — roll a ball down the lane and knock the pins.
- **Mini-Golf Putt** — putt a ball into a cup.
- **Block Stacking** — pick scattered tiles and build a tower.

It is memorable, it is visual, and — because each game is a genuine physics challenge scored from
the simulation — it is also a real manipulation benchmark and a **K-12 physics teaching tool**:
contact chains, momentum transfer, rolling friction, grasping and stability, all on one robot.

## Robot platform

- **Franka Emika Panda** (`vendor/mujoco_menagerie/franka_emika_panda/`, Apache-2.0), 7 torque-limited
  joints driven by **position servos** + a tendon-driven parallel gripper.
- Mounted in code on the play table; a **TCP site** is added between the fingers for inverse
  kinematics. The vendored robot XML is **never edited**.
- One robot, one gripper, four qualitatively different games — breadth of manipulation, not a trick.

## The four games

| Game                | What the arm does                                     | Physics on show                                     | Measured win condition                   |
| ------------------- | ----------------------------------------------------- | --------------------------------------------------- | ---------------------------------------- |
| **Domino Topple**   | closed-loop tip of the first domino, then lifts clear | multi-body **contact-chain** propagation            | fraction of the row past 45° tilt        |
| **Ten-Pin Bowling** | rolls a ball down the lane at the pins                | **momentum transfer**, ball + pin-to-pin collisions | pins past 40° tilt / knocked off spot    |
| **Mini-Golf Putt**  | strikes the ball _along_ the ball→cup line            | aimed striking + **rolling friction**               | ball's stopping distance to the cup      |
| **Block Stacking**  | picks scattered tiles, stacks a tower                 | **grasping**, placement precision, **stability**    | contiguous tower height after it settles |

## Core features

- **Four physics games on one Franka Panda**, each with a measured win condition.
- **Every score read from the running sim** (`mj_step`, `mj_contactForce`, body poses) — nothing
  scripted or teleported (the official starter examples animate `qpos` with `smoothstep`; this does not).
- **Programmatic MjSpec scene building** per game; the vendored robot XML is never edited.
- **Damped-least-squares IK** (`mj_jacSite`) reaching the whole tabletop to ~1 mm.
- **Closed-loop primitives**: measured-tilt domino tip, momentum swipe, visual-servo stacking with
  drift compensation.
- **40-trial deterministic-seed benchmark** (JSON + CSV), a **(state, action) trajectory export**, and
  a **live-telemetry demo video** — all produced by the code.

## Technical approach

1. **Programmatic scene (`scene.py`, MjSpec API).** The Panda is loaded, mounted on the table, given
   a TCP site, lights and an overhead camera — all in code. Each game module then drops its own props
   (dominoes / pins + ball / cup + ball / tiles) onto the same table and compiles a fresh model, so
   the vendored robot stays pristine and every layout is parametric and seed-jittered.

2. **Damped-least-squares IK (`robot.py`).** Cartesian goals are solved on a scratch `MjData` with
   `mj_jacSite`, keeping the gripper pointing down; the position servos then track the joint targets.
   Verified to reach the whole tabletop to ~1 mm.

3. **Closed-loop motion primitives.** `move_to` returns only when the _measured_ TCP arrives; `swipe`
   strikes with real momentum (no settling); `pick`/`place` grasp and stack. Two were essential to make
   the games robust and are genuinely closed on physics, not open-loop scripts:
   - **Dominoes** tip the first piece until its _measured tilt_ passes the balance point, then retract
     — so the cascade (not the arm) does the work, every time.
   - **Stacking** is a **visual servo**: the held tile is nudged until it actually sits over the column,
     a measured drift term keeps the tower vertical, and the next tile aims at where the last one
     _landed_ — so placement error never compounds.

4. **Scoring from the simulation (`engine.py`, `benchmark.py`).** Each game's score is computed only
   from measured state — tilt angles from `xmat`, pin displacement, ball-to-cup distance, tower tier
   heights. The benchmark replays every game over 10 deterministic seeds and writes JSON + CSV.

## How this maps to the rubric

| Rubric dimension        | Where it shows up                                                                                                                                                                                                                                                                                        |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Reproducibility**     | `pip install -r requirements.txt && python run.py`; pure CPU, deterministic seeds, vendored model, no missing assets.                                                                                                                                                                                    |
| **Depth of MuJoCo use** | MjSpec programmatic model building, free joints, tuned friction/contacts, `mj_jacSite` IK, `mj_objectVelocity`, **fingertip touch + wrist force/torque sensors (added in code, vendored XML untouched)**, `mj_contactForce` grasp-force read-out, contact-driven cascades & collisions, offscreen video. |
| **Task design**         | Four games, four clear win conditions, four distinct physics phenomena — fun _and_ a real manipulation suite + K-12 teaching tool.                                                                                                                                                                       |
| **Control**             | Autonomy + closed-loop control (DLS IK, measured-tilt tip, momentum strikes, grasping, visual-servo stacking) **proven by a closed-vs-open-loop ablation** (stacking 100 %→80 %, putt-sink 70 %→40 % blind) **and data collection** (`python run.py --collect`).                                         |
| **Dexterity**           | Pick-and-place + stable 4-tile tower **with measured tactile feedback** — grasp force **3.5 N** from the contact stream, fingertip touch **1.8 N/finger**; aimed striking along the ball→target line.                                                                                                    |
| **Engineering quality** | Small typed modules (`scene`/`robot`/`engine`/`measure`/`benchmark`/`record_demo` + one file per game), one entry point, pinned deps, vendored model untouched.                                                                                                                                          |
| **Presentation**        | Gameplay **stills + a looping GIF embedded in this README** (visible without running anything) plus a live-scoreboard narrated demo video; every on-screen number read from the running sim.                                                                                                             |
| **Innovation**          | Reframes a manipulation benchmark as a **physics arcade** the robot scores itself at — memorable, visual, and directly usable as a classroom physics demo.                                                                                                                                               |

## Tactile force sensing & the control ablation

The arm is not blind. Added **in code** (the vendored Panda XML is never edited): a **touch sensor on
each fingertip** and a **wrist force/torque sensor**. During stacking the grip force is read straight
from the contact stream (`mj_contactForce`) — the gripper holds each 15 g tile at **~3.5 N** (≈1.8 N
per fingertip), shown live in the demo and logged in the benchmark.

And the closed-loop control is **earned**, not decorative — an ablation runs each control-heavy game
with the measured feedback **on** vs **off**, on the same seeds:

```
                      closed-loop (measured)   open-loop (blind)
Block Stacking              100%                    80%        (no visual-servo / drift comp)
Mini-Golf sink rate          70%                    40%        (putt straight, ignore the cup)
```

`results/benchmark.json` carries the per-game grip force and the full ablation.

## Benchmark results

`results/benchmark.json` + `results/benchmark.csv`. Summary (10 seeds × 4 games = 40 trials):

```
overall_mean_points     : 93.5 / 100     overall_win_rate : 0.92
Domino Topple    100.0 pts  win 1.00   mean 100% of the row toppled by one tap
Ten-Pin Bowling   82.0 pts  win 1.00   mean 8.2/10 pins, 2/10 strikes
Mini-Golf Putt    91.8 pts  win 0.70   7/10 sunk, mean 22 mm from the cup
Block Stacking   100.0 pts  win 1.00   mean tower 4.0 tiles high
```

![scoreboard](results/scoreboard.png)

The spread is honest: dominoes and stacking are solved (100 %); bowling and mini-golf show real
variation from seed-to-seed entry angle and aim — exactly what you'd expect from physics, not from a
scripted animation. Regenerate the chart with `python scripts/make_plots.py`.

## How to run

```bash
pip install -r requirements.txt

python run.py                 # full benchmark (10 seeds) -> results/benchmark.{json,csv}
python run.py --quick         # fast benchmark (3 seeds)
python run.py --seeds 12      # N seeds per game
python run.py --game bowling  # restrict to one game
python run.py --collect       # (state, action) trajectories -> results/trajectories/*.json
python run.py --demo          # arcade demo video         -> results/demo.mp4
```

No GPU required. The full 40-trial benchmark runs in ~45 s on a CPU; the demo (~70 s clip) renders in
~2–3 min. Outputs are **committed under `results/`** (the starter examples use a gitignored `outputs/`),
so judges can inspect the benchmark, trajectories, scoreboard and demo without running anything.

## Demo video

`results/demo.mp4` (~70 s) — produced by `python run.py --demo`. For each game: a title card, a
**"scene loaded — robot at home" startup shot**, then the Panda plays beside a live arcade scoreboard
showing the game in progress, the live measured read-out (dominoes down / pins down / millimetres to
the cup / tiles stacked) and the running leaderboard — every number read live from the simulation while
it plays — and a final-score card. The video is produced entirely by the submitted code.

## Data collection

`python run.py --collect` plays every game and logs a **per-step (state, action) trajectory** straight
from the physics, writing `results/trajectories/<game>_seed<seed>.json` + a `manifest.json`. Each
sample (~25 Hz) records the arm state (`qpos_arm`, `tcp_pos`, `tcp_vel`, `finger_gap`), the commanded
action (`ctrl_arm` joint targets, `ctrl_grip`) and the world pose of every physics prop — a ready-made
imitation-learning / replay dataset. This mirrors (and extends) the `<name>_trajectory.json` artifact
the official starter examples produce.

## Current limitations

- **Bowling and mini-golf use a fixed, calibrated stroke** and vary the _aim_ per seed; the arm does
  not yet modulate stroke strength to a measured target distance (striking a free ball for an exact
  distance is genuinely hard in contact-rich sim — see `scripts/`).
- **Stacking** uses wide flat tiles, not cubes: the wide footprint keeps a 4-high tower inside the
  arm's reach and forgiving of the ~1 cm placement error; a tall narrow-cube tower is future work.
- The gripper is Panda's rigid parallel jaw — "dexterity" here is pick-place + aimed contact, not
  in-hand manipulation.

## Future improvements

- Modulate stroke energy from a measured ball state to control roll **distance**, not just aim.
- A fifth game (basketball free-throw — a projectile arc into a hoop) is the natural next addition;
  the grasp + release primitives it needs are already in `robot.py`.
- Learn the stroke / placement parameters from the exported `(state, action)` rollouts
  (`run.py --collect`) instead of hand-tuning them.
- Cube towers + re-grasping for taller, narrower stacks.

## Credits & license

- Franka Emika Panda model: `google-deepmind/mujoco_menagerie` (Apache-2.0), vendored under `vendor/`.
- Built with an AI coding agent as part of FFAI Robothon Summer 2026.
