# Lightlag — shared autonomy for subsea intervention under delay

**A deep-water ROV replaces a corroded connector on a subsea control panel, with
1.2–3.0 s of round-trip delay to the surface.**

The point of the project is a claim that can be measured rather than argued:
under delay, some decisions belong to the machine and some belong to the human,
and the split is not a matter of taste. Force control has to be local because a
contact event is over before a pilot can see it. The irreversible semantic
decision — *which* connector is the faulty one — has to be human, because the
vehicle has pixels and the surface has the maintenance work order.

Everything below is produced by the code in this repository. `tools/run_eval.py`
writes the results table, `tools/record_demo.py` films a real run of the same
code path, and `tests/test_scene.py` asserts the physical claims.

---

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python tests/test_scene.py                  # 11 physical assertions
.venv/bin/python tools/run_eval.py --seeds 24         # the results table (~10 min)
.venv/bin/python tools/record_demo.py --seed 15       # writes demo.mp4
.venv/bin/python tools/cockpit.py --seed 15          # then open http://127.0.0.1:8770
```

No GPU, no downloads, no system packages. MuJoCo runs on CPU; a 24-seed,
four-mode evaluation is about ten minutes on a laptop.

---

## The task

A work-class ROV hovers in front of a subsea control panel carrying three
near-identical wet-mate connectors. One is corroded. The vehicle must:

1. **Unlock** — drag that receptacle's safety bolt clear of the connector flange
2. **Extract** — grasp the connector stem and pull it past 75 mm against
   11–17 N of stiction
3. **Fetch** — pick the replacement plug out of a seabed tool basket
4. **Seat** — insert the plug into the panel's spare port: 2 mm radial clearance,
   116 mm deep

Success requires all of it with **no damage event** and **no healthy connector
pulled**. Pulling the wrong connector out of a live panel is scored as an
outright failure, not a deduction — a mode that succeeds by trying all three
sockets has not succeeded.

### What makes it hard, physically

* **The base floats.** The ROV is a free body with eight thrusters and a 120 ms
  thruster lag. Every arm motion recoils the vehicle; station keeping holds to
  ~17 mm against current, which is eight times the insertion clearance.
* **The water pushes.** Buoyancy, quadratic drag and a surging current
  (0.05–0.25 m/s) are applied per body every step (`lightlag/hydro.py`).
* **The bolts are real.** A closed bolt's tab sits 2.5 mm in front of its
  connector's flange. With it closed the connector *cannot* come out — that is a
  contact constraint, asserted in `tests/test_scene.py`, not a scripted flag.
* **The cue is only in the image.** Which connector is corroded is a *material*
  on a flange disc. Nothing in the simulation state says which. Perception has
  to render the pilot camera and look (`lightlag/perception.py`).

---

## Results

`python tools/run_eval.py --seeds 24`, four modes over identical episodes —
same faulty connector, same stain, same current, same visibility, same stiction,
same latency, same scoring code.

| mode | who decides | who closes the force loop |
| --- | --- | --- |
| `teleop` | the pilot, through the delay | nobody — position commands only |
| `auto` | the vehicle, and it abstains when unsure | the vehicle, locally at 500 Hz |
| `auto-guess` | the vehicle, and it never abstains | the vehicle, locally at 500 Hz |
| `shared` | the vehicle asks when unsure | the vehicle, locally at 500 Hz |

**n = 24 episodes per mode** (`out/eval_n24.csv`, `out/eval_n24.txt`):

| mode | success | wrong part | abstained | damage* | peak N | mission s | human acts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `teleop` | 0% | 0% | 0% | 4% | 82 | 54 | 4.9 |
| `auto` | 21% | 0% | **50%** | 8% | 80 | 37 | 0.0 |
| `auto-guess` | 33% | **4%** | 0% | 17% | 184 | 63 | 0.0 |
| `shared` | 33% | 0% | 0% | 29% | 154 | 64 | 0.5 |

\* damage among missions actually **attempted**.

Stage by stage, out of 24:

| mode | unlocked | extracted | seated |
| --- | --- | --- | --- |
| `teleop` | 12 | **0** | 0 |
| `auto` (12 attempted) | 12 | 11 | 5 |
| `auto-guess` | 22 | 17 | 8 |
| `shared` | 24 | 16 | 8 |

### What the numbers actually say

This is not a clean sweep for shared autonomy, and reporting it as one would be
a lie. Four things survive the data:

**1. Delay does not merely slow teleoperation down, it removes a capability.**
The pilot opens the bolt in 12 of 24 episodes and extracts the connector in
**zero**. Unlocking is a push; extraction is a sustained pull that has to stay
between 14 N of stiction and the damage limit while the base drifts. That is a
force-regulation problem, and a pilot 2 s away cannot regulate force. Teleop
also costs the most human effort by a factor of ten (4.9 actions against 0.5).

**2. The confidence policy fires exactly where the ambiguity is.** `auto`
abstained in 12 of 24 episodes — precisely the 12 with a mineral stain on a
healthy connector, and none of the 12 clean panels. The threshold was set from a
measured margin distribution, not tuned against these results.

**3. Guessing buys completion and pays in the currency that matters.**
`auto-guess` and `shared` complete the same 8 of 24. The difference is that
`auto-guess` pulled a live connector out of the panel once (seed 18: the fault
was on A, the stain was on C, it chose C) and peaked at 184 N. `shared` asked,
was told, and never touched a healthy connector. Half a human action per mission
bought that.

**4. `auto`'s apparent gentleness is inaction.** Its 8% damage rate covers only
the 12 missions it agreed to fly. On the raw per-episode basis it looks safest;
it is simply not doing half the job.

The honest summary: **shared autonomy did not complete more missions than a
system willing to guess — it completed the same number without ever destroying
the wrong equipment.** Whether that trade is worth it is a question about
consequences, not about success rates, and this is exactly the shape of decision
that should sit with a person.

### The ceiling, and where it comes from

Every autonomous mode tops out around a third of missions because they all share
one manipulation stack whose **insertion succeeds about half the time** (5/10 in
diagnostics; per-stage the rest runs unlock 12/12, extract 11/12, fetch 10/11).
The insertion is the weak link and it caps `auto`, `auto-guess` and `shared` at
the same place, so the *comparison between them* is unaffected — but the absolute
numbers would all move together if it were fixed. See *Open issues*.

---

## Why the split falls where it does

### The confidence threshold is measured, not chosen

The autonomy scores each connector's cue disc by brightness-normalised red-blue
chromaticity, sampled around an annulus (the connector's own grip stem hides the
disc's centre). Its confidence is the margin between the best and second-best
candidate. Over 40 sampled episodes:

| panel | margin | wrong if it guesses |
| --- | --- | --- |
| with mineral staining | 0.021 mean (p90 0.036) | **5/20** |
| without staining | 0.173 mean (p10 0.153) | 0/20 |

A threshold of 0.06 separates the two populations completely — 20/20 of the
ambiguous panels flagged, 0/20 false alarms on the clean ones. Below it, the
image genuinely does not identify the faulty unit, and the measured cost of
guessing anyway is a 25% chance of pulling a live connector out of the panel.

The mineral stain matters here. Fog alone lowers all three scores
proportionally, leaving the *ranking* intact — haze makes the picture dim, not
ambiguous. A second connector with staining that reads 0.045 from real corrosion
is what makes the evidence genuinely undecidable, and mineral staining on subsea
hardware is entirely ordinary.

### The human's advantage is information, not eyesight

The synthetic operator (`lightlag/operator.py`) is *given* the faulty connector,
from the maintenance work order, with a 3% misread rate. That is not a cheat, it
is the asymmetry that actually exists in remote operations: the surface team has
the service record and the vehicle has a camera. Every other aspect of the
operator is a handicap — a delayed view, a 0.8–2.0 s reaction, and no force loop.

### Teleop gets no local force policy, and that is the point

A pilot cannot close a force loop across a 2 s round trip; by the time a contact
spike is visible topside the event is over. Teleop therefore drives the same arm
with the admittance layer disabled, and aims from a view one delay old expressed
in the *vehicle* frame — so its aiming error is exactly the base motion over the
round trip, earned rather than injected. It works move-and-wait, paying a round
trip plus reaction per waypoint, and it retries failed grasps the way a person
would.

---

## Force limiting is a property, not a label

The arm is torque-controlled, never position-servoed, because a position servo
asked to reach a pose will push with whatever force it takes.

```
pose error → desired wrench → CLAMPED to 45 N → admittance yields above the
contact cap → joint torques (buoyancy-corrected feed-forward, limit avoidance)
```

Commanding the tool 60 mm *inside* the panel plate produces a measured contact
of 45 N along −x rather than an unbounded push
(`tests/test_scene.py::test_force_sign_and_limiting`). The gripper's actuator
saturates at 50 N, below the 80 N damage threshold, so "the gripper cannot damage
the hardware" is a property of the model rather than a promise about the code.

---

## Drive it yourself

```bash
.venv/bin/python tools/cockpit.py --seed 15
# open http://127.0.0.1:8770
```

The simulation runs at **1× wall clock**, so the delay is something you wait
through rather than read about. The vehicle stows its arm, surveys the panel,
and then either proceeds — or stops and asks you which connector is faulty,
showing you the same three chromaticity scores it measured and how far apart
they are. Your answer travels down the link with the round trip counted down on
screen before the arm moves.

Two seeds worth trying:

* `--seed 15` — a mineral stain sits next to the real corrosion. Margin 0.022
  against a 0.06 threshold: it asks.
* `--seed 7` — a clean panel. Margin 0.156: it does not ask, and says so.

The latency slider goes to 3 s one-way. Everything you watch — force limiting,
station keeping, every grasp — is running on the vehicle at 500 Hz regardless;
the only thing on your side of the delay is the decision.

## Layout

```
assets/subsea_panel.xml     the scene: ROV, arm, panel, bolts, connectors, basket
lightlag/
  model.py                  names → indices, sensors, scoring readouts
  hydro.py                  buoyancy, drag, current
  station.py                thruster allocation + dynamic positioning
  kinematics.py             Jacobians, damped-least-squares IK
  control.py                operational-space impedance + force limiting
  skills.py                 unlock / extract / fetch / insert primitives
  perception.py             reading the corrosion cue out of the camera
  autonomy.py               survey, confidence policy, execution
  operator.py               the modelled surface pilot
  link.py                   the delayed channel
  modes.py                  teleop / auto / auto-guess / shared
  task.py                   randomisation, stage tracking, scoring
  eval.py, render.py, record.py
  cockpit.py                the surface cockpit server (stdlib http.server)
  cockpit_static/           its single-page UI
tools/                      run_eval.py, record_demo.py, cockpit.py
tests/test_scene.py         physical claims, asserted
```

---

## Open issues

Listed because a submission that hides them is less useful than one that does
not.

1. **Insertion succeeds about half the time** (5/10 in diagnostics). The plug
   arrives aligned to a fraction of a degree and stalls 1–4 mm short on friction:
   once the barrel is inside a 2 mm-clearance bore, the compliant grasp holds it
   marginally off-axis and binding is self-reinforcing. A 0.3 mm lateral dither
   recovered part of it.
2. **A two-phase insertion should be the fix and currently is not.** Releasing
   once the bore has the barrel, then driving the plug home with the closed jaws,
   is the mechanically right move — the bore aligns the plug perfectly once the
   grasp lets go. Implemented, measured *worse* end to end (0/10 against 5/10),
   and the reason is not yet understood; the tool reaches the stem, the jaws
   close, and the plug does not advance. Left out rather than shipped
   half-working.
3. **Teleop fails at the first contact task**, not at the fine manipulation where
   the delay argument is strongest. The result is directionally right but it is
   dominated by the grasp step, so it understates how well a real pilot would do
   on the early stages and never exercises the interesting comparison on the
   insertion.
4. **The cockpit is read-and-decide, not fly-by-hand.** You answer the vehicle's
   question through the delayed link, but there is no manual jog mode, so you
   cannot personally experience failing to teleoperate the extraction. The
   `teleop` mode measures that; you cannot yet feel it.

## Notes on what is modelled and what is not

* Hydrodynamics is a coefficient model, not a validated hull model. The goal is a
  defensible disturbance the controller must reject.
* The operator is a model, and every assumption in it is documented at the top of
  `lightlag/operator.py` rather than buried.
* Contact forces are MuJoCo's; the damage threshold (80 N) is a stated property
  of the modelled hardware, set well above the arm's 45 N command clamp so that
  legitimate transients do not read as breakage.
