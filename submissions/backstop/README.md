# Backstop — noticing that it went wrong

**A 6-DOF arm fills a three-slot fixture from a feed tray. Sometimes something
breaks. The question is whether the robot can tell.**

The claim is narrow and testable: **a robot can detect its own failures from
proprioception alone, and whether that detection helps depends on whether the
failure is recoverable at all.** Knowing which is which turns out to be the
useful part.

Everything below is produced by the code here. `tools/run_eval.py` writes the
table, `tools/record_demo.py` films a real run of the same code path, and
`tests/test_cell.py` asserts the physical claims — including a structural test
that the monitor cannot reach the fault injector's state.

---

## Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python tests/test_cell.py             # 9 assertions
.venv/bin/python tools/run_eval.py --seeds 32   # the results table (~3 min)
.venv/bin/python tools/record_demo.py --seed 8  # writes out/backstop_demo.mp4
.venv/bin/python tools/calibrate_grip.py        # where the gripper loses a part
```

No GPU, no downloads, no system packages.

---

## The task and the faults

Three cylindrical parts stand in a tray. The arm picks each one and seats it in
one of three vertical bores (29 mm clear against a 24 mm part). Success is all
three seated, upright, resting on the fixture floor — measured off the parts, not
asserted by the script.

One fault may be injected per episode, by a module with its own RNG that writes
only to the physics:

| fault | what actually changes | what a sensor sees |
| --- | --- | --- |
| `slip` | the held part's friction drops to 0.10 mid-transfer | fingertip pads unload |
| `jam` | debris is parked in the target bore | axial force with no descent |
| `fade` | one joint's torque ceiling drops to 12% | that joint's command pinned, tool lagging |

A slip really drops the part on the bench. A jam is a real contact. Nothing is a
flag, and `tests/test_cell.py::test_slip_fault_actually_drops_the_part` checks it.

---

## Results

`python tools/run_eval.py --seeds 32` — **32 episodes per mode**, identical
configs, identical scoring (`out/eval_n32.csv`, `out/eval_n32.txt`):

| mode | seated /3 | complete | detected | latency | **false alarms per clean run** | damage |
| --- | --- | --- | --- | --- | --- | --- |
| `blind` | 2.09 | 34% | 0% | — | **0.00** | 3% |
| `guarded` | 2.28 | **56%** | **78%** | 7.7 s | **0.00** | 6% |

Per fault:

| fault | blind seated | guarded seated | detection |
| --- | --- | --- | --- |
| none | 3.00 | 3.00 | — (no alarms at all) |
| `slip` | 2.00 | **2.67** | 100% |
| `jam` | 2.00 | 2.00 | 100% |
| `fade` | 1.80 | 1.80 | 40% |

### What the numbers say

**1. Detection is cheap, reliable, and does not cry wolf.** 78% of injected
faults raised their matching alarm, and across every fault-free episode the
monitor raised **zero** alarms. That second number is the one that matters: a
detector that fires constantly would score a perfect detection rate and be
worthless, which is why it sits in the table next to the first.

**2. Detection only converts into completion when the fault is recoverable.**
Completion goes 34% → 56%, and essentially all of that comes from `slip`, where
the recovery is real: the part is picked up again and **held harder** (30 N
instead of 12 N). Re-grasping at the same force just drops it again — "try again"
is not a recovery policy.

**3. For `jam`, 100% detection buys nothing on the scoreboard, and that is the
honest result.** A bore with debris in it is permanently unusable, so three parts
into two bores is 2/3 whatever you do. What the monitor buys is a diagnosis —
*which* bore is bad — instead of repeated attempts at it.

**4. For `fade`, the correct response is to stop.** A joint at 12% of its torque
cannot hold the arm extended against gravity, so slowing down recovers nothing. An
earlier version did slow down and carry on, and measured **worse** than doing
nothing (0/3 with a damage event, against 2/3 for a blind run that got lucky). The
policy now parks the arm and reports the cause, which cuts a doomed episode from
51 s of thrashing to 25 s and a named fault. Detection here is also the weakest at
40% — a joint fades gradually and the evidence is thin.

So the shape of the finding is: **noticing is the easy part; the hard part is
knowing whether noticing can help.** Two of these three faults cannot be
recovered by any policy available to this arm, and the value of the monitor in
those cases is a correct diagnosis and a safe stop rather than a better score.

---

## How the monitor stays honest

`backstop/cell.py` splits its accessors into `SENSED` and `TRUTH`. The monitor may
read fingertip touch, wrist force, joint state, and the torque the controller
commanded. It may not read part poses, seating state, or anything the injector
wrote — and `test_monitor_cannot_see_the_injector` walks the module's AST to check
that it does not, because a monitor with access to truth is a readback, not a
detector.

The monitor is also told what the plan *believes* — carrying a part, descending
toward a target depth. That is not privileged information; it is the expectation a
supervisor needs in order to have something to violate. Without it, the pads
unloading during a deliberate release is indistinguishable from a dropped part,
and every successful placement raises an alarm. Two of the detectors additionally
need a plan-relative quantity to avoid firing on success:

* `jam` needs *distance still to go*. A completed insertion also stops under load,
  so "stopped with force" alone flags every good placement.
* `lost_payload` needs *carrying*, cleared before the jaws open on purpose.

## Numbers that were measured rather than chosen

* **Slip friction (0.10) and recovery squeeze (30 N)** come from
  `tools/calibrate_grip.py`, which sweeps squeeze against friction and reports
  where a part survives a transfer. 0.10 is the one column where 12 N reliably
  drops the part and 30 N reliably holds it without exceeding the damage ceiling.
  At 0.06 even 42 N cannot hold it, so no recovery exists; at 0.20 even 8 N can,
  so there is no fault. A capacity estimated from `2·μ·N` is off by enough to land
  outside that window entirely.
* **Fade severity (12%)** was swept: 18% leaves the arm slower but still
  successful, 7% collapses it into the bench at 511 N before anything can react.
* **Damage ceiling (120 N)** is calibrated against what a *normal* firm grasp
  produces (~45 N at a pad, once the coupled fingers and the lift's lateral load
  are counted). At 70 N every successful pick registered as damage.

---

## Layout

```
assets/cell.xml        the cell: arm, tray, three-bore fixture, parts, debris
backstop/
  cell.py              names → indices; the SENSED / TRUTH split
  control.py           operational-space impedance, force limiting, saturation
  kinematics.py        Jacobians, damped-least-squares IK with restarts
  skills.py            pick / stand-up / place, and gripper state ownership
  faults.py            the injector: private RNG, writes only to physics
  monitor.py           detection from sensors alone
  modes.py             blind vs guarded, and the recovery policies
  task.py              episode, randomisation, scoring
  eval.py, render.py, record.py
tools/                 run_eval.py, record_demo.py, calibrate_grip.py
tests/test_cell.py     9 assertions, including monitor isolation
```

## Open issues

* **`fade` detection is 40%.** The signal is a joint's command pinned at its
  ceiling while the tool lags, and a gradual fade produces that only
  intermittently. A residual-based estimator comparing commanded to achieved
  acceleration per joint would likely do better; it is not implemented.
* **`jam` latency is 7.7 s on average.** The detector waits 0.6 s of sustained
  force plus a descent that has stopped, and the descent itself is slow. Faster
  would mean less evidence.
* **One fault per episode.** Interacting faults — a slip *and* a fade — are not
  exercised, and the recovery policies are not tested against each other.
* **The recovery for a toppled part rotates it upright in the jaws.** It works,
  but a part that lands where the wrist cannot reach that rotation is simply lost;
  there is no re-grasp-from-a-staging-area fallback.
