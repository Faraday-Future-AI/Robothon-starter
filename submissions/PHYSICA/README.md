# PHYSICA — Active Physics Identification for Safe Grasping

## Robot platform

Franka Emika Panda arm with its stock 2-finger parallel gripper — matching
this repository's own `model_catalog.json` entry for the platform (vendor
path `vendor/mujoco_menagerie/franka_emika_panda/`, Apache-2.0) — simulated in
MuJoCo via the official [Google DeepMind `mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda)
model (Apache-2.0 license; not committed in this submission, fetched at setup
time per "How to run" below). The gripper's position-servo stiffness is
retuned (documented under "Technical approach") to reach the grip forces this
task requires; the model's actuator tendon-space `forcerange="-100 100"` on
the gripper actuator (`actuator8`, `tendon="split"`) and the arm's documented
joint torque limits (87 Nm joints 1-4, 12 Nm joints 5-7, taken directly from
the menagerie model) are untouched. That tendon-coordinate force range is not
itself a physical fingertip grip-force ceiling once tendon coefficients and
finger contact geometry are accounted for; PHYSICA separately limits its own
commanded, measured contact-normal target to `HARD_FORCE_CEILING_N = 30N`
(see `physica/core.py`), well inside it either way.

## Task goal

A rigid object placed in front of the arm has three independent, hidden
physical parameters: mass, gripper-object friction, and a fragility limit
(the maximum grip force the object can safely take before being damaged).
None of these are given to the controller. The robot must identify enough
about the object through its own contact sensing to grip and lift it with a
grip force that is neither too weak (it drops the object) nor too strong (it
crushes it) — without ever being told the object's true physical properties.

## Technical approach

The controller runs in three stages:

1. **Probe.** Deliberately gentle, escalating grip forces identify mass and
   friction from real contact physics — not simulated ground truth.
2. **Falsify.** A held-out test, at a force level never used during fitting,
   predicts hold-or-slip in advance from the identified parameters, then
   executes exactly that grip and checks. Only a matching prediction unlocks
   the next stage — an epistemic interlock: an unverified model does not get
   to act.
3. **Execute.** The final grip is the minimum force implied by the identified
   parameters plus a fixed safety margin, continuously regulated (not
   acquired-once-and-frozen) through lift, hold, and lowering.

**Identification.** Mass is recovered two ways: (1) trajectory regression —
Newton's second law applied to the object at every instant it is airborne
(`m·a = F − mg`, using MuJoCo's own solved acceleration, not a
finite-difference approximation), fit from the same weak probe already run
for friction, exact whenever that probe lifts the object clear of the table;
(2) an escalating minimum-force probe ladder, used as a fallback for objects
heavy enough that the weak probe never leaves the table. Friction is
recovered from Coulomb's friction cap — when a contact is confirmed sliding
(via relative gripper-object displacement, not assumed), tangential force
saturates at `mu · normal`, giving `mu` directly; when the weak probe holds
without ever slipping, a safety-conservative lower bound is recovered instead
from the already-observed fact that the object held at a known force.

**Fragility** is sampled independently of mass and friction (not derived
from the same required-force formula used to size the grip, which would
trivially guarantee the safety story rather than test it), and damage is
detected from the measured peak contact force, not a software-only counter.

**Engineering validation, in brief** (full account with numbers and rejected
alternatives in the code's module docstrings — see in particular
`core.GripRegulator` and `episode.falsification_test`):

- The gripper's position-servo gain was retuned to reach the domain's
  required forces; an initial version of this retuning broke the "fully
  open" target by not rescaling the feedforward gain proportionally to
  stiffness — found by tracing joint positions step by step, fixed by scaling
  both terms together.
- The causal falsification test went through three designs. The first was
  algebraically tautological (its prediction was true by construction
  regardless of estimate accuracy). The second, based on an assumed combined
  friction-cone geometry, never actually triggered a slip because this
  scene's solver uses a pyramidal cone, not the elliptic one assumed — caught
  by checking `model.opt.cone` directly rather than trusting the geometric
  assumption. The current design reuses the one mechanism already validated
  against ground truth (vertical Coulomb slip at a chosen force), with no
  cone-shape assumption.
- A structural interaction was found between the conservative-lower-bound
  friction estimate and one branch of the causal test, verified with exact
  numbers on the affected cases (the test force exceeded the true
  requirement by 1.13x-2.24x), and fixed by giving that estimate source its
  own verification path grounded in the observation that produced it.
- Every force reading in this pipeline is, by default, noiseless. Injecting
  the real Franka Emika Panda's documented sensor noise (Force noise RMS:
  0.035N, from the official datasheet) exposed that friction estimation via
  a running maximum was an outlier-locking, catastrophically noise-sensitive
  statistic (78-211% error under real noise) even though mass estimation via
  a median was already robust — fixed by switching to a 90th-percentile
  estimator above a signal floor set relative to the documented noise level,
  which improved noiseless accuracy too (not a tradeoff).
- A real, unresolved physical finding: peak grip force creeps upward during
  lift as an object separates from the table, independent of the force
  controller's setpoint. The textbook explanation (proportional-control lag)
  predicts integral control would fix it; five tested PI parameterizations
  did not. The actual mechanism, confirmed by checking the sign of the
  residual error, is a coupling in the contact solver between normal and
  tangential force that a scalar regulator on normal force alone cannot
  decouple from. Two further control-law attempts and one motion-profile
  attempt were tried and did not close this gap either — see "Current
  limitations."

## Core features

- Three-parameter hidden-physics domain (mass, friction, fragility),
  pre-declared and validated analytically before any baseline was tuned
  against it.
- Two independent, cross-validated mass-identification methods (zero-cost
  trajectory regression; escalating minimum-force ladder as fallback).
- Confirmed-slip friction identification with a safety-conservative fallback
  for objects that never slip.
- A genuinely falsifiable held-out causal verification test with a fixed,
  pre-declared prediction assignment (not chosen per-episode).
- An epistemic interlock that can abort the task rather than act on an
  unverified model.
- Closed-loop force regulation through the entire lift/hold/lower sequence,
  not just at grip acquisition.
- Three fixed-force baselines (naive, domain-robust, and a properly
  grid-searched "best trained" constant on a calibration set disjoint from
  evaluation) and a parameter oracle, for an honest ablation — not a
  strawman comparison.
- A 128-seed batch evaluation harness (`run_ablation.py`) producing
  machine-readable results with Wilson confidence intervals.

## Highlights

128 evaluation seeds, `results/benchmark.json` — the exact file
`run_ablation.py` writes by default:

| Controller | Success rate | 95% Wilson CI | Damage rate |
|---|---:|---:|---:|
| `parameter_oracle` (knows true mass+friction, not fragility) | 95.3% | 90.2–97.8% | 4.7% |
| **`adaptive` (PHYSICA — identifies mass and friction; fragility remains hidden)** | **95.3%** | 90.2–97.8% | 4.7% |
| `baseline_fixed_best_trained` (single constant, grid-searched on 24 disjoint calibration seeds) | 89.8% | 83.4–94.0% | 10.2% |
| `baseline_fixed_low` (naive 6N default) | 83.6% | 76.2–89.0% | 16.4% |
| `baseline_fixed_domain_robust` (17.17N — analytically sufficient to lift anything in the declared mass/friction domain, ignoring fragility) | 52.3% | 43.7–60.8% | 47.7% |

Adaptive matches the parameter oracle exactly — a 0.0 percentage-point gap.
The oracle is the strongest available comparator with identification error
removed, not an absolute theoretical ceiling — it doesn't know the fragility
limit either, and both use the same execution policy and safety factor.

Stratified by required-grip-force tercile:

| Required-force tercile | n | adaptive | best-fixed | oracle |
|---|---:|---:|---:|---:|
| Low (light/grippy objects) | 43 | **100.0%** | 100.0% | 100.0% |
| Mid | 42 | 100.0% | 100.0% | 100.0% |
| High (heavy/slippery objects) | 43 | **86.0%** | 69.8% | **86.0%** |

Every stratum matches the oracle exactly. The entire remaining gap over the
best single fixed constant is concentrated in the hard tercile (+16.2 points
there), exactly where a single constant is structurally incapable of working.

The best fixed baseline needed 24 ground-truth-labeled calibration seeds and
a 14-point grid search to find one constant, re-run whenever the object
domain changes; the adaptive controller needs no *per-object* tuning on a
new, never-seen object — it does still depend on a one-time *global*
calibration (24 disjoint seeds correcting a known geometric bias in the
slip-ratio estimator), the same calibration cost as the fixed baseline,
spent once on the estimator instead of repeatedly per constant.

Supporting numbers:
- Mass identification: median 0.10% relative error.
- Friction identification: median 0.4% relative error (noiseless), and under
  injected real-hardware sensor noise (see "Sensor-noise robustness" below):
  median 1.0% relative error, p90 4.3% (30/30 valid identifications).
- Causal falsification pass rate: 100%.
- Epistemic interlock trigger rate: 0% (every episode's identification was
  trustworthy enough to act on, in the final configuration).
- Identification validity rate: 100%.

## Current limitations

- **Normal-tangential contact coupling** (described above) is characterized
  but not fixed. It is the reason the remaining ~4.7% failure floor exists at
  all: of the 6 affected seeds in the 128-seed evaluation, 4 are infeasible
  even under perfect ground-truth knowledge (the oracle fails on the exact
  same seeds — a property of the domain and safety margin, not a controller
  defect), and 2 sit within a few hundred millinewtons of feasible, bounded
  by this coupling.
- **Dexterity.** A two-pad parallel gripper, not a multi-finger hand.
- **No visual servoing.** Between chained grasp attempts within one episode,
  the object is explicitly re-centered rather than tracked and re-approached
  visually — a disclosed stand-in for an unmodeled perception system.
- **Sensor noise robustness is validated for force readings only.** Real
  deployment would also have position/velocity sensing noise, not modeled
  here; compounding multiple untested noise sources at once was judged more
  likely to produce a number that's hard to attribute to a specific cause
  than a useful result.
- **Redundant sensing was considered and not implemented**, because a stock
  Panda's only force sensing is link-side joint torque (per its official
  datasheet) — a second "independent" channel built from contact force would
  in practice be correlated with, not independent of, that same source, so
  the standard sensor-fusion noise benefit would not apply as planned.

## Future improvements

- A control law that regulates a genuinely combined normal+tangential
  quantity (rather than normal force alone), or a different contact/solver
  configuration, to close the normal-tangential coupling gap.
- Visual servoing to replace the current explicit re-centering between
  chained grasp attempts.
- Real redundant sensing via an aftermarket tactile/F-T sensor, validated
  under injected sensor noise the way the current force-only pipeline
  already is.
- Extending the identified-physics approach to objects of non-uniform mass
  distribution or non-rigid materials.

## How to run

All commands below assume this directory (`submissions/PHYSICA/`) as the
working directory -- if you've just cloned the starter repo, `cd` here first:

```bash
cd submissions/PHYSICA

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# This submission already includes its own scene file (the hidden-parameter
# object + retuned gripper) at vendor/mujoco_menagerie/franka_emika_panda/
# physica_scene.xml. It `<include>`s the upstream Franka Panda model, which is
# a third-party asset not committed here -- fetch it into a temp location and
# merge its files alongside physica_scene.xml (this does not overwrite it,
# since the upstream repo has no file of that name). Pinned to the exact
# commit this submission was built and benchmarked against, verified after
# checkout rather than just assumed:
MENAGERIE_COMMIT=71f066ad0be9cd271f7ed58c030243ef157af9f4
git clone --filter=blob:none --sparse \
  https://github.com/google-deepmind/mujoco_menagerie.git /tmp/mj_menagerie
git -C /tmp/mj_menagerie sparse-checkout set franka_emika_panda
git -C /tmp/mj_menagerie checkout "$MENAGERIE_COMMIT"
test "$(git -C /tmp/mj_menagerie rev-parse HEAD)" = "$MENAGERIE_COMMIT" || { echo "menagerie commit mismatch"; exit 1; }
cp -r /tmp/mj_menagerie/franka_emika_panda/. vendor/mujoco_menagerie/franka_emika_panda/

python3 run_ablation.py --seeds 128          # full evaluation, ~2 minutes -> results/benchmark.json
python3 record_demo.py --seed 10 --corrupt-seed 21 --corrupt-case 0   # regenerate the demo video
python3 verify_interlock.py --seeds 16       # fault-injection check, see below
python3 run_noise_evaluation.py --seeds 30   # sensor-noise robustness check, see below
python3 validate_submission.py               # cross-checks this README against all of the above
```

Tested on macOS 15.6 (arm64), Python 3.13.1.

## Fault-injection check: does the interlock actually block execution?

The 128-seed evaluation's 100% falsification-pass / 0% interlock-trigger rate
demonstrates the identification pipeline is accurate — it does not, by
itself, demonstrate that the interlock can actually stop a bad model from
acting. `verify_interlock.py` closes that gap directly: it takes otherwise-
correct identification results and deliberately corrupts them (5x mass
under/overestimate, 4x friction under/overestimate), re-runs the real
`falsification_test` against the true object state, and checks whether the
interlock catches the resulting mismatch. Writes
`results/interlock_fault_injection.json` (per-seed records) and exits nonzero
unless all 16 are blocked.

Result: **16/16 (100%) of deliberately corrupted identifications were caught
and blocked before execution** — fail-closed behavior demonstrated directly,
not only asserted as an architectural property. The demo video's Episode 2
shows one concrete instance of this live.

## Sensor-noise robustness

`run_noise_evaluation.py` injects the Franka Emika Panda's documented Force
noise (RMS): 0.035N onto every force reading the identification pipeline
sees (its single choke point, `core.calibrated_box_force`) and re-runs
identification. Result: 30/30 valid identifications, mass median error 0.15%
(p90 1.0%), friction median error 1.0% (p90 4.3%) — friction visibly worse
than mass, as expected (see root README's "Hardware grounding" section for
why), but degrading gracefully rather than catastrophically. Writes
`results/noise_evaluation.json`.

## Demo video

`outputs/physica_demo.mp4` (~1:19) — two episodes, generated by running the
actual submitted code (not hand-edited or staged).

Episode 1: one full episode on an object where both fixed-force baselines
fail and the adaptive controller succeeds — friction probing and confirmed
slip, the escalating mass-probe ladder finding the minimum holding force, the
estimated-vs-true parameter reveal (0.10%/0.42% error), the held-out causal
verification, and the final safe lift/hold/lower/release with live
grip-force telemetry shown against the fragility limit.

Episode 2: identification runs normally, the result is then deliberately
corrupted (5x mass underestimate, on-screen and disclosed as an artificial
fault) exactly as `verify_interlock.py` does, and the same real
`falsification_test` catches it — `MODEL FALSIFIED` / `EXECUTION BLOCKED`,
no lift attempted. Episode 1 alone never exercises this path, since
identification is accurate on every evaluated seed.
