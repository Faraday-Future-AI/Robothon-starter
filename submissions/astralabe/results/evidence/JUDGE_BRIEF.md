# Astralabe — Judge Brief

**One line:** a custom five-finger hand calibrates an observatory dial by *real fingertip friction* and picks a free part out of a socket — and ships a harness that proves every number is measured, not scripted.

## The thesis

**No task object is actuated.** The vernier dial can be moved only by Coulomb friction from the fingertips, read live from `mj_contactForce`; remove the finger force mid-turn and it **stalls**. The picked part is a **free body** that moves only under fingertip contact and **falls when the grip is released**. A directly-actuated or time-scripted scene physically cannot do either. We don't claim others are faking; we make *our* numbers auditable and ship the audit.

## Headline numbers

- **19/19 tasks pass (100%)** — 6 force-control + 6 rotary + 6 free-object dexterity + 1 calibration sequence.
- **Free-object dexterity:** a wrist-mounted hand extracts an un-actuated part from a socket and lifts it **78.37 +/- 0.74 mm** clear at **100% success** over randomized mass/friction; hold drift 0.38 mm.
- **Slip recovery (ablation):** a heavy part is held **100%** with closed-loop grip recovery vs **0%** with a fixed grip (avg 58.0 recovery tightenings).
- **Rotary indexing:** mean abs error **0.29 +/- 0.112 deg** (95% CI, random targets [8.0, 40.0]), max 0.503 deg, hold drift 0.0047 deg.
- **Force regulation:** mean abs error 0.0021 N, RMSE 0.0112 N (random targets [1.0, 7.0]).
- **Robustness (domain randomization):** **100% success** across randomized dial friction/mass + pad friction (n=10); rotary err 0.25 +/- 0.09 deg, worst 0.506 deg.
- **Ablation (why the loop matters):** rotary err 0.294 deg closed-loop vs 1.999 deg open-loop; force err 0.004 N closed vs 7.876 N open / 5.155 N sensor-cut.
- **Data-driven precision (run.py --policy):** a stroke-calibration model fit on collected data places a final partial stroke -> rotary error **0.0405 deg** (worst 0.0881) vs 0.3391 deg pure closed-loop = **8.38x tighter**, still un-actuated.
- **Honesty audit:** ALL 9 checks pass.

## The 9-check honesty audit (re-run: `python run.py --audit`)

- **no_actuator_on_task_dof** — PASS. the dial can only be moved by fingertip contact force
- **stall_when_force_removed** — PASS. an actuated hinge would keep moving; a friction-driven one stalls
- **cut_the_sensor** — PASS. tracking the target REQUIRES the measured force; cut it and control is lost
- **sensor_noise_robustness** — PASS. RMSE rises with noise (the loop is real) yet still converges; a scripted output would not react to sensor noise
- **no_time_driven_outputs** — PASS. no reported metric is computed from wall-clock time
- **provenance** — PASS. no metric is a function of time; each is a direct MuJoCo state read
- **sensor_consistency** — PASS. declared MJCF touch + encoder sensors agree with the mj_* reads -> the measurement is cross-checkable
- **no_actuator_on_grasp_object** — PASS. the lifted part is a free body driven only by fingertip contact
- **part_falls_when_released** — PASS. the lifted part is un-actuated: it drops when released, and its declared pose sensor agrees with qpos

## Rubric scorecard

- **Real World Relevance:** Two real embodied tasks: arc-level calibration of analog instrument consoles (observatory siderostats, optical benches) AND extracting a free part from a socket fixture under gravity — both genuine, not toys.
- **Embodied Ai Authenticity:** NO task object is actuated. The vernier dial has ZERO actuators and turns only under fingertip Coulomb friction (audit 1-2); the picked part is a FREE body that moves only under fingertip contact and FALLS when the grip is released (audit 8-9). 19/19 tasks closed-loop.
- **Technical Depth:** Custom 15-DOF five-finger hand from MuJoCo primitives (no mesh) on a 2-DOF wrist carriage; stable position servos with reflected inertia; a declared MJCF sensor suite (5 fingertip touch + dial jointpos/jointvel encoder + part pose sensor + 15 joint proprioception); THREE closed-loop primitives — contact-force regulation, friction rotary indexing, and form-closure grasp with slip recovery — compose all 19 tasks.
- **Evidence Rigor:** 100% success (100%); rotary indexing 0.29+/-0.112 deg over random targets; force regulation RMSE ~0.011 N; Free-object dexterity adds a wrist-mounted pick: the hand extracts an un-actuated part from a socket and lifts it 78.37 mm clear at 100% over randomized mass/friction (hold drift 0.38 mm). 100% under domain randomization (100%, randomized dial friction/mass + pad friction), rotary err 0.25 deg. A 9-check honesty audit + ablation tables (closed-loop vs open-loop vs sensor-cut, and adaptive-grip vs fixed-grip) ship in-repo (all pass).
- **Dexterity:** A wrist-mounted five-finger hand performs multi-finger coordinated manipulation of a FREE object: it closes the fingers under the part's cap (form closure), extracts it from the socket, lifts it clear against gravity, holds it steady, and places it down — 100% over randomized mass/friction. A fixed grip drops a heavy part (0% hold) while closed-loop slip recovery holds it (100%). Per-fingertip friction-cone margins (mu*fn - |ft|) come straight from the contact forces.
- **Control And Data:** Three closed-loop primitives (force regulation, friction indexing, grasp+slip recovery) + a labelled dataset of closed-loop episodes (run.py --dataset); every dataset column is a direct mj_* read. The collected data is then USED: a fitted stroke-calibration model (run.py --policy) places a final partial stroke that lands the residual, taking rotary precision from ~0.29 deg to 0.0405 deg (8.38x tighter) — still un-actuated, still closed-loop.
- **Self Auditing:** A 'cut-the-sensor' control shows control is lost without the measurement; a sensor-noise check proves the loop is noise-sensitive yet still converges; sensor-consistency checks show the declared MJCF touch/encoder/part-pose sensors agree with the mj_* reads; the picked part is proven un-actuated (it drops on release); a static scan fails the build if any reported channel is a function of time. Every metric names its mj_* source.

## Reproduce

```
pip install -r requirements.txt
python run.py --eval        # benchmark + audit + robustness + ablation + artifacts
python run.py --robustness  # domain-randomization sweep
python run.py --dataset     # generate the closed-loop dataset
python run.py --demo        # captioned hero video
```
