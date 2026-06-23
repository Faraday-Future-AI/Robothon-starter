"""Game: Don't Crush It  (Fragile Handling).

A fragile glass block sits in a cradle. The arm must pick it up, hold it steady
through a sudden load spike, and set it back down — all WITHOUT exceeding the block's
force tolerance. This is the one game scored on FORCE rather than position, and it is
the project's dexterity showcase:

- The grasp and the hold are closed-loop on the MEASURED contact force
  (`mj_contactForce`): the gripper modulates its tendon command, on every tick, so the
  force tracks a gentle target — the way the dexterous-hand entries regulate fingertip
  force. See `Robot.grip_to_force`; the per-tick hold runs in `on_step`.
- Mid-hold an external downward wrench (`xfrc_applied`) yanks the block while the WRIST
  force/torque sensor is read — a disturbance-rejection sub-trial. The force loop
  tightens (still within budget) to keep hold, then relaxes back. The wrench is cleared
  afterwards (`xfrc_applied` leaks across steps if you forget).
- The block has a force TOLERANCE; the instant peak grip force exceeds it the block is
  "cracked". Cracking is detected from the force trace, not a flag. (The block is rigid
  in sim; the task is the force regulation, exactly as the force-budget entries define
  damage by a measured threshold rather than by deformation.)

The headline is a same-object ablation: closed-loop force control handles the block
intact, while open-loop (blind maximum squeeze) cracks it — same arm, same block, the
only difference is whether the grip closes the loop on the measured force. A long
lateral carry is deliberately avoided: transporting a rigid block needs grip-force
spikes that no controller can keep under a fragile budget, so the task is honest
pick-hold-place rather than a carry it cannot do gently.
"""
from __future__ import annotations
import numpy as np

from .. import scene
from ..robot import Robot
from .. import measure as M

TITLE = "Don't Crush It"
MAX_POINTS = 100

BLK_HALF = (0.026, 0.020, 0.013)         # flat fragile plate, grips cleanly at its centre
BLK_MASS = 0.05
FORCE_BUDGET_N = 3.0                      # squeeze past this and the glass cracks
HOLD_N = 1.5                             # gentle holding force the loop regulates to
GRIP_N = 1.8                             # tighten to this (still < budget) under disturbance
DISTURB = np.array([0.0, 0.0, -0.7])    # downward load spike (N), ramped in, then cleared
HOOK_GAIN = 5.0                          # gentle per-tick hold gain (no slam, no overshoot)
HOOK_STEP = 2.5


def build(seed: int, jitter=None):
    """`jitter` (for the domain-randomization sweep) widens the spawn pose and randomizes the
    block's mass + friction within +/- a percentage, via the normal MjSpec prop params only
    (no XML edit, no qpos write) so the honesty audit stays green."""
    rng = np.random.default_rng(seed)
    spec = scene.base_spec()
    j = jitter or {}
    bx = float(0.46 + rng.uniform(-0.02 - j.get("pose", 0.0), 0.02 + j.get("pose", 0.0)))
    by = float(rng.uniform(-0.05 - j.get("pose", 0.0), 0.05 + j.get("pose", 0.0)))
    mass = BLK_MASS * (1.0 + rng.uniform(-1, 1) * j.get("mass_pct", 0.0))
    mu = 1.7 * (1.0 + rng.uniform(-1, 1) * j.get("fric_pct", 0.0))
    scene.add_box_body(spec, "glass", (bx, by, scene.TABLE_H + BLK_HALF[2]), BLK_HALF,
                       rgba=(0.55, 0.85, 0.95, 0.55), mass=mass,
                       friction=(mu, 0.05, 0.003))
    # A coloured cradle pad marks where the block lives and must be returned.
    scene.add_static_box(spec, "cradle", (bx, by, scene.TABLE_H + 0.003),
                         (0.045, 0.040, 0.003), rgba=(0.55, 0.27, 0.10, 1))
    model = spec.compile()
    robot = Robot(model)
    robot.reset()
    M.settle(model, robot.d)
    ctx = {"obj": "glass", "home": (bx, by)}
    return model, robot, ctx


def _hold_hook(robot, obj, state, open_loop, prev_hook, force_noise=None):
    """Per-tick force controller: holds the MEASURED grip force at state['tgt'] (or stays
    slammed shut in the open-loop ablation), tracks the running peak, then chains the
    demo recorder's hook so frames are still captured. `force_noise`=(sigma, rng) perturbs ONLY
    the value the controller regulates on; the tracked peak stays on the TRUE force."""
    sigma, rng = force_noise if force_noise else (0.0, None)

    def hook(r):
        f_true = M.grasp_force(r.m, r.d, obj)
        state["peak"] = max(state["peak"], f_true)
        if open_loop:
            r.d.ctrl[r.grip_act] = scene.GRIPPER_CLOSE
        else:
            f = f_true + (rng.normal(0.0, sigma) if sigma else 0.0)
            err = state["tgt"] - f
            stp = 16.0 if f_true < 0.1 else float(np.clip(HOOK_GAIN * err, -HOOK_STEP, HOOK_STEP))
            r.d.ctrl[r.grip_act] = float(np.clip(r.d.ctrl[r.grip_act] - stp, 0.0, scene.GRIPPER_OPEN))
        if prev_hook is not None:
            prev_hook(r)
    return hook


def play(robot: Robot, ctx, open_loop=False, force_noise=None) -> dict:
    m, d = robot.m, robot.d
    obj = ctx["obj"]
    hx, hy = ctx["home"]
    ob = M.bid(m, obj)
    budget = FORCE_BUDGET_N

    state = {"tgt": HOLD_N, "peak": 0.0}
    prev_hook = robot.on_step

    # 1. Approach and descend onto the block (top-down, grip at its centre).
    p = M.body_pos(m, d, obj)
    robot.gripper(True)
    robot.move_to([float(p[0]), float(p[1]), float(p[2]) + 0.13], settle=130)
    robot.move_to([float(p[0]), float(p[1]), float(p[2])], settle=120, reach_tol=6e-3)

    # 2. Force-controlled grasp (closed loop) OR blind maximum squeeze (open-loop ablation).
    #    Closed loop closes gently (approach_step 12) so first contact never slams — the brief
    #    impact of a blind close is exactly what spikes the force past the budget.
    g = robot.grip_to_force(obj, HOLD_N, approach_step=12, max_ticks=200, open_loop=open_loop,
                            force_noise=force_noise)
    grasp_settle_s = g["settle_s"]
    state["peak"] = max(state["peak"], float(g["peak_N"]))

    # From here the grip force is held closed-loop on every tick.
    robot.on_step = _hold_hook(robot, obj, state, open_loop, prev_hook, force_noise=force_noise)

    # 3. Slow lift clear of the table (small increments keep the lateral force low so the
    #    gentle grip does not slip).
    z0 = float(p[2])
    for dz in (0.05, 0.10, 0.16):
        robot.move_to([float(p[0]), float(p[1]), z0 + dz], settle=70)
    lifted = (M.body_pos(m, d, obj)[2] - robot.tcp_pos()[2]) > -0.11 and \
             M.grasp_force(m, d, obj) > 0.15

    # 3b. Hold steady and sample the sustained hold force — the gentle force the loop settles to
    #     while carrying (reported as the regulation set-point + its tracking RMSE). NOTE the CRACK
    #     test is the PEAK contact force (step 6): a sharp first-contact IMPACT is what shatters a
    #     fragile object, and the gentle closed-loop approach never spikes while a blind slam does.
    hold_samples = []
    for _ in range(34):
        robot.step(1)
        hold_samples.append(M.grasp_force(m, d, obj))
    held_force = float(np.median(hold_samples)) if hold_samples else 0.0
    # Honest steady-state force-tracking error during the hold (measured vs the HOLD_N target);
    # small but non-zero — the regulation quality, not a degenerate 0.000.
    track_rmse_N = (float(np.sqrt(np.mean([(s - HOLD_N) ** 2 for s in hold_samples])))
                    if (hold_samples and not open_loop) else None)

    # 4. Disturbance-rejection sub-trial: a downward load yanks the block while the WRIST
    #    force/torque sensor is read. The loop tightens (target -> GRIP_N, still < budget) to
    #    keep hold; the wrench is RAMPED in (no impulsive catch) and then CLEARED.
    wrist_base = M.wrist_ft(m, d)[0]
    wrist_peak = wrist_base
    retained = lifted
    if lifted:
        state["tgt"] = GRIP_N
        for k in range(34):
            frac = min(1.0, (k + 1) / 16.0)
            d.xfrc_applied[ob, :3] = DISTURB * frac
            robot.step(1)
            wrist_peak = max(wrist_peak, M.wrist_ft(m, d)[0])
        d.xfrc_applied[ob, :3] = 0.0
        state["tgt"] = HOLD_N
        robot.step(14)
        retained = M.grasp_force(m, d, obj) > 0.1

    # 5. Set the block straight back down into its cradle (purely vertical: no lateral
    #    spike), then release and retract.
    robot.move_to([float(p[0]), float(p[1]), z0 + 0.05], settle=70)
    robot.move_to([float(p[0]), float(p[1]), float(p[2]) + 0.002], settle=90, reach_tol=6e-3)
    robot.on_step = prev_hook
    robot.gripper(True)
    robot.hold(35)
    robot.move_to([float(p[0]), float(p[1]), z0 + 0.18], settle=90)
    robot.hold(50)

    # 6. Measure the outcome — everything read from the sim, nothing assumed.
    ep = M.body_pos(m, d, obj)
    upright = M.tilt_deg(m, d, obj) < 35.0
    placed = float(np.hypot(ep[0] - hx, ep[1] - hy)) < 0.06 and \
        ep[2] < scene.TABLE_H + 0.05 and upright
    peak = float(state["peak"])
    cracked = peak > budget                 # a force spike past the tolerance cracks the glass
    margin = budget - peak
    return {
        "placed": bool(placed),
        "cracked": bool(cracked),
        "retained_through_disturbance": bool(retained),
        "held_force_N": round(float(held_force), 2),
        "peak_grip_N": round(peak, 2),
        "force_budget_N": budget,
        "margin_N": round(float(margin), 2),
        "wrist_peak_N": round(float(wrist_peak), 2),
        "wrist_delta_N": round(float(wrist_peak - wrist_base), 2),
        "disturbance_N": round(float(np.linalg.norm(DISTURB)), 2),
        "settle_s": grasp_settle_s,
        "hold_track_rmse_N": round(track_rmse_N, 4) if track_rmse_N is not None else None,
        "mode": "open_loop" if open_loop else "closed_loop",
    }


def score(raw):
    placed = raw["placed"]
    cracked = raw["cracked"]
    if not placed:
        return 0.0, False, "block dropped / not returned to its cradle"
    if cracked:
        # Handled to completion but the grip force spiked past the budget: the glass cracks.
        return 0.4, False, (f"handled but CRACKED: peak {raw['peak_grip_N']} N "
                            f"> {raw['force_budget_N']} N tolerance")
    margin_frac = float(np.clip(raw["margin_N"] / raw["force_budget_N"], 0.0, 1.0))
    s = 0.85 + 0.15 * margin_frac          # full credit + a gentle bonus for force margin kept
    detail = (f"handled INTACT: peak {raw['peak_grip_N']} N "
              f"({raw['margin_N']} N under tolerance)")
    return float(np.clip(s, 0, 1)), True, detail


TRACK_SCHEDULE = [1.0, 1.5, 2.0, 1.2]    # reachable on the ~2 N parallel jaw


def force_tracking_trial(seed=0):
    """Grasp the glass block, then drive the grip-force loop through a stepped setpoint
    schedule and measure how well the MEASURED contact force tracks it — the stepped-setpoint
    force-regulation benchmark (commanded vs measured + per-segment settle/RMSE). Returns the
    Robot.grip_track trace; used for the README force-quality table and the tracking figure."""
    model, robot, ctx = build(seed)
    m, d = robot.m, robot.d
    p = M.body_pos(m, d, "glass")
    robot.gripper(True)
    robot.move_to([float(p[0]), float(p[1]), float(p[2]) + 0.13], settle=130)
    robot.move_to([float(p[0]), float(p[1]), float(p[2])], settle=120, reach_tol=6e-3)
    robot.grip_to_force("glass", TRACK_SCHEDULE[0], approach_step=12, max_ticks=200)
    return robot.grip_track("glass", TRACK_SCHEDULE)


def live(model, data, ctx):
    obj = ctx["obj"]
    f = M.grasp_force(model, data, obj)
    z = M.body_pos(model, data, obj)[2] - scene.TABLE_H
    state = "lifted" if z > 0.05 else "in cradle"
    cap = f"grip {f:.1f}/{FORCE_BUDGET_N:.1f} N  ·  {state}"
    return cap, float(np.clip(f / FORCE_BUDGET_N, 0, 1))
