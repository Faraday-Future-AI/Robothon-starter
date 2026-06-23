"""The cascade engine: arm the machine, let the chain propagate, measure every stage.

No qpos is ever written to a prop during a run — the arm pushes the marble and from
there it is pure solver physics. Each stage's firing is detected from MjData, and a
predicted-vs-measured physics quantity is recorded for the fidelity table.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import numpy as np
import mujoco

from . import machine
from . import measure as M
from .robot import Robot

TABLE_H = machine.TABLE_H
G = 9.81
FALL_TILT = 45.0


@dataclass
class ChainResult:
    seed: int
    stages: list                      # [{n,name,principle,fired,measured}]
    completed: bool
    failure_stage: int                # 0 = completed; else first stage that did not fire
    n_dom: int
    n_dom_fell: int
    physics: list = field(default_factory=list)   # predicted-vs-measured rows
    arm_push_mm: float = 0.0          # measured marble displacement caused by the arm

    def as_dict(self):
        return asdict(self)


def arm(robot: Robot, meta) -> float:
    """The robot's contribution: closed-gripper push of the marble off the cup ledge.
    Returns the measured marble displacement (the arm's quantified effect)."""
    ps, pe = meta["push_start"], meta["push_end"]
    mb0 = M.body_pos(robot.m, robot.d, "marble").copy()
    robot.gripper(False)
    robot.move_to([ps[0], ps[1], ps[2] + 0.09], settle=120)
    robot.move_to(ps, settle=110)
    robot.move_to(pe, settle=90)                 # sweep the marble off the ledge
    robot.move_to([pe[0], pe[1], pe[2] + 0.14], settle=60)   # lift clear
    mb1 = M.body_pos(robot.m, robot.d, "marble")
    return float(np.linalg.norm(mb1[:2] - mb0[:2]) * 1000)


def _nudge(robot: Robot):
    """Open-loop baseline trigger (for the ablation): give the marble a blind +x kick
    instead of the contact-confirmed arm push."""
    j = robot.m.jnt_dofadr[mujoco.mj_name2id(robot.m, mujoco.mjtObj.mjOBJ_JOINT, "marble_f")]
    robot.d.qvel[j] = 0.15


def run_cascade(seed: int, on_step=None, use_arm=True, max_ticks=1500):
    """Build (seed), arm the machine, propagate the cascade, measure each stage."""
    model, meta = machine.build(seed)
    robot = Robot(model)
    robot.reset()
    M.settle(model, robot.d)

    m, d = robot.m, robot.d
    mb = M.bid(m, "marble"); ba = M.bid(m, "ball")
    bell_dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "bell_h")]
    pend_qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pend_h")]
    pend_dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pend_h")]
    st = {"exit_speed": None, "launch_v": None, "launch_pos": None, "land_x": None,
          "made": False, "bell_qmax": 0.0, "pend_ang": 0.0, "pend_vel": 0.0, "pend_series": []}

    # Monitor every control tick — from the moment arming begins through the whole cascade,
    # so events that fire DURING the arm push (the marble exits the chute) are captured.
    def monitor(rb):
        p = rb.d.xpos[ba]
        if st["exit_speed"] is None and rb.d.xpos[mb][0] > meta["chute_exit_x"]:
            st["exit_speed"] = M.lin_speed(rb.m, rb.d, "marble")
        if st["launch_v"] is None and p[0] > meta["plat_edge"] and p[2] < machine.PLAT_Z - 0.02:
            v = np.zeros(6); mujoco.mj_objectVelocity(rb.m, rb.d, mujoco.mjtObj.mjOBJ_BODY, ba, v, 0)
            st["launch_v"] = (float(v[3]), float(v[5]))
            st["launch_pos"] = (float(p[0]), float(p[2]))
        if st["launch_v"] is not None and st["land_x"] is None and p[2] < TABLE_H + 0.03:
            st["land_x"] = float(p[0])               # first touchdown after the launch
        if np.hypot(p[0] - meta["basket"][0], p[1] - meta["basket"][1]) < 0.06 and p[2] < TABLE_H + 0.05:
            st["made"] = True
        st["bell_qmax"] = max(st["bell_qmax"], abs(float(rb.d.qvel[bell_dof])))
        # pendulum: track max swing angle + log the (signed) angle series for period analysis
        ang = float(rb.d.qpos[pend_qadr])
        st["pend_ang"] = max(st["pend_ang"], abs(ang))
        st["pend_vel"] = max(st["pend_vel"], abs(float(rb.d.qvel[pend_dof])))
        st["pend_series"].append(ang)
        if on_step is not None:
            on_step(rb)
    robot.on_step = monitor

    arm_mm = 0.0
    if use_arm:
        arm_mm = arm(robot, meta)
    else:
        _nudge(robot)
    for _ in range(max_ticks):                   # let the cascade propagate and settle
        robot.step(1)

    exit_speed = st["exit_speed"]; launch_v = st["launch_v"]; made = st["made"]; bell_qmax = st["bell_qmax"]
    pend_ang = st["pend_ang"]; pend_vel = st["pend_vel"]
    tilts = [M.tilt_deg(m, d, nm) for nm in meta["dom_names"]]
    n_fell = sum(t >= FALL_TILT for t in tilts)
    n = len(meta["dom_names"])

    # --- stage firing + measured quantities ---
    s1 = exit_speed is not None
    s_pend = pend_ang > 0.40                       # pendulum swings past ~23 deg
    s2 = n_fell >= n - 1
    s3 = launch_v is not None
    s4 = made
    stages = [
        {"n": 1, "name": "Marble Run", "principle": "Gravity & rolling friction",
         "fired": bool(s1), "measured": {"exit_speed_mps": round(exit_speed or 0.0, 3)}},
        {"n": 2, "name": "Pendulum", "principle": "Energy conservation (KE<->PE)",
         "fired": bool(s_pend), "measured": {"max_swing_deg": round(float(np.degrees(pend_ang)), 1)}},
        {"n": 3, "name": "Domino Chain", "principle": "Momentum transfer",
         "fired": bool(s2), "measured": {"dominoes_toppled": f"{n_fell}/{n}"}},
        {"n": 4, "name": "Launch Ramp", "principle": "Energy -> projectile",
         "fired": bool(s3), "measured": {"launch_vx_mps": round((launch_v or (0, 0))[0], 3),
                                         "launch_vz_mps": round((launch_v or (0, 0))[1], 3)}},
        {"n": 5, "name": "Basket", "principle": "Projectile into a target",
         "fired": bool(s4), "measured": {"ball_in_basket": bool(made), "bell_qvel": round(bell_qmax, 2)}},
    ]
    fired = [st["fired"] for st in stages]
    completed = all(fired)
    failure_stage = 0 if completed else (fired.index(False) + 1)

    # --- predicted-vs-measured physics fidelity ---
    physics = []
    if exit_speed is not None:
        # Energy: ideal frictionless rolling vs measured — the gap IS the friction loss
        # (a real, pedagogical K12 observation, not a failed prediction).
        drop = 0.12                                          # cup height above the platform
        v_roll = np.sqrt(2 * G * drop) * np.sqrt(5.0 / 7.0)  # solid sphere rolling w/o slipping
        loss = (1 - (exit_speed / v_roll) ** 2) * 100
        physics.append({"stage": 1, "quantity": "marble exit speed (m/s)",
                        "ideal_frictionless": round(float(v_roll), 3), "measured": round(exit_speed, 3),
                        "energy_lost_to_friction_pct": round(float(loss), 0)})
    pend_series = np.asarray(st["pend_series"], dtype=float)
    if pend_ang > 0.1 and pend_series.size > 40:
        # PERIOD test (robust to the impact transient): after the first peak the bob swings
        # FREELY; its oscillation period must match the simple-pendulum law T=2*pi*sqrt(L/g)
        # (finite-amplitude corrected). A measured-vs-analytic period is a clean energy/SHM
        # demonstration that does not depend on the noisy contact impulse.
        L = meta["pend_L"]
        dt_ctrl = robot.substeps * m.opt.timestep          # control-tick spacing (s)
        ipk = int(np.argmax(np.abs(pend_series)))           # first (impact) peak
        seg = pend_series[ipk:]
        idx = np.where(np.diff(np.sign(seg)) != 0)[0]       # zero-crossings of the free swing
        # linear-interpolate each crossing to sub-tick precision (seg[i] and seg[i+1] bracket 0)
        cross_t = [(i + seg[i] / (seg[i] - seg[i + 1])) * dt_ctrl for i in idx
                   if seg[i] != seg[i + 1]]
        if len(cross_t) >= 3:
            T_meas = 2.0 * float(np.median(np.diff(cross_t)))
            theta = float(pend_ang)
            T_theory = 2 * np.pi * np.sqrt(L / G) * (1 + theta ** 2 / 16.0)   # finite-amplitude
            physics.append({"stage": 2, "quantity": "pendulum period (s)",
                            "predicted_period_s_finite_amplitude": round(float(T_theory), 3),
                            "predicted_period_s_small_angle": round(float(2 * np.pi * np.sqrt(L / G)), 3),
                            "measured": round(T_meas, 3),
                            "abs_err_ms": round(abs(T_meas - T_theory) * 1000, 1),
                            "max_swing_deg": round(float(np.degrees(theta)), 1),
                            "note": "ideal simple-pendulum law T=2*pi*sqrt(L/g) with finite-amplitude "
                                    "correction (1+theta^2/16); period is seed-invariant (L fixed)"})
    if launch_v is not None and st["launch_pos"] is not None and st["land_x"] is not None:
        vx, vz = launch_v
        x0, z0 = st["launch_pos"]
        # Ballistic flight (no air friction): predict touchdown x from the MEASURED launch
        # state, compare to the MEASURED landing. This isolates pure projectile motion.
        h = z0 - (TABLE_H + 0.016)
        t = (vz + np.sqrt(max(vz * vz + 2 * G * h, 0))) / G
        x_pred = x0 + vx * t
        physics.append({"stage": 4, "quantity": "projectile landing x (m)",
                        "predicted": round(float(x_pred), 3), "measured": round(st["land_x"], 3),
                        "abs_err_mm": round(abs(st["land_x"] - x_pred) * 1000, 1),
                        "note": "analytic parabola from measured launch velocity vs MuJoCo (no air friction)"})

    res = ChainResult(seed=seed, stages=stages, completed=completed, failure_stage=failure_stage,
                      n_dom=n, n_dom_fell=n_fell, physics=physics, arm_push_mm=round(arm_mm, 1))
    return res, robot, meta
