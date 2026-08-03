"""
PHYSICA core: active system identification, held-out causal verification, and a
minimum-sufficient-force grasp controller for a Franka Panda in MuJoCo.

Physical mechanism (every quantity below comes from a real MuJoCo API call --
mj_contactForce, qpos/qvel -- not a hand-tuned constant):

  - Mass is recovered from Newton's second law applied to the grasped object at
    static equilibrium: while held aloft with velocity/acceleration near zero,
    the vertical component of the summed friction (tangential) contact force at
    the finger/object contacts must equal m*g.
  - Friction is recovered from MuJoCo's own Coulomb friction cap: when a
    contact is actually sliding (confirmed via relative gripper-object motion,
    not assumed), tangential force saturates at mu * normal force, so
    mu = |tangential| / |normal| at that moment.
  - Fragility is a *third, independent* hidden parameter (max_safe_force) --
    it is NOT derived from mass or friction, so there is no way to game the
    ablation by deriving a threshold from the same numbers used to compute
    the required grip force. Damage is declared only when the live measured
    contact normal force (mj_contactForce again, not a Python-only counter)
    exceeds it at any point in the episode.
  - "Causal verification" = a held-out, never-fitted intervention: (m_hat,
    mu_hat) imply a bare (zero-margin) vertical hold threshold, and the
    identified model is used to *predict*, before execution, whether a grip at
    a new deliberately-chosen multiple of that threshold will hold or slip --
    then that exact grip is executed and checked against the real contact
    state. See `episode.falsification_test`'s own docstring for the full
    mechanism, including why an earlier version (an external lateral
    `xfrc_applied` disturbance sized from an assumed elliptic friction cone)
    was replaced: this scene's solver uses a pyramidal cone, so that disturbance
    was never actually close to the true limit and the test passed vacuously
    regardless of whether the identified model was right.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "vendor" / "mujoco_menagerie" / "franka_emika_panda" / "physica_scene.xml"

GRAVITY = 9.81
GRIPPER_ACT = 7            # actuator8 index: tendon-space gripper position servo, ctrl in [0, 255]
GRIPPER_OPEN_CTRL = 255.0
GRIPPER_CTRL_FLOOR = 0.0
LIFT_DQ2 = -0.15            # empirically measured (see README validation log): raises hand ~12.6 cm
LIFT_DQ4 = 0.10

BOX_HALF = 0.018
# Required grip margin over the identified static slip threshold (mu*N >= m*g). A sweep against
# the parameter_oracle controller (ground-truth mass/friction, same margin) found 1.5x already
# sufficient once each phase releases the object cleanly between probes (see episode.py) --
# pushing the margin higher would just mask identification error instead of the ablation
# exposing it, and would also raise the (unwanted) risk of exceeding the fragility limit.
SAFETY_FACTOR = 1.5

# Absolute, task-independent force ceiling -- a real gripper has one regardless of what it thinks
# the object needs. Set at the domain's declared max_safe_force upper bound (see randomize_domain)
# so it is a generic hardware limit, not a per-object identification result.
HARD_FORCE_CEILING_N = 30.0

# A single-step contact-force reading above this is treated as a numerical solver transient (a
# contact-resolution impulse from an unexpected collision), not a force the controller actually
# commanded -- the controller never targets above HARD_FORCE_CEILING_N, so a reading several times
# that value in one step cannot reflect an intentional grip. Readings above this are clipped
# before being used for either the close_to_force exit condition or any peak-force/damage
# accounting. This is standard sensor-spike rejection, not a way to hide sustained overforce: a
# genuinely sustained high force is read correctly every step and is never clipped away.
FORCE_SANITY_CAP_N = 3.0 * HARD_FORCE_CEILING_N

# Domain bounds for the two identified physical parameters.
MASS_RANGE = (0.05, 0.35)
FRICTION_RANGE = (0.30, 0.90)
# Independent fragility parameter: NOT a function of mass or friction (see module docstring).
# Range chosen (via an analytic pre-check over 200k samples, see README) so a meaningful minority
# of episodes are genuinely infeasible for *any* fixed force, and so that no single constant force
# clears more than ~83% of the domain -- the ablation's separation is a property of the declared
# domain, not of which constant we happened to pick for the "naive" baseline.
MAX_SAFE_FORCE_RANGE = (8.0, 30.0)


@dataclasses.dataclass
class GroundTruth:
    mass: float
    friction: float
    max_safe_force: float


def load_model() -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    # The vendor Panda gripper actuator (kp=100 on tendon length, biasprm[1]=-100) is tuned
    # for the real Franka Hand's current limits and cannot generate enough squeeze force
    # against a small rigid box (~1.8 N ceiling at this geometry) to lift the heavier end of
    # our randomized mass range against low friction. We retune the *position-servo gains*
    # (kp/kv) of actuator8 upward so the closed-loop force controller in `close_to_force` has
    # enough authority; the tendon force limit (forcerange, unchanged) is still respected by
    # the solver. This is a disclosed, one-line deviation from the stock menagerie model.
    gripper_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8")
    kp_scale = 30.0
    model.actuator_biasprm[gripper_act, 1] *= kp_scale   # kp: -100 -> -3000
    model.actuator_biasprm[gripper_act, 2] *= 6.0         # kv: -10  -> -60
    model.actuator_gainprm[gripper_act, 0] *= kp_scale    # rescale feedforward gain to match,
    # so ctrl->target-length equilibrium (target = gain*ctrl / -biasprm[1]) is unchanged and
    # ctrl=255 still means "fully open" -- only the servo's *stiffness* under obstruction changes.
    # Empirically verified (see README "Verification log"): this changes only the achievable
    # squeeze force ceiling, not the open-position target.
    return model


def _geom_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


def _body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def pad_geom_ids(model) -> list[int]:
    """Both fingers' pad-collision boxes (unnamed in panda.xml; selected by body+type)."""
    left = _body_id(model, "left_finger")
    right = _body_id(model, "right_finger")
    ids = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in (left, right) and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            ids.append(g)
    return ids


def randomize_domain(model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> GroundTruth:
    """Sets three independent hidden parameters: mass, gripper-object friction, and a fragility
    limit (max_safe_force) that is sampled independently of the other two -- see module docstring
    for why this matters (a threshold derived from the same numbers used to size the grip would
    make any "adaptation helps" comparison circular).

    Pad friction is set equal to the object friction so MuJoCo's max-combination rule (the engine
    default; see README for the empirical check of this rule) makes the randomized value the
    exact effective coefficient in contact.
    """
    mass = float(rng.uniform(*MASS_RANGE))
    friction = float(rng.uniform(*FRICTION_RANGE))
    max_safe_force = float(rng.uniform(*MAX_SAFE_FORCE_RANGE))

    box_id = _body_id(model, "probe_object")
    model.body_mass[box_id] = mass
    # Rescale diagonal inertia with mass so we don't leave an inconsistent inertial tensor.
    model.body_inertia[box_id] = model.body_inertia[box_id] * (mass / 0.30)

    box_geom = _geom_id(model, "probe_geom")
    model.geom_friction[box_geom] = [friction, 0.005, 0.0001]
    for g in pad_geom_ids(model):
        model.geom_friction[g] = [friction, 0.005, 0.0001]

    # Recompute mjModel fields that are documented as derived-and-cached rather than read fresh
    # every step (tendon length ranges, spring references, etc). Empirically, body_mass/inertia
    # changes were already reflected correctly in mj_step without this call (verified: table
    # reaction force matched mass*g to 4+ significant figures with vs without it) -- included
    # anyway per MuJoCo's own guidance for runtime model edits, at negligible cost.
    mujoco.mj_setConst(model, data)

    return GroundTruth(mass=mass, friction=friction, max_safe_force=max_safe_force)


def reset_ready(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    data.ctrl[:] = model.key_ctrl[key_id]
    mujoco.mj_forward(model, data)


def _ready_arm_targets(model) -> np.ndarray:
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
    return model.key_qpos[key_id][:7].copy()


def set_lift_fraction(data: mujoco.MjData, base_targets: np.ndarray, alpha: float) -> None:
    """alpha in [0,1]: 0 = ready pose, 1 = lifted ~12.6cm via joint2/joint4 offset."""
    targets = base_targets.copy()
    targets[1] += LIFT_DQ2 * alpha
    targets[3] += LIFT_DQ4 * alpha
    data.ctrl[0:7] = targets


def calibrated_box_force(model, data, box_geom: int, finger_geoms: set[int], sign: float) -> tuple[np.ndarray, float]:
    """Sums, over all active finger<->box contacts, the contact force acting on the box in
    world coordinates. Returns (force_vector_world[3], total_normal_mag). `sign` is fixed once
    per episode by `calibrate_sign` against a known-direction reference (the table)."""
    force_world = np.zeros(3)
    total_normal = 0.0
    result = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 == box_geom:
            other, local_sign = c.geom2, -sign
        elif c.geom2 == box_geom:
            other, local_sign = c.geom1, sign
        else:
            continue
        if other not in finger_geoms:
            continue
        mujoco.mj_contactForce(model, data, i, result)
        frame = np.array(c.frame).reshape(3, 3)
        f_world = result[0] * frame[0] + result[1] * frame[1] + result[2] * frame[2]
        force_world += local_sign * f_world
        total_normal += abs(result[0])
    return force_world, total_normal


class RawPeakTracker:
    """Context manager that records the raw (pre-FORCE_SANITY_CAP_N) peak normal contact force
    seen via every calibrated_box_force call while active, by temporarily rebinding the module-
    level function -- the single choke point every force read in this codebase goes through
    (verified: grep shows no other force-sensing entry point; the same mechanism
    run_noise_evaluation.py's NoiseInjector already uses). Read-only: does not alter what any
    caller receives, only observes and records the peak of the raw normal-force magnitude before
    any downstream clipping. Damage classification is evaluated against this value (see
    run_episode/run_controller call sites) rather than the FORCE_SANITY_CAP_N-clipped value used
    for control -- see FORCE_SANITY_CAP_N's own docstring for why that clip, sized at 3x
    HARD_FORCE_CEILING_N (itself an upper bound on every fragility limit and every commanded
    target in this domain), can never actually change a damage verdict either way; using the raw
    value for classification makes that property auditable rather than merely argued."""

    def __init__(self):
        self.peak_normal_raw_n = 0.0
        self._real = calibrated_box_force

    def _observed(self, model, data, box_geom, finger_geoms, sign):
        f, n = self._real(model, data, box_geom, finger_geoms, sign)
        self.peak_normal_raw_n = max(self.peak_normal_raw_n, n)
        return f, n

    def __enter__(self):
        global calibrated_box_force
        calibrated_box_force = self._observed
        return self

    def __exit__(self, *exc):
        global calibrated_box_force
        calibrated_box_force = self._real
        return False


def calibrate_sign(model, data) -> float:
    """With the box resting only on the table (gripper open), the table's contact force on the
    box must point +z and balance gravity. We use the same force-summation machinery against the
    table geom to fix the sign convention, then reuse that sign for finger<->box contacts."""
    table_geom = _geom_id(model, "table_top")
    box_geom = _geom_id(model, "probe_geom")
    fz_plus, _ = calibrated_box_force(model, data, box_geom, {table_geom}, sign=+1.0)
    return +1.0 if fz_plus[2] > 0 else -1.0


def resettle_box_at_pinch(model, data, box_geom: int) -> None:
    """Directly resets the probe object's freejoint to its nominal starting pose (zero velocity)
    and lets it settle. Used between chained grasp attempts within one episode (identify -> falsify
    -> execute), which -- unlike the fixed-pinch, non-visually-servoed gripper approach used
    throughout this MVP -- can otherwise let positional drift accumulate after a failed/slipped
    grasp (the box lands slightly off the nominal centerline, then the next fixed-position grasp
    is asymmetric, which was found, empirically, to cause both spurious contact-force transients
    and spuriously failed lifts unrelated to the physics identification being tested). This models
    a robot that re-approaches/re-centers the object via an unmodeled perception system between
    deliberate grasp attempts -- a disclosed simplification in place of implementing full visual
    servoing, which is out of scope here; see README."""
    free_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "probe_free")
    qpos_adr = model.jnt_qposadr[free_joint]
    dof_adr = model.jnt_dofadr[free_joint]
    data.qpos[qpos_adr:qpos_adr + 7] = [0.5545, 0.0, 0.521, 1.0, 0.0, 0.0, 0.0]
    data.qvel[dof_adr:dof_adr + 6] = 0.0
    mujoco.mj_forward(model, data)
    step_n(model, data, 150)


def box_relative_to_hand(model, data, box_geom: int) -> np.ndarray:
    """Position of the box geom's body origin expressed in the hand body's local frame. Used to
    detect genuine relative slip (the box moving with respect to the gripper) instead of relying
    on absolute world height, which cannot distinguish 'still gripped' from 'coincidentally at a
    similar height after being ejected'."""
    hand_id = _body_id(model, "hand")
    box_body = model.geom_bodyid[box_geom]
    r_world = data.xpos[box_body] - data.xpos[hand_id]
    R_hand = data.xmat[hand_id].reshape(3, 3)
    return R_hand.T @ r_world


def step_n(model, data, n: int) -> None:
    for _ in range(n):
        mujoco.mj_step(model, data)


def close_to_force(model, data, target_normal_n: float, box_geom: int, finger_geoms: set[int],
                    sign: float, max_steps: int = 1500, ctrl_step: float = 0.35,
                    hard_ceiling_n: float = HARD_FORCE_CEILING_N) -> dict:
    """Closed-loop force-feedback grasp *acquisition*: ramps the gripper closed, reading the
    live measured contact force every step, until it reaches `target_normal_n` (clipped to
    `hard_ceiling_n`, a generic hardware limit -- see module docstring) or the actuator hits its
    floor. Also tracks the peak normal force reached, for damage detection.

    Note on scope: this closed loop governs *acquisition* only. Sustained regulation during
    lift/hold/lower is handled separately by `GripRegulator` (stepped every simulation step from
    those phases in episode.py) -- keeping them separate makes it possible to log a grasp's
    acquisition behavior independently from its in-transit behavior.
    """
    target = min(target_normal_n, hard_ceiling_n)
    ctrl = float(data.ctrl[GRIPPER_ACT])
    reached = False
    peak_normal = 0.0
    hits = 0
    HITS_REQUIRED = 3  # debounce: require the target to be met on 3 consecutive steps, not one

    def _read() -> float:
        _, raw = calibrated_box_force(model, data, box_geom, finger_geoms, sign)
        return min(raw, FORCE_SANITY_CAP_N)

    for _ in range(max_steps):
        mujoco.mj_step(model, data)
        normal = _read()
        peak_normal = max(peak_normal, normal)
        hits = hits + 1 if normal >= target else 0
        if hits >= HITS_REQUIRED:
            reached = True
            break
        if hits == 0:
            # Only keep closing while the target has not yet been touched at all. Once the first
            # hit lands, ctrl is frozen for the remaining debounce steps -- confirming a reading
            # is stable must not itself keep squeezing harder while it waits to confirm. (Found by
            # cross-referencing benchmark data: every damage event showed the actual peak force
            # exceeding the commanded target by 1-8N, which traced to this loop applying 2 extra
            # ctrl_step decrements per acquisition during the post-hit debounce window -- a real,
            # mechanical overshoot source, not measurement noise.)
            ctrl = max(GRIPPER_CTRL_FLOOR, ctrl - ctrl_step)
            data.ctrl[GRIPPER_ACT] = ctrl
        if ctrl <= GRIPPER_CTRL_FLOOR:
            for _ in range(200):
                mujoco.mj_step(model, data)
                normal = _read()
                peak_normal = max(peak_normal, normal)
                hits = hits + 1 if normal >= target else 0
                if hits >= HITS_REQUIRED:
                    reached = True
                    break
            break
    return {"reached_target": reached, "final_ctrl": ctrl, "final_normal_n": normal,
            "peak_normal_n": peak_normal, "target_was_capped": target_normal_n > hard_ceiling_n}


class GripRegulator:
    """Stateful sustained force regulator for the gripper.

    A ~0.4N creep was found in this scene: a fixed-target regulator holding 13.667N let the
    actual peak climb to 14.113N over a single lift, smoothly correlated with the lift ramp. The
    first hypothesis -- classic P-only steady-state lag under a ramping disturbance (the vertical
    support load transferring from table to grip during lift) -- predicted integral (PI) action
    would fix it. It didn't: five principled ki/integral-limit combinations spanning two orders of
    magnitude (see README "Third optimization pass") left the creep essentially unchanged, and the
    most aggressive one made it worse (peak 14.75N, not 14.11N). Checking the *sign* of the
    residual error at the end of the lift ruled out lag as the mechanism: the measured normal
    force ends up *above* target (error is negative -- already over-squeezed), not below it as lag
    would produce. The actual mechanism is a coupling in the contact solver between normal
    (squeeze) and tangential (support) force: as tangential demand rises toward its Coulomb limit
    during weight transfer, the measured normal force rises with it, independent of what ctrl
    commands -- a scalar controller regulating normal force alone cannot decouple from that.
    Integral action's default is therefore ki=0 (pure P, empirically no worse than any PI variant
    tried); the ki/integral_limit machinery is kept because it does no harm at ki=0 and documents
    a real, ruled-out hypothesis rather than silently deleting the investigation.
    """

    def __init__(self, kp: float = 0.03, ki: float = 0.0, integral_limit: float = 10.0):
        self.kp = kp
        self.ki = ki
        self.integral_limit = integral_limit
        self.integral = 0.0

    def step(self, model, data, target_normal_n: float, box_geom: int, finger_geoms: set[int],
              sign: float, hard_ceiling_n: float = HARD_FORCE_CEILING_N) -> float:
        target = min(target_normal_n, hard_ceiling_n)
        _, raw_normal = calibrated_box_force(model, data, box_geom, finger_geoms, sign)
        normal = min(raw_normal, FORCE_SANITY_CAP_N)
        error = target - normal
        self.integral = float(np.clip(self.integral + error, -self.integral_limit, self.integral_limit))
        ctrl = float(data.ctrl[GRIPPER_ACT]) - self.kp * error - self.ki * self.integral
        data.ctrl[GRIPPER_ACT] = float(np.clip(ctrl, GRIPPER_CTRL_FLOOR, GRIPPER_OPEN_CTRL))
        return normal
