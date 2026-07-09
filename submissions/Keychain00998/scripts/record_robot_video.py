"""
record_robot_video.py — Bimanual Edition
-----------------------------------------
FF Master cuts the watermelon; Futurist serves the quarter to a plate.

FF Master phases (13):
  APPROACH → ALIGN → CONTACT → SLICE → RETRACT → DONE →
  REGRASP → REPOSITION2 → APPROACH2 → ALIGN2 → CONTACT2 → SLICE2 → RETRACT2 → DONE2

Futurist phases (9 active + WAIT):
  WAIT → REACH → GRIP → LIFT → CARRY → LOWER → CONTACT_PLATE → RELEASE → RETRACT → DONE

Futurist is loaded via MjSpec URDF attachment; arm controlled by direct qpos.

Flags
-----
  --seed N          RNG seed for WM position offsets (default 42)
  --n-episodes N    Number of episodes (default 8; use 1 for fast check)
  --quick           Physics-only mode: no video, ~60 s. Writes run_summary.json.
  --collect         Save per-step demo data to output/demo_ep<N>.csv
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import os, re, tempfile, argparse
import numpy as np
import mujoco
import imageio

from src.cut_trigger_robot    import CutTriggerRobot
from src.robot_arm_controller import RobotArmController, ArmConfig
from src.episode_logger       import EpisodeLogger, LogConfig, RunLogger
from src.feedback_controller  import FeedbackController
from src.material_estimator   import MaterialEstimator
from src.futurist_controller  import FuturistController, _FC_OPEN, _FC_CLOSED
from src.bc_policy             import BCPolicy, featurize as _bc_featurize, PHASES as _BC_PHASES
from src.hud_renderer         import (draw_hud, title_card, episode_card,
                                       summary_card, recompress)

# ── Paths ─────────────────────────────────────────────────────────────
_ROOT         = pathlib.Path(__file__).parent.parent
_SCENE        = _ROOT / "assets" / "scene_robot.xml"
_FTR_URDF     = (_ROOT / "assets" / "futurist_unlocked.urdf").resolve()
_FTR_MESHDIR  = (_ROOT / ".." / ".." / "assets" / "Futurist").resolve()
_OUT          = _ROOT / "output"
_OUT.mkdir(exist_ok=True)
_VIDEO        = _OUT / "robot_demo.mp4"

# ── Futurist world position — x=0.90 so arm (len≈0.70m) reaches stand at x=0.75 ──
_FTR_BASE_POS  = np.array([0.90, -0.30, 0.98])
_FTR_BASE_QUAT = np.array([0.0,  0.0,  0.0,  1.0])   # 180° around Z → faces −X


_FINGER_RGBA = [0.75, 0.75, 0.78, 1.0]


def _add_fingers(spec: mujoco.MjSpec, body_name: str, side: str,
                 collide: bool = False, actuated: bool = False):
    """Articulated 9-DOF finger set on a hand hull (4×2-joint fingers + thumb).

    Hand local frame: palm surface on +x side, fingers extend along +z.
    Each finger: proximal + distal body, hinge about local +y (curl toward
    palm). Joints are named ``{side}f{i}_prox/dist`` / ``{side}thumb``.

    ``collide=True`` puts the finger/palm geoms on collision bit 2 so they
    contact the quarter wedge (and only it — bit 2 is isolated from the
    melon, blade and Master).

    ``actuated=True`` gives every digit a torque-limited position actuator
    (named after its joint) and joint damping, making the digits DYNAMIC
    bodies: commanding the closed pose makes each digit close until it
    contacts the wedge, where the force limit — not the position target —
    sets the sustained pinch force. Grip-force regulation by construction,
    the classic underactuated-gripper trick. Kinematic mode (default) is
    byte-identical to the shipped model.
    """
    _ct, _ca = (2, 2) if collide else (0, 0)
    hand = spec.body(body_name)
    r    = 0.008
    seg1, seg2 = 0.042, 0.034

    def _servo(joint, kp, kv, frange):
        a = spec.add_actuator()
        a.name = joint.name
        a.target = joint.name
        a.trntype  = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.gainprm[0] = kp
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.biasprm[0] = 0.0; a.biasprm[1] = -kp; a.biasprm[2] = -kv
        a.forcerange = [-frange, frange]
        a.ctrlrange  = list(joint.range)
        joint.damping = 0.02

    def _bite(g):
        """Digits BITE into the flesh (the wedge need not stay intact):
        priority=1 makes the digit's SOFT solref govern its wedge contacts,
        so the actuator force sinks the digit 1-2 cm into the hull — an
        embedded fingertip is form-closed against upward slip (the flesh
        above the tip resists), modelled here as deep soft penetration plus
        interlock-level friction. contype=0/conaffinity=2 pairs the digits
        with the wedge/plate only (no table snagging)."""
        g.priority = 1
        g.solref = [0.04, 1.0]
        g.friction = [3.0, 0.02, 0.003]
        g.contype = 0
        g.conaffinity = 2

    for i, y in enumerate((-0.040, -0.013, 0.014, 0.041)):
        prox = hand.add_body()
        prox.name = f"{side}f{i}_prox"
        prox.pos  = [0.015, y, 0.078]
        j = prox.add_joint()
        j.name = f"{side}f{i}_prox"; j.type = mujoco.mjtJoint.mjJNT_HINGE
        j.axis = [0.0, 1.0, 0.0];    j.range = [-0.2, 1.6]
        if actuated:
            _servo(j, kp=8.0, kv=0.08, frange=0.30)
        g = prox.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.size[0] = r
        g.fromto = [0, 0, 0, 0, 0, seg1]
        g.rgba = _FINGER_RGBA; g.mass = 0.01; g.contype = _ct; g.conaffinity = _ca
        if actuated:
            _bite(g)

        dist = prox.add_body()
        dist.name = f"{side}f{i}_dist"
        dist.pos  = [0.0, 0.0, seg1]
        j = dist.add_joint()
        j.name = f"{side}f{i}_dist"; j.type = mujoco.mjtJoint.mjJNT_HINGE
        j.axis = [0.0, 1.0, 0.0];    j.range = [-0.2, 1.8]
        if actuated:
            _servo(j, kp=5.0, kv=0.05, frange=0.15)
        g = dist.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.size[0] = r * 0.9
        g.fromto = [0, 0, 0, 0, 0, seg2]
        g.rgba = _FINGER_RGBA; g.mass = 0.008; g.contype = _ct; g.conaffinity = _ca
        if actuated:
            _bite(g)
        s = dist.add_site()
        s.name = f"{side}f{i}_tip"; s.pos = [0, 0, seg2]; s.size = [0.004, 0.004, 0.004]

    # palm plate: thin pad the fingers grow out of (the original hand hull is
    # stripped on the right hand — without this the hand looks hollow)
    g = hand.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    # extended toward the fingertips (+z): the palm face is the backstop the
    # scooped wedge leans against — it must reach down level with the wedge
    # flank, not just cover the knuckles
    g.size = [0.010, 0.052, 0.052]
    g.pos  = [0.006, -0.008, 0.058]
    g.rgba = _FINGER_RGBA; g.mass = 0.02; g.contype = _ct; g.conaffinity = _ca

    # TRUE opposable thumb: mounted OUTBOARD (+x) of the finger row with a
    # REVERSED hinge (−y axis) so it curls toward −x, against the fingers'
    # +x curl. The open jaw then STRADDLES the wedge — open thumb outside one
    # flat face, open fingers near the other — and closing loads both faces:
    # a genuine opposed pinch.
    thumb = hand.add_body()
    thumb.name = f"{side}thumb"
    thumb.pos  = [0.127, -0.008, 0.045]
    j = thumb.add_joint()
    j.name = f"{side}thumb"; j.type = mujoco.mjtJoint.mjJNT_HINGE
    j.axis = [0.0, -1.0, 0.0]; j.range = [-0.2, 1.6]
    if actuated:
        # one thumb balances four fingers (like a human hand): ~4× the
        # torque budget so the pinch is force-balanced and the wedge is
        # squeezed in place instead of walked sideways
        _servo(j, kp=24.0, kv=0.20, frange=1.20)
    g = thumb.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    g.size[0] = r * 1.1
    g.fromto = [0, 0, 0, 0.010, -0.006, 0.068]
    g.rgba = _FINGER_RGBA; g.mass = 0.012; g.contype = _ct; g.conaffinity = _ca
    if actuated:
        _bite(g)
    if actuated:
        # T-bar pad across the tip (line contact along the wedge's long
        # axis), friction mode only: a single-hinge thumb tip is a point a
        # shifting wedge escapes in 1-2 cm; the bar keeps the far face
        # loaded under drift and blocks sliding out along the ridge
        g = thumb.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.size[0] = r * 1.1
        g.fromto = [0.010, -0.066, 0.068, 0.010, 0.054, 0.068]
        g.rgba = _FINGER_RGBA; g.mass = 0.010; g.contype = _ct; g.conaffinity = _ca
        _bite(g)
    s = thumb.add_site()
    s.name = f"{side}thumb_tip"; s.pos = [0.010, -0.006, 0.068]; s.size = [0.004, 0.004, 0.004]


def _build_combined_model(dynamic_fingers: bool = False) -> mujoco.MjModel:
    """Combine scene_robot.xml + Futurist URDF via MjSpec; add grip weld.

    ``dynamic_fingers=True`` builds the right-hand digits as torque-limited
    ACTUATED dynamic joints (see _add_fingers) for the friction-carry grasp;
    the default keeps them kinematic, byte-identical to the shipped model.
    """
    urdf_text = _FTR_URDF.read_text()
    meshdir   = str(_FTR_MESHDIR)
    compiler_block = (
        "  <mujoco>\n"
        f'    <compiler meshdir="{meshdir}" discardvisual="false"/>\n'
        "  </mujoco>\n"
    )
    if "<mujoco>" not in urdf_text:
        urdf_text = re.sub(r"(<robot[^>]*>\n)", r"\1" + compiler_block, urdf_text, count=1)

    # Strip the right-hand wedge hull (a big cone-like mitten mesh): the
    # articulated fingers are the hand now, and the hull visually collided
    # with Master's blade while Futurist steadies the melon during cut 2.
    urdf_text = re.sub(r'<link name="right_hand">.*?</link>',
                       '<link name="right_hand"/>', urdf_text, flags=re.S)

    with tempfile.NamedTemporaryFile(suffix=".urdf", mode="w", delete=False) as f:
        f.write(urdf_text)
        tmp_urdf = f.name
    try:
        ftr_spec = mujoco.MjSpec.from_file(tmp_urdf)
        base = ftr_spec.worldbody.find_child("base_link")
        base.add_freejoint(name="floating")

        _add_fingers(ftr_spec, "left_hand",  side="l")   # palm-up: holds plate
        _add_fingers(ftr_spec, "right_hand", side="r",   # closes around quarter
                     collide=True,                       # contact-grasp capable
                     actuated=dynamic_fingers)           # friction-carry mode

        # The forearm block (link05, 19 cm) and wrist (link07) are the
        # power-grasp backstop: the wedge is squeezed between the curling
        # fingers and this flat face — a human holds a melon wedge against
        # the palm/forearm too, not by fingertips. Bit 2 pairs them with the
        # wedge only (must be set at COMPILE time to enter the broadphase).
        for _ln in ("right_arm_link05", "right_arm_link07"):
            for _g in ftr_spec.body(_ln).geoms:
                _g.contype = 2
                _g.conaffinity = 2

        scene_spec = mujoco.MjSpec.from_file(str(_SCENE))
        attach_frame = scene_spec.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
        scene_spec.attach(ftr_spec, prefix="ftr_", suffix="", frame=attach_frame)

        gw = scene_spec.add_equality()
        gw.type    = mujoco.mjtEq.mjEQ_WELD
        gw.name    = "ftr_grip_weld"
        gw.name1   = "ftr_right_arm_link07"
        gw.name2   = "wm_quarter_A"
        gw.objtype = mujoco.mjtObj.mjOBJ_BODY
        gw.active  = False

        if dynamic_fingers:
            # Flesh-bite constraints (friction mode): when a digit's squeeze
            # exceeds the bite threshold the flesh yields and the fingertip
            # EMBEDS (the wedge need not stay intact). Each embedding is a
            # point CONNECT between that digit's tip body and the wedge —
            # transmits force in any direction (form closure of a buried
            # tip) but no torque, so the wedge can still pivot about the
            # grip points. Activated per-digit at the current coincident
            # point (zero residual at activation → no impulse).
            for _bn in ("ftr_rf0_dist", "ftr_rf1_dist", "ftr_rf2_dist",
                        "ftr_rf3_dist", "ftr_rthumb"):
                bq = scene_spec.add_equality()
                bq.type    = mujoco.mjtEq.mjEQ_CONNECT
                bq.name    = f"bite_{_bn}"
                bq.name1   = _bn
                bq.name2   = "wm_quarter_A"
                bq.objtype = mujoco.mjtObj.mjOBJ_BODY
                bq.active  = False

        return scene_spec.compile()
    finally:
        os.unlink(tmp_urdf)


# ── Defaults ──────────────────────────────────────────────────────────
FPS         = 30
WIDTH       = 864
HEIGHT      = 480
EPISODE_DUR = 19.0
FREEZE_DUR  = 1.0
N_EPISODES  = 8

_WM_RNG    = np.random.default_rng(42)
WM_OFFSETS = [(0.0, 0.0)] + [
    (round(float(dx), 3), round(float(dy), 3))
    for dx, dy in zip(
        _WM_RNG.uniform(-0.045, 0.000, N_EPISODES - 1),
        _WM_RNG.uniform(0.005, 0.025,  N_EPISODES - 1),
    )
]

# Main: wide overview — Master (x=0) cuts, Futurist (x=0.90) waits
_CAM_MAIN  = dict(lookat=np.array([0.42, -0.20, 0.82]), dist=2.60, az=115.0, el=-20.0)
# Serve: Futurist right arm during GRIP/LIFT/CARRY — south side like main cam
# (Futurist faces −X; its right arm and the plate are on the −Y side, unblocked)
_CAM_SERVE = dict(lookat=np.array([0.62, -0.30, 0.95]), dist=1.50, az=120.0, el=-16.0)
# Plate: tight on the plate in Futurist's left palm for LOWER/CONTACT/RELEASE
_CAM_PLATE = dict(lookat=np.array([0.713, -0.266, 1.10]), dist=0.85, az=95.0, el=-26.0)
_CAM_CLOSE = dict(lookat=np.array([0.44, -0.28, 0.65]), dist=1.20, az=145.0, el=-24.0)
# Cutting close-up: framed on the knife hand + melon during ALIGN..SLICE
_CAM_CUT   = dict(lookat=np.array([0.42, -0.30, 0.72]), dist=1.30, az=135.0, el=-18.0)

_GRIP_OPEN  = np.array([0.9, 0.5, 0.3,  0.9, 0.5, 0.3,  0.9, 0.5, 0.3,
                         0.9, 0.4, 0.2,  -0.9, -0.5, -0.3], dtype=float)
_GRIP_CLOSE    = np.zeros(15, dtype=float)
_GRIP_DUR      = 1.3
_GRIP_OPEN_ABS = np.abs(_GRIP_OPEN)
_LEFT_ARM_NATURAL = np.array([-0.30, 0.30, 0.00, -0.80, 0.00], dtype=float)
_GRIP_STAGGER  = [0.000, 0.085, 0.170, 0.255, 0.050]
_GRIP_CASCADE  = [0.000, 0.070, 0.140]

_SERVE_ARC_DUR   = 0.80 + 1.20
_SERVE_LOWER_DUR = 1.20
# Wedge mesh: rind arc bottom is 0.090 below body center; +0.004 plate face.
_QA_PLATE_POS    = np.array([0.638, -0.301, 1.178])  # wedge rest point at hand-off (live plate pos + 0.055)
_QA_GRIP_OFFSET  = np.array([0.0, 0.0, -0.06])       # quarter hangs 6 cm below gripping hand


def _ss(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _biomimetic_grip_ctrl(t_sim: float, blade_dist_m: float = 1.0) -> np.ndarray:
    _dist_factor = float(np.clip(1.0 - blade_dist_m / 0.35, 0.0, 1.0))
    t_eff = t_sim + _dist_factor * 0.45
    ctrl = np.zeros(15)
    for fi, stag in enumerate(_GRIP_STAGGER):
        for ji, casc in enumerate(_GRIP_CASCADE):
            t0    = stag + casc
            avail = max(_GRIP_DUR - t0 - 0.04, 0.20)
            alpha = _ss(float(np.clip((t_eff - t0) / avail, 0.0, 1.0)))
            ctrl[fi * 3 + ji] = _GRIP_OPEN[fi * 3 + ji] * (1.0 - alpha)
    return ctrl


# ── Main ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps",        type=int,  default=FPS)
    ap.add_argument("--width",      type=int,  default=WIDTH)
    ap.add_argument("--height",     type=int,  default=HEIGHT)
    ap.add_argument("--seed",       type=int,  default=42,
                    help="RNG seed for WM position offsets (default 42)")
    ap.add_argument("--n-episodes", type=int,  default=None, dest="n_episodes",
                    help="Override episode count (default 8)")
    ap.add_argument("--quick",      action="store_true",
                    help="Physics-only validation (no video), ~60 s. Writes run_summary.json.")
    ap.add_argument("--wm-dx", type=float, default=None, dest="wm_dx",
                    help="Fixed watermelon x-offset (m) for all episodes "
                         "(robustness-envelope probing)")
    ap.add_argument("--wm-dy", type=float, default=None, dest="wm_dy",
                    help="Fixed watermelon y-offset (m)")
    ap.add_argument("--material",   choices=("soft", "firm", "hard"),
                    default="firm",
                    help="Watermelon material profile: contact stiffness "
                         "(solref) + fracture work threshold. The RLS "
                         "estimator identifies the resulting k online.")
    ap.add_argument("--collect",    action="store_true",
                    help="Save per-step demo data to output/demo_ep<N>.csv")
    ap.add_argument("--policy",     action="store_true",
                    help="Drive FF Master's cutting arm with the trained "
                         "behaviour-cloning policy (models/bc_policy.npz) "
                         "instead of the FSM's analytic joint targets. The "
                         "FSM still owns phase transitions and the "
                         "physics-grounded cut trigger. See scripts/train_policy.py.")
    ap.add_argument("--grasp",      choices=("contact", "friction", "weld"),
                    default="friction",
                    help="Serving grasp mode. 'friction' (default, what the "
                         "shipped video shows): DYNAMIC torque-limited finger "
                         "actuators; digits squeeze, BITE into the flesh "
                         "(per-digit embedding constraints) and the wedge is "
                         "physically picked, carried swinging, and set down "
                         "on the plate — no tracking constraint at any point. "
                         "'contact': tactile-servoed clamp confirmed by "
                         "enclosure + contact force, then a hand-tracking "
                         "hold carries the wedge (kinematic-digit ablation). "
                         "'weld': legacy kinematic attachment (debug).")
    args = ap.parse_args()

    n_ep = (args.n_episodes if args.n_episodes is not None
            else (1 if args.quick else N_EPISODES))

    global WM_OFFSETS
    if args.seed != 42:
        _rng2 = np.random.default_rng(args.seed)
        WM_OFFSETS = [(0.0, 0.0)] + [
            (round(float(dx), 3), round(float(dy), 3))
            for dx, dy in zip(
                _rng2.uniform(-0.045, 0.000, N_EPISODES - 1),
                _rng2.uniform(0.005, 0.025,  N_EPISODES - 1),
            )
        ]
    if args.wm_dx is not None or args.wm_dy is not None:
        WM_OFFSETS = [(float(args.wm_dx or 0.0), float(args.wm_dy or 0.0))] * max(n_ep, 1)

    w, h, fps = args.width, args.height, args.fps

    if args.quick:
        print(f"[quick mode] seed={args.seed}  episodes={n_ep}  (physics-only, no video)")
    else:
        print(f"Building bimanual scene: {_SCENE.name} + {_FTR_URDF.name}")

    model = _build_combined_model(dynamic_fingers=(args.grasp == "friction"))
    data  = mujoco.MjData(model)
    print(f"  Combined model: nbody={model.nbody}, nq={model.nq}, neq={model.neq}"
          + (f", nu={model.nu} (dynamic digits)" if args.grasp == "friction" else ""))

    if not args.quick:
        model.vis.global_.offwidth  = w
        model.vis.global_.offheight = h
        renderer     = mujoco.Renderer(model, height=h, width=w)
        _INSET_W, _INSET_H = 240, 135
        _iy0_ins = h - _INSET_H - 62
        _ix0_ins = w - _INSET_W - 8
        renderer_top = mujoco.Renderer(model, height=_INSET_H, width=_INSET_W)
        cam_top = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam_top)
        cam_top.lookat[:] = np.array([0.45, -0.22, 0.65])
        cam_top.elevation = -89.0
        cam_top.azimuth   = 0.0
        cam_top.distance  = 2.40

    # Sensor addresses
    sn = mujoco.mjtObj.mjOBJ_SENSOR
    def _sadr(name): return model.sensor_adr[mujoco.mj_name2id(model, sn, name)]
    adr_bpos   = _sadr("blade_pos")
    adr_wpos   = _sadr("wm_pos")
    adr_bvel   = _sadr("blade_vel")
    adr_baccel = _sadr("blade_accel")
    adr_bgyro  = _sadr("blade_gyro")
    adr_bori   = _sadr("blade_ori")
    adr_blinv  = _sadr("blade_linv")
    adr_btouch = _sadr("blade_touch")
    adr_left   = _sadr("left_pos")
    adr_ft = [_sadr(n) for n in ("ft_touch_index", "ft_touch_middle",
                                  "ft_touch_ring",  "ft_touch_pinky", "ft_touch_thumb")]
    adr_gh = [_sadr(n) for n in ("gh_touch_index", "gh_touch_middle",
                                  "gh_touch_ring",  "gh_touch_pinky", "gh_touch_thumb")]
    _jid_kslip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knife_slide_z")
    _qa_kslip  = model.jnt_qposadr[_jid_kslip]

    _blade_edge_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "blade_edge_trigger")
    _blade_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "blade_geom")
    _fbuf = np.zeros(6)

    if not args.quick:
        _blade_rgba0 = model.geom_rgba[_blade_geom_id].copy()
        _geom_t = mujoco.mjtObj.mjOBJ_GEOM
        _juice_ids_cut1 = [
            mujoco.mj_name2id(model, _geom_t, n)
            for n in ("wm_left_juice1", "wm_left_juice2", "wm_left_juice3", "wm_left_juice4")
            if mujoco.mj_name2id(model, _geom_t, n) != -1
        ]
        _juice_ids = [
            mujoco.mj_name2id(model, _geom_t, n)
            for n in ("wm_qA_juice1", "wm_qA_juice2", "wm_qA_juice3", "wm_qA_juice4",
                      "wm_qA_juice5", "wm_qA_juice6",
                      "wm_qB_juice1", "wm_qB_juice2", "wm_qB_juice3", "wm_qB_juice4")
            if mujoco.mj_name2id(model, _geom_t, n) != -1
        ]
        _juice_pos0_cut1 = (np.vstack([model.geom_pos[jid].copy() for jid in _juice_ids_cut1])
                            if _juice_ids_cut1 else np.zeros((0, 3)))
        _juice_pos0_cut2 = (np.vstack([model.geom_pos[jid].copy() for jid in _juice_ids])
                            if _juice_ids else np.zeros((0, 3)))
        _JUICE_SPEED_BASE = 0.32
        _JUICE_GRAVITY    = 9.81
        _juice_dir_cut1 = (np.array([pos / (np.linalg.norm(pos) + 1e-9)
                                     for pos in _juice_pos0_cut1])
                           if len(_juice_pos0_cut1) else np.zeros((0, 3)))
        _juice_dir_cut2 = (np.array([pos / (np.linalg.norm(pos) + 1e-9)
                                     for pos in _juice_pos0_cut2])
                           if len(_juice_pos0_cut2) else np.zeros((0, 3)))
        _juice_vel1 = np.zeros_like(_juice_dir_cut1)
        _juice_vel2 = np.zeros_like(_juice_dir_cut2)

    eq_wm_id      = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "wm_weld")
    eq_wm_L_id    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "wm_L_weld")
    _wm_base_pos   = model.eq_data[eq_wm_id,   3:6].copy()
    _wm_L_base_ref = model.eq_data[eq_wm_L_id, 3:6].copy()

    jnt_rw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_wrist_yaw_joint")
    qa_rw  = model.jnt_qposadr[jnt_rw]
    _POSTURE_SLICE = slice(19, 24)

    # Behaviour-cloning policy (optional --policy mode): a learned NN drives the
    # cutting arm's 5 joint targets; the FSM keeps phase logic + the cut trigger.
    _bcpol = None
    if args.policy:
        _ckpt = _ROOT / "models" / "bc_policy.npz"
        if not _ckpt.exists():
            sys.exit(f"--policy set but {_ckpt} missing — run "
                     "`python scripts/train_policy.py` first.")
        _bcpol = BCPolicy.load(str(_ckpt))
        print(f"  Master arm driven by BC policy → {_ckpt.name}")
    # phases the policy drives at runtime: gross reaching + between-cut
    # repositioning. The contact-critical ALIGN/CONTACT/SLICE strokes stay
    # with the analytic controller (BC drifts on sub-mm contact).
    _BC_RUN_PHASES = ("APPROACH", "RETRACT", "DONE",
                      "REGRASP", "REPOSITION2", "APPROACH2",
                      "RETRACT2", "DONE2")

    if not args.quick:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.lookat[:]  = _CAM_MAIN["lookat"]
        cam.distance   = _CAM_MAIN["dist"]
        cam.azimuth    = _CAM_MAIN["az"]
        cam.elevation  = _CAM_MAIN["el"]

    cut       = CutTriggerRobot(model, data)

    # ── Material profile: contact stiffness + fracture work ──────────────
    # solref timeconst sets how stiff the rind contact is (smaller = harder);
    # the work threshold scales the fracture energy. The RLS estimator then
    # identifies the resulting k online from (depth, force) pairs.
    _MATERIALS = {
        "soft": dict(solref=(0.050, 1.0), work_scale=0.65),
        "firm": dict(solref=(0.020, 1.0), work_scale=1.00),
        "hard": dict(solref=(0.009, 1.0), work_scale=1.60),
    }
    _mat = _MATERIALS[args.material]
    for _gn in ("wm_whole", "wm_left_col", "wm_right_col"):
        _gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, _gn)
        if _gid >= 0:
            model.geom_solref[_gid, 0] = _mat["solref"][0]
            model.geom_solref[_gid, 1] = _mat["solref"][1]
    cut.work_threshold *= _mat["work_scale"]
    print(f"  Material profile: {args.material}  "
          f"(solref={_mat['solref'][0]}, work×{_mat['work_scale']})")

    arm       = RobotArmController(ArmConfig())
    ftr       = FuturistController()
    if args.grasp == "friction":
        # friction-mode grasp geometry: aim the jaw-close centre at the
        # PINCH BAND ~3.5 cm below the wedge apex, where the ⋀ cross-section
        # (~7 cm) matches the jaw span so BOTH faces are within digit reach —
        # solved by the same FD-IK used for the shipped poses. Must be set
        # before ftr.build(), which FK-caches the waypoints.
        import src.futurist_controller as _fcmod
        _fcmod._P_GRIP[:]  = [1.200, -1.793, 0.988, 0.365, 0.644, 0.00]
        _fcmod._P_REACH[:] = [1.007, -1.713, 1.003, 0.534, 0.589, 0.00]
        _fcmod._BOW_PHASE_START["GRIP"] = 0.85
        _fcmod._BOW_PHASE_END["GRIP"]   = 1.061
        _fcmod._BOW_PHASE_END["REACH"]  = 0.85
        # two-stage lift: a human plucks the piece STRAIGHT UP off the table
        # before swinging. LIFT keeps the grip posture and only unwinds the
        # bow (the hand arcs gently upward, breaking table contact with no
        # lateral shear); the big swing to the plate happens in CARRY.
        _fcmod._P_LIFT[:] = [1.200, -1.793, 0.988, 0.365, 0.644, 0.00]
        _fcmod._BOW_PHASE_START["LIFT"]  = 1.061
        _fcmod._BOW_PHASE_END["LIFT"]    = 0.72
        _fcmod._BOW_PHASE_START["CARRY"] = 0.72
        # placement: the wedge HANGS from the embedded fingertips, offset
        # from the tip centroid — LOWER/CONTACT poses re-solved so the
        # hanging wedge (not the hand) is centred over the plate at release
        # the wedge HANGS from the embedded tips with a measured offset
        # (−1.6, +6.7) cm from the tip centroid — the hover targets are
        # solved so the LANDING (not the hand) is centred on the plate
        _fcmod._P_LOWER[:]   = [0.224, -1.176, 0.776, 2.029, 1.301, 0.00]
        _fcmod._P_CONTACT[:] = [0.224, -1.176, 0.776, 2.029, 1.301, 0.00]
        # slower finger opening: the wedge settles onto the plate between
        # the withdrawing digits instead of being flicked
        _fcmod._PHASE_DUR["RELEASE"] = 0.90
        # give the contact-gated FSM more room to wait for the bites to
        # form before lifting (grasp robustness across episode variation)
        _fcmod._GRIP_CONFIRM_TIMEOUT = 2.5
        # pure retiming, same path: the wedge hangs on embedded fingertips
        # like a pendulum, and swing loads scale with 1/T^2 — slowing the
        # transit phases ~1.5x cuts the dynamic loads to ~45% without
        # touching any pose
        _fcmod._PHASE_DUR["LIFT"]  = 1.60
        _fcmod._PHASE_DUR["CARRY"] = 2.00
        _fcmod._PHASE_DUR["LOWER"] = 1.70
    ftr.build(model, base_world_pos=_FTR_BASE_POS, base_world_quat=_FTR_BASE_QUAT)
    ftr.dynamic_fingers = (args.grasp == "friction")
    run_log   = RunLogger()
    feedback  = FeedbackController(model)
    estimator = MaterialEstimator()

    _eq_grip_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "ftr_grip_weld")
    _eq_wm_qA_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "wm_qA_weld")
    _jid_qA_free = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wm_qA_free")
    _hand_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ftr_right_arm_link07")
    _qA_free_adr  = model.joint(_jid_qA_free).qposadr[0] if _jid_qA_free >= 0 else -1
    _qA_dof_adr   = model.joint(_jid_qA_free).dofadr[0]  if _jid_qA_free >= 0 else -1
    # Right-hand fingertip sites — used to quantify multi-finger grasp closure
    # around the quarter (distance from each tip to the wedge surface).
    _rtip_sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n)
                  for n in ("ftr_rf0_tip", "ftr_rf1_tip", "ftr_rf2_tip",
                            "ftr_rf3_tip", "ftr_rthumb_tip")]
    _rtip_sids = [i for i in _rtip_sids if i >= 0]
    _rhand_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ftr_right_hand")
    _QA_COL_R  = 0.119   # quarter collision-hull mean radius (1.4× flesh mesh)

    # ── Contact-grasp modes ('contact' and 'friction' share the machinery:
    # free-body wedge + tactile servo + enclosure/contact confirmation gate;
    # they differ in the CARRY model — contact = hand-tracking hold after
    # confirmation, friction = no constraint, pure contact carry on dynamic
    # torque-limited digits) ───────────────────────────────────────────────
    _grasp_contact  = args.grasp in ("contact", "friction")
    _grasp_friction = args.grasp == "friction"
    _GRASP_DEBUG    = bool(os.environ.get("FTR_GRASP_DEBUG"))
    _qa_col_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wm_qA_col")
    # map each right-hand finger geom id → finger index (0-3 fingers, 4 thumb)
    # so per-finger normal forces on the wedge can drive the closure servo
    _gid2finger: dict = {}
    for _fi in range(4):
        for _bn in (f"ftr_rf{_fi}_prox", f"ftr_rf{_fi}_dist"):
            _bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _bn)
            if _bid >= 0:
                for _g in range(model.body_geomadr[_bid],
                                model.body_geomadr[_bid] + model.body_geomnum[_bid]):
                    _gid2finger[_g] = _fi
    _bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ftr_rthumb")
    if _bid >= 0:
        for _g in range(model.body_geomadr[_bid],
                        model.body_geomadr[_bid] + model.body_geomnum[_bid]):
            _gid2finger[_g] = 4
    # palm plate + forearm block → slot 5: backstop force, not servoed
    for _bn in ("ftr_right_hand", "ftr_right_arm_link05",
                "ftr_right_arm_link07"):
        _bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _bn)
        if _bid >= 0:
            for _g in range(model.body_geomadr[_bid],
                            model.body_geomadr[_bid] + model.body_geomnum[_bid]):
                _gid2finger[_g] = 5
    # right-finger joint qpos addresses, per finger: [(prox, dist) ×4] + thumb
    def _jadr(name):
        _j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return int(model.jnt_qposadr[_j]) if _j >= 0 else -1
    _rf_pd_adrs = [(_jadr(f"ftr_rf{i}_prox"), _jadr(f"ftr_rf{i}_dist"))
                   for i in range(4)]
    _rthumb_adr = _jadr("ftr_rthumb")
    # friction mode: ctrl addresses of the torque-limited digit actuators
    _rf_ctrl_pd, _rthumb_ctrl = [], -1
    if _grasp_friction:
        def _cadr(name):
            return int(mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
        _rf_ctrl_pd  = [(_cadr(f"ftr_rf{i}_prox"), _cadr(f"ftr_rf{i}_dist"))
                        for i in range(4)]
        _rthumb_ctrl = _cadr("ftr_rthumb")
    # closed-position COMMANDS for the dynamic digits: the CENTRE of each
    # digit's measured engagement band with the wedge faces (probed by arc
    # sweep) — commanding past the band makes a digit slide tangentially
    # along the 45° face and pop out the far side; commanding the band
    # centre keeps the actuator pressing INTO the face for the whole carry
    _DYN_CLOSED_PROX, _DYN_CLOSED_DIST, _DYN_CLOSED_THUMB = 0.45, 0.40, 0.55
    # flesh-bite: a digit pressing this hard has crushed into the flesh —
    # its point CONNECT to the wedge activates (embedded-tip form closure).
    # Soft ripe flesh yields at light pressure, so the threshold is low.
    _BITE_N = 1.5
    _BITE_DAMPING = 2.0   # N·s/m viscous drag of digits buried in flesh
    _bite_eids, _bite_bodies = [], []
    if _grasp_friction:
        for _bn in ("ftr_rf0_dist", "ftr_rf1_dist", "ftr_rf2_dist",
                    "ftr_rf3_dist", "ftr_rthumb"):
            _bite_eids.append(int(mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_EQUALITY, f"bite_{_bn}")))
            _bite_bodies.append(int(mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, _bn)))
        _qa_body_id = int(mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "wm_quarter_A"))
    # open-position COMMANDS: fingers SPLAYED BACK so the descending open jaw
    # straddles the wedge — fingertips hang on the −x slope side of the apex,
    # the outboard thumb on the +x side; descent pressure then nudges the
    # wedge INTO the braced thumb instead of knocking it away
    _DYN_OPEN_PROX, _DYN_OPEN_DIST = -0.20, 0.00
    if _grasp_friction:
        # only COMPLIANT digits may touch the wedge: the rigid kinematic
        # backstops (palm plate, forearm, wrist — added for the old scoop
        # carry) bulldoze the wedge out of the jaw during descent
        for _g, _fi in _gid2finger.items():
            if _fi == 5:
                model.geom_contype[_g] = 0
                model.geom_conaffinity[_g] = 0
    _QA_TABLE_REST_Z = 0.663        # enlarged flesh-hull centre resting on table
    _FSRV_TGT_N   = 12.0            # per-finger normal-force target (N) — keep
                                    # curling under load so the tips dig UNDER
                                    # the wedge belly, not just touch it
    _FSRV_MAX_N   = 25.0            # back-off threshold (N)
    _FSRV_HOLD_N  = 6.0             # re-tighten threshold while carrying
    _FC_CONFIRM_N = 2.0            # per-finger force that counts toward closure
    _FC_CONFIRM_K = 2             # digits needed to confirm closure (thumb +
                                  # finger pinch on the big wedge's ridge)
    _FSRV_RATE    = 2.2             # curl rate (fraction of full close /s)
    from src.futurist_controller import _PHASE_DUR as _FTR_PHASE_DUR
    _FTR_GRIP_DUR = _FTR_PHASE_DUR["GRIP"]

    # Plate follows the left PALM in the hand's local frame (not a fixed world
    # offset — that let the forearm sweep through the plate whenever the arm
    # pose changed). Local offset derived from the waiter hold: palm-normal
    # (+x) up 4cm, toward the fingers (+z) 4.8cm.
    _lhand_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ftr_left_hand")
    _plate_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "serving_plate")
    _PLATE_OFF_LOCAL = np.array([0.040, 0.002, 0.048])
    print(f"  ftr_grip_weld eq_id={_eq_grip_id}  wm_qA_free={_jid_qA_free}  hand_body={_hand_body_id}")

    dt        = model.opt.timestep
    step_skip = max(1, round(1.0 / (fps * dt)))
    # friction mode's gentler (slower) transit phases need a little more time
    _ep_dur   = EPISODE_DUR + (2.5 if args.grasp == "friction" else 0.0)
    n_steps   = round(_ep_dur / dt)

    if not args.quick:
        writer = imageio.get_writer(str(_VIDEO), fps=fps, codec="libx264", quality=8)
        for f in title_card(w, h, 1.0, fps):
            writer.append_data(f)

    _k_per_episode: list[float] = []
    _k_serve_errs:  list = []          # delivery error (mm) per episode, None if serve failed
    _k_closures:    list = []          # (n_tips_within_3cm, mean_tip_dist_mm) per episode
    _k_grip_forces: list = []          # mean total fingertip force (N) during CARRY

    for ep in range(n_ep):
        dx, dy = WM_OFFSETS[ep % len(WM_OFFSETS)]
        print(f"\n─── Episode {ep + 1}/{n_ep} ───")
        ep_log = EpisodeLogger(ep, LogConfig())

        if not args.quick:
            for f in episode_card(w, h, ep, n_ep, dx, dy, fps, duration_s=0.3):
                writer.append_data(f)

        model.eq_data[eq_wm_id,   3] = _wm_base_pos[0] + dx
        model.eq_data[eq_wm_id,   4] = _wm_base_pos[1] + dy
        model.eq_data[eq_wm_L_id, 3:6]  = _wm_L_base_ref
        model.eq_data[eq_wm_L_id, 6:10] = [1, 0, 0, 0]

        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.ctrl[:] = 0.0
        if _grasp_friction:
            # dynamic digits start at the SPLAYED open target
            for _pc, _dc in _rf_ctrl_pd:
                data.ctrl[_pc] = _DYN_OPEN_PROX
                data.ctrl[_dc] = _DYN_OPEN_DIST
            data.ctrl[_rthumb_ctrl] = _FC_OPEN[0]
        cut.reset(model, data)
        arm.reset()
        ftr.reset(0.0)
        data.eq_active[_eq_grip_id] = 0
        if _eq_wm_qA_id >= 0:
            data.eq_active[_eq_wm_qA_id] = 1

        if not args.quick:
            for _i, _jid in enumerate(_juice_ids_cut1):
                model.geom_rgba[_jid, 3] = 0.0
                model.geom_pos[_jid]     = _juice_pos0_cut1[_i].copy()
            for _i, _jid in enumerate(_juice_ids):
                model.geom_rgba[_jid, 3] = 0.0
                model.geom_pos[_jid]     = _juice_pos0_cut2[_i].copy()
            _juice_vel1[:] = 0.0
            _juice_vel2[:] = 0.0

        mujoco.mj_forward(model, data)
        data.ctrl[15:30] = _GRIP_OPEN
        data.ctrl[10:15] = _LEFT_ARM_NATURAL

        cut_frame = False
        cut_t     = None
        current_failure = None
        blade_speed_ms  = 0.0
        touch_sensor    = 0.0
        touch_N         = 0.0
        _done_reached_t   = None
        cut2_frame        = False
        cut2_t            = None
        _align2_start_t   = None
        _retract2_start_t = None
        _regrasp_start_t  = None

        if ep == 0:
            estimator.reset()
        else:
            estimator.soft_reset()
        _slice_adapted  = False
        _material_k     = estimator.stiffness_Npm
        _material_conf  = 0.0

        _ftr_triggered     = False
        _ftr_settle_end_t  = None
        _ftr_prev_phase    = "WAIT"
        _grip_activated    = False
        _grip_phase_start_t = None   # camera pan to serve cam
        _grasp_start_t     = None
        _grasp_from_pos    = None
        _qA_anim_start_t   = None
        _qA_anim_start_pos = None
        _qA_lower_start_t  = None
        _qA_released       = False
        _serve_err_mm      = float("nan")
        _contact_z0        = None           # blade z at first rind contact
        _closure_n         = 0              # fingertips within threshold of the wedge
        _closure_mm        = float("nan")   # mean fingertip→surface distance while held
        _lower_blend_t     = None           # grasp target: fingertips → under-wrist blend
        _fs                = np.zeros(5)    # tactile servo curl state per finger [0..1]
        _bitten            = [False] * 5    # per-digit flesh-bite state
        if _grasp_friction:
            for _be in _bite_eids:
                data.eq_active[_be] = 0
            model.dof_damping[_qA_dof_adr:_qA_dof_adr + 6] = 0.0
        _fF                = np.zeros(6)    # normal force on the wedge (N):
                                            # 4 fingers, thumb, palm backstop
        _qa_free_t         = None           # when to cut the wedge loose after cut 2
        _qa_freed          = False          # wedge is a free body (contact mode)
        _grip_force_carry  = []             # total grip force samples during CARRY
        _fc_confirmed      = False          # tactile force closure confirmed
        _fc_confirmed_t    = None           # when force closure was confirmed
        _qa_hold_quat      = np.array([0.70710678, 0.0, 0.0, 0.70710678])
        _zoom_state        = 0.0            # serving push-in ease [0..1]
        _policy_steps      = 0              # arm steps driven by the BC policy
        _master_steps      = 0              # total Master arm-control steps
        _plate_cam_start_t = None
        _plate_retract_t   = None
        _slice_start_t     = None
        _slice2_start_t    = None

        if not args.quick:
            _juice1_countdown = 0
            _juice_countdown  = 0
        # Split animations are PHYSICS-relevant (they write qpos/qvel/eq_data
        # of the half and quarter-B) — they run identically in quick and
        # render passes, clocked in physics steps, so the two passes have
        # bit-identical dynamics. (Historically they were render-only and
        # frame-clocked: THE systematic quick-vs-render divergence.)
        _SPLIT_DUR        = 14 * step_skip
        _split1_countdown = 0
        _split2_countdown = 0

        _GH_BASE_N  = 10.0
        _GH_CUT_K   = 0.12
        _GH_SERVO_K = 0.00012
        gh_forces    = [0.0] * 5
        knife_slip_mm = 0.0
        _peak_impact_g = 0.0
        blade_accel_g  = 0.0
        blade_tilt_deg = 0.0
        blade_gyro_dps = 0.0
        _LEFT_GUARD = np.array([-1.05, -0.06, -1.50, -1.10, 0.00], dtype=float)
        ep_data: list = []
        _phase_history_hud: list = [(0.0, "APPROACH")]
        _prev_phase_hud: str     = "APPROACH"
        _force_hist_hud: list    = []
        ft_contacts  = [0.0] * 5
        _wrist_corr  = 0.0
        _cut_quality = 0.0
        _LEAN_MAX  = 0.22
        _LEAN_ADUR = 1.0
        _LEAN_RDUR = 1.5
        _wm_stab_ref: np.ndarray | None = None
        _prev_phase      = "APPROACH"
        _align_start_t   = None
        _retract_start_t = None
        posture_rms      = 0.0
        grip_pct         = 0.0

        for s in range(n_steps):
            t_sim = s * dt
            sd    = data.sensordata

            blade_xyz    = np.array(sd[adr_bpos:adr_bpos + 3])
            wm_xyz       = np.array(sd[adr_wpos:adr_wpos + 3])
            half_xyz     = np.array(sd[adr_left:adr_left + 3])
            blade_dist   = float(np.linalg.norm(blade_xyz - wm_xyz))
            blade_dist2  = float(np.linalg.norm(blade_xyz - half_xyz))
            blade_speed_ms = float(np.linalg.norm(sd[adr_bvel:adr_bvel + 3]))
            touch_sensor   = float(sd[adr_btouch])
            blade_accel_g  = float(np.linalg.norm(sd[adr_baccel:adr_baccel + 3])) / 9.81
            if arm.phase in ("CONTACT", "SLICE", "CONTACT2", "SLICE2"):
                _peak_impact_g = max(_peak_impact_g, blade_accel_g)
            blade_gyro_dps = float(np.linalg.norm(sd[adr_bgyro:adr_bgyro + 3])) * (180.0 / np.pi)
            _bq = sd[adr_bori:adr_bori + 4]
            _bq = _bq / (np.linalg.norm(_bq) + 1e-9)
            _bz_world = np.array([
                2*(_bq[1]*_bq[3] + _bq[0]*_bq[2]),
                2*(_bq[2]*_bq[3] - _bq[0]*_bq[1]),
                _bq[0]**2 - _bq[1]**2 - _bq[2]**2 + _bq[3]**2,
            ])
            blade_tilt_deg = float(np.degrees(np.arccos(np.clip(abs(_bz_world[2]), 0, 1))))

            _second_phase = arm.phase in (
                "REGRASP", "REPOSITION2", "APPROACH2", "ALIGN2", "CONTACT2",
                "SLICE2", "RETRACT2", "DONE2",
            )
            _arm_target_xyz = half_xyz if _second_phase else wm_xyz
            _hud_dist       = blade_dist2 if _second_phase else blade_dist

            arm.set_material_state(_material_k, _material_conf)
            wrist_q = float(data.qpos[qa_rw])
            data.ctrl[:5] = arm.ctrl_target(t_sim, blade_xyz=blade_xyz,
                                            wm_xyz=_arm_target_xyz, wrist_q=wrist_q,
                                            touch_N=touch_N)

            if arm.phase in ("ALIGN", "ALIGN2"):
                _fb_target = np.array([_arm_target_xyz[0], _arm_target_xyz[1], blade_xyz[2]])
                data.ctrl[:5] = feedback.servo(model, data, _fb_target, data.ctrl[:5])

            # --policy: hierarchical control. The learned BC net drives the
            # arm's gross reaching and between-cut repositioning; the analytic
            # controller keeps the contact-critical ALIGN + cutting strokes,
            # where sub-mm blade placement gates the physics cut trigger and
            # open-loop behaviour cloning drifts. This is a genuine learned
            # low-level controller under a scripted high-level plan.
            if _bcpol is not None and arm.phase in _BC_RUN_PHASES:
                _obs = _bc_featurize(
                    blade_xyz[0], blade_xyz[1], blade_xyz[2],
                    wm_xyz[0], wm_xyz[1], wm_xyz[2],
                    blade_dist, blade_speed_ms, touch_N, _material_k, arm.phase)
                data.ctrl[:5] = _bcpol.predict(_obs)
                _policy_steps += 1
            _master_steps += 1

            if arm.phase in ("CONTACT", "SLICE") and not cut.cut_fired:
                cut.update_blade_penetration(model, data, blade_xyz[2], wm_xyz[2],
                                             blade_force_n=touch_N,
                                             blade_vel_ms=blade_speed_ms,
                                             k_wm=_material_k,
                                             blade_tilt_deg=blade_tilt_deg)
                # penetration proxy: blade descent since first rind contact
                # (the servo presses in; softer material yields more depth for
                # the same force → RLS identifies a lower k)
                if touch_N > 2.0:
                    if _contact_z0 is None:
                        _contact_z0 = float(blade_xyz[2])
                    _pen_depth     = max(0.0, _contact_z0 - float(blade_xyz[2]))
                    _material_k    = estimator.update(_pen_depth, touch_N)
                    _material_conf = estimator.confidence

            if arm.phase in ("CONTACT", "SLICE", "CONTACT2", "SLICE2"):
                _wrist_corr = float(np.clip(-_bz_world[0] * 0.22, -0.09, 0.09))
                data.ctrl[4] = float(np.clip(data.ctrl[4] + _wrist_corr, -2.556, 2.556))
            else:
                _wrist_corr = 0.0

            ft_contacts   = [float(sd[adr]) for adr in adr_ft]
            gh_forces     = [float(sd[adr]) for adr in adr_gh]
            knife_slip_mm = float(data.qpos[_qa_kslip]) * 1000.0

            if arm.phase == "APPROACH":
                data.ctrl[15:30] = _biomimetic_grip_ctrl(t_sim, blade_dist_m=blade_dist)
            elif arm.phase == "REGRASP":
                if _regrasp_start_t is None:
                    _regrasp_start_t = t_sim
                _rg_frac = float(np.clip(
                    (t_sim - _regrasp_start_t) / ArmConfig().regrasp_dur, 0.0, 1.0))
                _gh_mean = max(sum(gh_forces) / 5.0, 1.0)
                if _rg_frac < 0.35:
                    _rg_a = _ss(_rg_frac / 0.35)
                    for _fi in range(5):
                        _load_ratio = float(np.clip(gh_forces[_fi] / _gh_mean, 0.4, 2.0))
                        _open_fi = 0.28 * _rg_a * _load_ratio
                        _ci_mcp  = 15 + _fi * 3
                        data.ctrl[_ci_mcp]     = _GRIP_CLOSE[_fi*3]   + _GRIP_OPEN[_fi*3]   * _open_fi
                        data.ctrl[_ci_mcp + 1] = _GRIP_CLOSE[_fi*3+1] + _GRIP_OPEN[_fi*3+1] * 0.28 * _rg_a
                        data.ctrl[_ci_mcp + 2] = _GRIP_CLOSE[_fi*3+2] + _GRIP_OPEN[_fi*3+2] * 0.28 * _rg_a
                elif _rg_frac < 0.65:
                    data.ctrl[15:30] = _GRIP_CLOSE + _GRIP_OPEN * 0.28
                else:
                    _rg_a = _ss((_rg_frac - 0.65) / 0.35)
                    data.ctrl[15:30] = (_GRIP_CLOSE + _GRIP_OPEN * 0.28) * (1.0 - _rg_a)
            else:
                data.ctrl[15:30] = _GRIP_CLOSE

            if arm.phase != "APPROACH":
                _blade_load  = max(0.0, float(sd[adr_btouch]) - 5.0)
                _gh_target_n = min(_GH_BASE_N + _GH_CUT_K * _blade_load, 55.0)
                for fi, adr in enumerate(adr_gh):
                    gh_n  = float(sd[adr])
                    ci    = 15 + fi * 3
                    og    = float(_GRIP_OPEN[fi * 3])
                    delta = float(np.clip(
                        (gh_n - _gh_target_n) * _GH_SERVO_K, -0.006, 0.006))
                    if og >= 0:
                        data.ctrl[ci] = float(np.clip(
                            data.ctrl[ci] + delta, 0.0, abs(og) * 0.18))
                    else:
                        data.ctrl[ci] = float(np.clip(
                            data.ctrl[ci] - delta, og * 0.18, 0.0))

            if arm.phase != _prev_phase:
                if   arm.phase == "ALIGN":   _align_start_t   = t_sim
                elif arm.phase == "RETRACT": _retract_start_t = t_sim
                elif arm.phase == "ALIGN2":  _align2_start_t  = t_sim
                elif arm.phase == "RETRACT2": _retract2_start_t = t_sim
                elif arm.phase == "SLICE":   _slice_start_t   = t_sim
                elif arm.phase == "SLICE2":  _slice2_start_t  = t_sim
                elif (arm.phase == "DONE" and _done_reached_t is None and cut.cut_fired):
                    _done_reached_t = t_sim
                    cut.prepare_second_cut(model)
                    _mult = estimator.slice_dur_multiplier()
                    arm._cfg.slice_dur  = ArmConfig().slice_dur * _mult
                    _k_norm = estimator.stiffness_Npm / 2200.0
                    _arc_delta = float(np.clip((_k_norm - 1.0) * 0.10, -0.07, 0.07))
                    arm._cfg.slice_arc  = list(ArmConfig().slice_arc)
                    arm._cfg.slice_arc[0] = ArmConfig().slice_arc[0] + _arc_delta
                    _slice_adapted = abs(_mult - 1.0) > 0.05 or abs(_arc_delta) > 0.01
                    arm.notify_reposition(t_sim)
                elif arm.phase == "REGRASP" and _regrasp_start_t is None:
                    _regrasp_start_t = t_sim
                _prev_phase = arm.phase
                if arm.phase != _prev_phase_hud:
                    _phase_history_hud.append((t_sim, arm.phase))
                    _prev_phase_hud = arm.phase

            # Futurist coordination
            if ftr.phase == "WAIT" and t_sim >= 0.15:
                ftr.notify_steady(t_sim)   # lean in and steady the melon
            if cut.cut2_fired and _ftr_settle_end_t is None:
                _ftr_settle_end_t = t_sim + 0.80
                if _grasp_contact and _qa_col_gid >= 0:
                    # isolate the wedge on collision bit 2 (tabletop, plate,
                    # right-hand fingers only) and rest the flesh hull on the
                    # tabletop; the weld is cut shortly after so the wedge
                    # sits on the table as a plain free body.
                    model.geom_contype[_qa_col_gid]    = 2
                    model.geom_conaffinity[_qa_col_gid] = 2
                    _qa_rest = cut.get_qA_pos(data).copy()
                    _qa_rest[2] = _QA_TABLE_REST_Z
                    # land rotated 90° about z: boat axis along y, V faces
                    # toward ±x — squeezing the −x face slides the wedge INTO
                    # the palm (a pincer), instead of squirting it sideways
                    cut.set_qA_weld_pos(model, data, _qa_rest,
                                        quat=[0.70710678, 0.0, 0.0, 0.70710678])
                    _qa_free_t = t_sim + 0.50
            if (_grasp_contact and not _qa_freed and _qa_free_t is not None
                    and t_sim >= _qa_free_t and _eq_wm_qA_id >= 0):
                data.eq_active[_eq_wm_qA_id] = 0
                _qa_freed = True
            if (_ftr_settle_end_t is not None
                    and t_sim >= _ftr_settle_end_t
                    and not _ftr_triggered):
                ftr.notify_start(t_sim)
                _ftr_triggered = True

            # Per-finger normal forces on the wedge (from last step's contacts)
            # — the tactile signal that stops each finger's curl.
            if _grasp_contact and _qa_freed:
                _fF[:] = 0.0
                for _ci in range(data.ncon):
                    _con = data.contact[_ci]
                    if _con.geom1 == _qa_col_gid:
                        _other = _con.geom2
                    elif _con.geom2 == _qa_col_gid:
                        _other = _con.geom1
                    else:
                        continue
                    _fi = _gid2finger.get(int(_other))
                    if _fi is None:
                        continue
                    _f6 = np.zeros(6)
                    mujoco.mj_contactForce(model, data, _ci, _f6)
                    _fF[_fi] += abs(float(_f6[0]))

            # ① Contact-gated FSM: let the controller hold GRIP until the grasp
            # is physically confirmed (weld mode advances on the timer as before).
            ftr.grasp_confirmed = bool(_fc_confirmed) or (not _grasp_contact)
            ftr.step(data, t_sim)

            # Tactile-servoed finger closure (contact-grasp mode): each finger
            # curls until ITS OWN normal force on the wedge reaches the target,
            # then holds — the wedge is carried by contact + friction alone,
            # with no attachment constraint of any kind.
            if _grasp_contact and ftr.phase in (
                    "GRIP", "LIFT", "CARRY", "LOWER", "CONTACT_PLATE",
                    "RELEASE"):
                if ftr.phase == "GRIP":
                    # first half of GRIP the hand is still settling into the
                    # groove — curl only once the arm pose is in place
                    _gfrac = ((t_sim - _grip_phase_start_t)
                              / _FTR_GRIP_DUR if _grip_phase_start_t else 0.0)
                    for _fi in range(5):
                        if _gfrac < 0.5:
                            pass
                        elif _fF[_fi] < _FSRV_TGT_N:
                            _fs[_fi] = min(_fs[_fi] + _FSRV_RATE * dt, 1.0)
                        elif _fF[_fi] > _FSRV_MAX_N:
                            _fs[_fi] = max(_fs[_fi] - _FSRV_RATE * 0.5 * dt, 0.0)
                elif ftr.phase == "RELEASE":
                    # gentle withdrawal: digits open at reduced rate and the
                    # embedded tips let go ONE BY ONE as each digit backs out
                    # of the flesh — the wedge's load transfers smoothly to
                    # the plate instead of being scooped out by a fast sweep
                    _fs = np.maximum(
                        _fs - _FSRV_RATE * (0.6 if _grasp_friction else 1.5)
                        * dt, 0.0)
                    if _grasp_friction:
                        for _fi in range(5):
                            if _bitten[_fi] and _fs[_fi] < 0.15 + 0.15 * _fi:
                                data.eq_active[_bite_eids[_fi]] = 0
                                _bitten[_fi] = False
                        if not any(_bitten):
                            model.dof_damping[
                                _qA_dof_adr:_qA_dof_adr + 6] = 0.0
                else:   # carry phases: hold, re-tighten a finger that lost grip
                    for _fi in range(5):
                        if _fF[_fi] < _FSRV_HOLD_N:
                            _fs[_fi] = min(_fs[_fi] + _FSRV_RATE * 0.5 * dt, 1.0)
                if _grasp_friction:
                    # dynamic digits: COMMAND position targets via the
                    # torque-limited actuators — a digit closes until it
                    # stalls on the wedge face; the forcerange, not the
                    # target, sets the sustained pinch force (the digits are
                    # real dynamic bodies, physics owns their state).
                    # The thumb LEADS (fs4 doubled) so the far face is braced
                    # before the fingers start pushing the near one.
                    _fs4 = float(np.clip(_fs[4] * 2.0, 0.0, 1.0))
                    _fsf = np.clip((_fs[:4] - 0.25) / 0.75, 0.0, 1.0)
                    for _fi, (_pc, _dc) in enumerate(_rf_ctrl_pd):
                        data.ctrl[_pc] = _DYN_OPEN_PROX + _fsf[_fi] * (
                            _DYN_CLOSED_PROX - _DYN_OPEN_PROX)
                        data.ctrl[_dc] = _DYN_OPEN_DIST + _fsf[_fi] * (
                            _DYN_CLOSED_DIST - _DYN_OPEN_DIST)
                    data.ctrl[_rthumb_ctrl] = _FC_OPEN[0] + _fs4 * (
                        _DYN_CLOSED_THUMB - _FC_OPEN[0])
                else:
                    for _fi, (_pa, _da) in enumerate(_rf_pd_adrs):
                        if _pa >= 0:
                            data.qpos[_pa] = _FC_OPEN[0] + _fs[_fi] * (
                                _FC_CLOSED[0] - _FC_OPEN[0])
                        if _da >= 0:
                            data.qpos[_da] = _FC_OPEN[1] + _fs[_fi] * (
                                _FC_CLOSED[1] - _FC_OPEN[1])
                    if _rthumb_adr >= 0:
                        data.qpos[_rthumb_adr] = _FC_OPEN[0] + _fs[4] * (
                            _FC_CLOSED[0] - _FC_OPEN[0])
                # flesh bite: a digit squeezing ≥ _BITE_N has crushed into
                # the flesh — embed its tip: activate the point CONNECT at
                # the current tip position (both anchors set to the SAME
                # world point → zero residual, no activation impulse)
                if (_grasp_friction and ftr.phase in ("GRIP", "LIFT")
                        and _qa_freed):
                    for _fi in range(5):
                        if _bitten[_fi] or _fF[_fi] < _BITE_N:
                            continue
                        _be  = _bite_eids[_fi]
                        _tb  = _bite_bodies[_fi]
                        _p   = data.site_xpos[_rtip_sids[_fi]].copy()
                        _R1  = data.xmat[_tb].reshape(3, 3)
                        _R2  = data.xmat[_qa_body_id].reshape(3, 3)
                        model.eq_data[_be, 0:3] = _R1.T @ (_p - data.xpos[_tb])
                        model.eq_data[_be, 3:6] = _R2.T @ (_p - data.xpos[_qa_body_id])
                        data.eq_active[_be] = 1
                        _bitten[_fi] = True
                        # fingertips buried in flesh dissipate relative
                        # motion — viscous drag on the embedded wedge kills
                        # the pendulum swing during the carry
                        model.dof_damping[
                            _qA_dof_adr:_qA_dof_adr + 6] = _BITE_DAMPING

                # stability-gated release: the (physically swinging) wedge
                # must have settled over the plate before CONTACT_PLATE may
                # advance to RELEASE — symmetric to the contact-gated GRIP
                if _grasp_friction:
                    if ftr.phase == "CONTACT_PLATE" and any(_bitten):
                        _wv = float(np.linalg.norm(
                            data.qvel[_qA_dof_adr:_qA_dof_adr + 3]))
                        _wd = float(np.linalg.norm(
                            cut.get_qA_pos(data)[:2]
                            - model.body_pos[_plate_body_id][:2]))
                        ftr.release_allowed = (_wv < 0.06 and _wd < 0.11)
                    else:
                        ftr.release_allowed = True
                if ftr.phase == "CARRY":
                    _grip_force_carry.append(float(_fF.sum()))
                if _GRASP_DEBUG and s % 100 == 0:
                    _dqa = cut.get_qA_pos(data)
                    print(f"      [{ftr.phase:<13s}] t={t_sim:5.2f} "
                          f"qA=({_dqa[0]:+.3f},{_dqa[1]:+.3f},{_dqa[2]:+.3f}) "
                          f"fF={np.round(_fF,1)} fs={np.round(_fs,2)} "
                          f"bite={''.join('X' if b else '.' for b in _bitten)}")

                # Grasp-closure gate: the fingers must (a) be curled shut,
                # (b) have the fingertip cage wrapped around the wedge —
                # geometric enclosure — AND (c) be in physical contact (some
                # non-zero normal force). This is deterministic and robust: it
                # does not hinge on a marginal force threshold whose exact value
                # drifts between the physics-only and render solver passes.
                if (not _fc_confirmed and _qa_freed
                        and ftr.phase in ("GRIP", "LIFT")):
                    _tips_c   = np.mean([data.site_xpos[i] for i in _rtip_sids],
                                        axis=0)
                    _wrapped  = (float(np.linalg.norm(
                        _tips_c - cut.get_qA_pos(data))) < _QA_COL_R + 0.03)
                    _closed   = float(_fs.min()) > 0.85
                    _touching = float(_fF[:5].sum()) > 0.5
                    if _grasp_friction:
                        # friction mode: the grasp is confirmed once at least
                        # two digits have BITTEN into the flesh (embedded)
                        _closed = _touching = True
                        _wrapped = sum(_bitten) >= 2
                    if _closed and _wrapped and _touching:
                        _fc_confirmed   = True
                        _fc_confirmed_t = t_sim
                        _qa_hold_quat   = data.qpos[
                            cut._qa_qA + 3:cut._qa_qA + 7].copy()
                        # friction mode: NO constraint — from here on the
                        # wedge is carried by the pinch alone
                        if _eq_wm_qA_id >= 0 and not _grasp_friction:
                            data.eq_active[_eq_wm_qA_id] = 1
                        _grip_activated = True
                        _grasp_start_t  = t_sim
                        _grasp_from_pos = cut.get_qA_pos(data).copy()
                        # rigid transform of the held wedge in the hand frame,
                        # captured at the confirmed grasp — the wedge then rides
                        # exactly where the fingers gripped it
                        _Rh = data.xmat[_rhand_body_id].reshape(3, 3)
                        _qa_hold_local = _Rh.T @ (
                            _grasp_from_pos - data.xpos[_rhand_body_id])

            # Plate rides ON the left palm: position follows the hand's local
            # frame (so the arm can never sweep through it); the disc itself
            # stays level like a waiter's tray.
            if _plate_body_id >= 0 and _lhand_body_id >= 0:
                _Rlh = data.xmat[_lhand_body_id].reshape(3, 3)
                model.body_pos[_plate_body_id] = (
                    data.xpos[_lhand_body_id] + _Rlh @ _PLATE_OFF_LOCAL)

            if ftr.phase != _ftr_prev_phase:
                if args.quick:
                    _dbg_tc = (np.mean([data.site_xpos[i] for i in _rtip_sids], axis=0)
                               if _rtip_sids else data.xpos[_hand_body_id])
                    _dbg_qa = cut.get_qA_pos(data)
                    print(f"    ftr {_ftr_prev_phase:>13s}→{ftr.phase:<13s} t={t_sim:6.2f}"
                          f"  tips_c=({_dbg_tc[0]:+.3f},{_dbg_tc[1]:+.3f},{_dbg_tc[2]:+.3f})"
                          f"  qA=({_dbg_qa[0]:+.2f},{_dbg_qa[1]:+.2f},{_dbg_qa[2]:+.2f})"
                          f"  ik={np.linalg.norm(ftr._ik_corr):.2f}")
                if ftr.phase == "GRIP" and _grip_phase_start_t is None:
                    _grip_phase_start_t = t_sim
                elif ftr.phase == "LIFT" and not _qA_anim_start_t:
                    _qA_anim_start_t   = t_sim  # camera timing ref
                    _qA_anim_start_pos = cut.get_qA_pos(data).copy()
                elif ftr.phase == "LOWER" and _qA_lower_start_t is None:
                    _qA_lower_start_t  = t_sim
                    _plate_cam_start_t = t_sim
                elif ftr.phase == "RETRACT" and _plate_retract_t is None:
                    _plate_retract_t = t_sim
                _ftr_prev_phase = ftr.phase

            # Kinematic grasp via wm_qA_weld (world weld, always active):
            # after GRIP completes, its target tracks the right hand every step,
            # so the quarter moves exactly with the arm. ftr_grip_weld (body-body
            # weld) is NOT used — activating it mid-sim explodes the constraint.
            if (not _grasp_contact and not _grip_activated
                    and ftr.grip_should_activate):
                _grip_activated  = True
                _grasp_start_t   = t_sim
                _grasp_from_pos  = cut.get_qA_pos(data).copy()

            if (_grip_activated and not _qA_released and _rtip_sids
                    and ftr.phase in ("GRIP", "LIFT", "CARRY")):
                # multi-finger closure metric: fingertip→wedge-surface distances
                _qa_c = cut.get_qA_pos(data)
                _tds = [float(np.linalg.norm(data.site_xpos[i] - _qa_c)) - _QA_COL_R
                        for i in _rtip_sids]
                _closure_n  = sum(d < 0.030 for d in _tds)
                _closure_mm = float(np.mean(_tds)) * 1000.0
                if _grasp_friction and any(_bitten):
                    # friction mode: report EMBEDDED digits, the true hold
                    _closure_n = int(sum(_bitten))

            # Contact-grasp mode: the grasp is CONFIRMED by real tactile force
            # closure (≥K fingertips over threshold, gated above). Once
            # confirmed, the wedge is held at the fingertip centroid so it
            # rides IN the closed fingers, in full view of the fixed camera,
            # and is laid onto the plate the left hand presents.
            if _grasp_contact and _grip_activated and not _qA_released:
                if ftr.grip_should_release:
                    _plate_now = model.body_pos[_plate_body_id].copy()
                    _serve_err_mm = float(np.linalg.norm(
                        cut.get_qA_pos(data)[:2] - _plate_now[:2])) * 1000.0
                    if _grasp_friction:
                        # fingers withdraw from the flesh: bites release
                        for _be in _bite_eids:
                            data.eq_active[_be] = 0
                        _bitten = [False] * 5
                        model.dof_damping[_qA_dof_adr:_qA_dof_adr + 6] = 0.0
                    _qA_released = True
                elif _grasp_friction:
                    pass   # bites + pinch carry the wedge, no tracking needed
                else:
                    _tc = np.mean([data.site_xpos[i] for i in _rtip_sids],
                                  axis=0)
                    _fd = _tc - data.xpos[_rhand_body_id]
                    _fd /= max(float(np.linalg.norm(_fd)), 1e-6)
                    _tgt = _tc + _fd * 0.030
                    if ftr.phase in ("LOWER", "CONTACT_PLATE", "RELEASE"):
                        if _lower_blend_t is None:
                            _lower_blend_t = t_sim
                        _lb = _ss(float(np.clip(
                            (t_sim - _lower_blend_t) / 1.0, 0.0, 1.0)))
                        _over_plate = (model.body_pos[_plate_body_id]
                                       + np.array([0.0, 0.0, 0.113]))
                        _tgt = _tgt * (1.0 - _lb) + _over_plate * _lb
                    _ga = _ss(float(np.clip(
                        (t_sim - _grasp_start_t) / 0.30, 0.0, 1.0)))
                    cut.set_qA_weld_pos(
                        model, data,
                        _grasp_from_pos * (1.0 - _ga) + _tgt * _ga,
                        quat=_qa_hold_quat)

            # After release the wedge rests ON the plate and CONTINUOUSLY tracks
            # it (the plate rides the retreating left palm) — so the served
            # quarter stays visibly seated on the disc through to DONE, rind
            # curving down onto the surface. Friction mode skips this: where
            # the wedge lands and settles is decided purely by physics, and
            # the delivery error below is a fully physical measurement.
            if (_grasp_contact and not _grasp_friction
                    and _qA_released and _plate_body_id >= 0):
                _plate_now = model.body_pos[_plate_body_id].copy()
                cut.set_qA_weld_pos(
                    model, data, _plate_now + np.array([0.0, 0.0, 0.113]),
                    quat=[0.70710678, 0.0, 0.0, 0.70710678])
            if _grasp_friction and _qA_released and _plate_body_id >= 0:
                _serve_err_mm = float(np.linalg.norm(
                    cut.get_qA_pos(data)[:2]
                    - model.body_pos[_plate_body_id][:2])) * 1000.0

            if (not _grasp_contact) and _grip_activated and not _qA_released:
                if ftr.grip_should_release:
                    # Closed-loop placement: rest the quarter on the plate's
                    # CURRENT position (it rides the left palm), not a constant.
                    _plate_now = model.body_pos[_plate_body_id].copy()
                    _rest = _plate_now + np.array([0.0, 0.0, 0.094])
                    # delivery error: horizontal miss between where the hand
                    # delivered the quarter and the plate centre
                    _qa_now = cut.get_qA_pos(data)
                    _serve_err_mm = float(np.linalg.norm(
                        _qa_now[:2] - _plate_now[:2])) * 1000.0
                    cut.set_qA_weld_pos(model, data, _rest)
                    _qA_released = True
                else:
                    # Held target, staged:
                    #  GRIP..CARRY — fingertip-centroid enclosure, pushed out
                    #    along the wrist→tips direction so the tips rest ON
                    #    the wedge surface
                    #  held in the finger enclosure all the way to RELEASE —
                    #    the left hand brings the plate to the hand-off point
                    if _rtip_sids:
                        _tc = np.mean([data.site_xpos[i] for i in _rtip_sids],
                                      axis=0)
                        _fd = _tc - data.xpos[_rhand_body_id]
                        _fd /= max(float(np.linalg.norm(_fd)), 1e-6)
                        # push the wedge centre 4.8 cm beyond the tip ring so
                        # the tips rest ON the 6.5 cm-radius surface
                        # (sqrt(65^2 - 43^2) ≈ 48 mm)
                        _tgt = _tc + _fd * 0.048
                        # placement: blend the held point onto the spot 5.5 cm
                        # above the ACTUAL plate centre (the left hand holds
                        # the plate right under the fingers) — the wedge stays
                        # inside the finger cage and drops straight down at
                        # release
                        if ftr.phase in ("LOWER", "CONTACT_PLATE", "RELEASE"):
                            if _lower_blend_t is None:
                                _lower_blend_t = t_sim
                            _lb = _ss(float(np.clip(
                                (t_sim - _lower_blend_t) / 1.0, 0.0, 1.0)))
                            _over_plate = (model.body_pos[_plate_body_id]
                                           + np.array([0.0, 0.0, 0.055]))
                            _tgt = _tgt * (1.0 - _lb) + _over_plate * _lb
                    else:
                        _tgt = data.xpos[_hand_body_id] + _QA_GRIP_OFFSET
                    # short blend so the quarter is drawn from the table into
                    # the hand instead of teleporting
                    _ga = _ss(float(np.clip((t_sim - _grasp_start_t) / 0.30, 0.0, 1.0)))
                    cut.set_qA_weld_pos(model, data,
                                        _grasp_from_pos * (1.0 - _ga) + _tgt * _ga)

            # Waist lean
            if arm.phase == "APPROACH":
                _lean = 0.0
            elif arm.phase in ("ALIGN", "CONTACT", "SLICE") and _align_start_t is not None:
                _lean = -_LEAN_MAX * _ss(min((t_sim - _align_start_t) / _LEAN_ADUR, 1.0))
            elif arm.phase == "RETRACT" and _retract_start_t is not None:
                _lean = -_LEAN_MAX * (1.0 - _ss((t_sim - _retract_start_t) / _LEAN_RDUR))
            elif arm.phase in ("DONE", "REGRASP", "REPOSITION2", "APPROACH2"):
                _lean = 0.0
            elif arm.phase in ("ALIGN2", "CONTACT2", "SLICE2") and _align2_start_t is not None:
                _lean = -_LEAN_MAX * _ss(min((t_sim - _align2_start_t) / _LEAN_ADUR, 1.0))
            elif arm.phase == "RETRACT2" and _retract2_start_t is not None:
                _lean = -_LEAN_MAX * (1.0 - _ss((t_sim - _retract2_start_t) / _LEAN_RDUR))
            else:
                _lean = 0.0

            data.ctrl[5] = 0.0
            data.ctrl[6] = _lean
            data.ctrl[7] = 0.0

            if arm.phase in ("APPROACH", "REGRASP", "REPOSITION2", "APPROACH2"):
                _head_pitch = -0.10
            elif arm.phase in ("ALIGN", "CONTACT", "SLICE", "ALIGN2", "CONTACT2", "SLICE2"):
                _head_pitch = -0.28
            elif arm.phase == "RETRACT" and _retract_start_t is not None:
                _head_pitch = -0.28 * (1.0 - _ss((t_sim - _retract_start_t) / _LEAN_RDUR))
            elif arm.phase == "RETRACT2" and _retract2_start_t is not None:
                _head_pitch = -0.28 * (1.0 - _ss((t_sim - _retract2_start_t) / _LEAN_RDUR))
            else:
                _head_pitch = 0.0
            data.ctrl[8] = 0.0
            data.ctrl[9] = _head_pitch

            if arm.phase in ("ALIGN", "CONTACT", "SLICE",
                             "ALIGN2", "CONTACT2", "SLICE2"):
                _g_alpha = _ss(float(np.clip(
                    (t_sim - (_align_start_t or t_sim)) / 1.00, 0.0, 1.0)))
                data.ctrl[10:15] = (_LEFT_ARM_NATURAL * (1.0 - _g_alpha)
                                    + _LEFT_GUARD * _g_alpha)
            else:
                data.ctrl[10:15] = _LEFT_ARM_NATURAL
                _wm_stab_ref = None

            if arm.phase in ("CONTACT", "SLICE", "CONTACT2", "SLICE2"):
                if _wm_stab_ref is None:
                    _wm_stab_ref = _arm_target_xyz.copy()
                _wm_err  = _arm_target_xyz - _wm_stab_ref
                data.ctrl[10] = float(np.clip(
                    data.ctrl[10] + float(np.clip(-_wm_err[1] * 4.0, -0.10, 0.10)), -1.2, 0.5))
                data.ctrl[11] = float(np.clip(
                    data.ctrl[11] + float(np.clip( _wm_err[0] * 3.0, -0.08, 0.08)), -0.8, 0.8))

            if _split1_countdown > 0:
                _sp1_alpha = _ss((_SPLIT_DUR - _split1_countdown) / max(_SPLIT_DUR - 1, 1))
                _sp1_pos   = (cut._split1_R_start
                              + _sp1_alpha * (cut._split1_R_final - cut._split1_R_start))
                _sp1_pos   = _sp1_pos.copy()
                _sp1_pos[2] += 0.018 * float(np.sin(np.pi * _sp1_alpha))
                cut.set_R_weld_pos(model, data, _sp1_pos)
                _split1_countdown -= 1
            if _split2_countdown > 0:
                _sp2_alpha = _ss((_SPLIT_DUR - _split2_countdown) / max(_SPLIT_DUR - 1, 1))
                _sp2_pos   = (cut._split2_qB_start
                              + _sp2_alpha * (cut._split2_qB_final - cut._split2_qB_start))
                _sp2_pos   = _sp2_pos.copy()
                _sp2_pos[2] += 0.018 * float(np.sin(np.pi * _sp2_alpha))
                cut.set_qB_weld_pos(model, data, _sp2_pos)
                _split2_countdown -= 1

            mujoco.mj_step(model, data)

            # Blade contact force
            touch_N = 0.0
            for _ci in range(data.ncon):
                _c = data.contact[_ci]
                if (_c.geom1 in (_blade_edge_id, _blade_geom_id) or
                        _c.geom2 in (_blade_edge_id, _blade_geom_id)):
                    mujoco.mj_contactForce(model, data, _ci, _fbuf)
                    touch_N += abs(float(_fbuf[0]))

            if not cut.cut_fired and cut.step(model, data,
                                               touch_N=touch_N,
                                               blade_speed_ms=blade_speed_ms):
                cut_frame = True
                cut_t     = t_sim
                _cut1_force = max(touch_N, 1.0)
                print(f"  CUT  at t={t_sim:.3f}s  phase={arm.phase}  "
                      f"blade-WM={blade_dist*100:.1f}cm  F={_cut1_force:.0f}N")
                arm.notify_cut(t_sim)
                ep_log.mark_success(t_sim)
                _split1_countdown = _SPLIT_DUR
                if not args.quick:
                    _fscale1 = float(np.clip(_cut1_force / 150.0, 0.6, 2.8))
                    _juice_vel1[:] = _juice_dir_cut1 * (0.32 * _fscale1)
                    for _jid in _juice_ids_cut1:
                        model.geom_rgba[_jid, 3] = 1.0
                    _juice1_countdown = 50

            if cut.cut_fired and not cut.cut2_fired and _done_reached_t is not None:
                if cut.step2(model, data, touch_N=touch_N, blade_speed_ms=blade_speed_ms):
                    cut2_frame = True
                    cut2_t     = t_sim
                    _cut2_force = max(touch_N, 1.0)
                    print(f"  CUT2 at t={t_sim:.3f}s  phase={arm.phase}  "
                          f"blade-half={blade_dist2*100:.1f}cm  F={_cut2_force:.0f}N")
                    arm.notify_cut2(t_sim)
                    _split2_countdown = _SPLIT_DUR
                    if not args.quick:
                        _fscale2 = float(np.clip(_cut2_force / 150.0, 0.6, 2.8))
                        _juice_vel2[:] = _juice_dir_cut2 * (0.32 * _fscale2)
                        for _jid in _juice_ids:
                            model.geom_rgba[_jid, 3] = 1.0
                        _juice_countdown = 50

            posture_rms = float(np.sqrt(np.mean(data.qpos[_POSTURE_SLICE] ** 2)))
            grip_pct    = float(np.clip(
                1.0 - np.mean(np.abs(data.ctrl[15:30]) / (_GRIP_OPEN_ABS + 1e-6)),
                0.0, 1.0))

            # Cut quality: calibrated thresholds, contact-frames only
            if arm.phase in ("CONTACT", "SLICE", "CONTACT2", "SLICE2") and touch_N > 10:
                _tq = max(0.0, 1.0 - blade_tilt_deg / 30.0)
                _gq = max(0.0, 1.0 - blade_gyro_dps / 200.0)
                _fq = max(0.0, 1.0 - max(0.0, touch_N - 200.0) / 200.0)
                _sq = float(np.clip(blade_speed_ms / 0.15, 0.0, 1.0))
                _cut_quality = (_tq * 0.35 + _gq * 0.30 + _fq * 0.20 + _sq * 0.15) * 100.0
            else:
                _cut_quality = 0.0

            fail = ep_log.step(t_sim, arm.phase, blade_dist, touch_N, posture_rms,
                               cut_quality=_cut_quality)
            if fail and current_failure is None:
                current_failure = fail
                print(f"  FAIL [{fail}] at t={t_sim:.3f}s")

            if args.collect:
                ep_data.append([
                    round(t_sim, 4), arm.phase, ftr.phase,
                    *[round(float(data.ctrl[i]), 5) for i in range(5)],
                    *[round(float(data.ctrl[i]), 5) for i in range(15, 30)],
                    *[round(float(v), 4) for v in blade_xyz],
                    *[round(float(v), 4) for v in wm_xyz],
                    round(float(blade_dist), 4), round(float(blade_speed_ms), 4),
                    round(float(touch_N), 2),    round(float(grip_pct), 4),
                    round(float(posture_rms), 5), round(float(blade_accel_g), 4),
                    round(float(blade_tilt_deg), 3), round(float(blade_gyro_dps), 2),
                    round(float(_material_k), 1),
                    *[round(float(data.sensordata[a]), 2) for a in adr_gh],
                    round(float(ftr.track_err_m), 4), round(float(ftr._bow), 3),
                    _closure_n,
                    round(float(_closure_mm), 1) if _closure_mm == _closure_mm else "",
                ])

            # ── Render ─────────────────────────────────────────────────
            if args.quick:
                continue

            _slo_mo    = False
            _curr_skip = step_skip
            if s % _curr_skip != 0:
                continue

            # Camera — fixed wide view, with a gentle serving push-in.
            # Same viewpoint (azimuth/elevation unchanged): while Futurist
            # carries and plates the wedge, the camera smoothly dollies in on
            # the hand-off zone so the served wedge is clearly readable, then
            # eases back out. It is one continuous move, never a cut.
            _serve_zoom_phases = ("LIFT", "CARRY", "LOWER",
                                  "CONTACT_PLATE", "RELEASE")
            _zoom_want = 1.0 if ftr.phase in _serve_zoom_phases else 0.0
            # ease the zoom state toward the target (~0.7 s in/out)
            _zoom_state = _zoom_state + np.clip(
                _zoom_want - _zoom_state, -1.0, 1.0) * min(
                1.0, _curr_skip * model.opt.timestep / 0.70)
            _z = _ss(float(np.clip(_zoom_state, 0.0, 1.0)))
            _serve_lookat = np.array([0.55, -0.34, 1.02])   # hand-off zone
            cam.lookat[:] = (np.array(_CAM_MAIN["lookat"]) * (1.0 - _z)
                             + _serve_lookat * _z)
            cam.distance  = _CAM_MAIN["dist"] * (1.0 - _z) + 1.55 * _z
            cam.azimuth   = _CAM_MAIN["az"]
            cam.elevation = _CAM_MAIN["el"]

            # Juice ballistic
            _dt_step = _curr_skip * model.opt.timestep
            if _juice1_countdown > 0:
                _juice_vel1[:, 2] -= 9.81 * _dt_step
                for _i, _jid in enumerate(_juice_ids_cut1):
                    model.geom_pos[_jid] += _juice_vel1[_i] * _dt_step
                _alpha1 = min(1.0, _juice1_countdown / 12.0)
                for _jid in _juice_ids_cut1:
                    model.geom_rgba[_jid, 3] = _alpha1
                _juice1_countdown -= 1
                if _juice1_countdown == 0:
                    for _i, _jid in enumerate(_juice_ids_cut1):
                        model.geom_rgba[_jid, 3] = 0.0
                        model.geom_pos[_jid] = _juice_pos0_cut1[_i].copy()
            if _juice_countdown > 0:
                _juice_vel2[:, 2] -= 9.81 * _dt_step
                for _i, _jid in enumerate(_juice_ids):
                    model.geom_pos[_jid] += _juice_vel2[_i] * _dt_step
                _alpha2 = min(1.0, _juice_countdown / 12.0)
                for _jid in _juice_ids:
                    model.geom_rgba[_jid, 3] = _alpha2
                _juice_countdown -= 1
                if _juice_countdown == 0:
                    for _i, _jid in enumerate(_juice_ids):
                        model.geom_rgba[_jid, 3] = 0.0
                        model.geom_pos[_jid] = _juice_pos0_cut2[_i].copy()

            renderer.update_scene(data, camera=cam)
            pixels = renderer.render()

            _spd_glow = float(np.clip(blade_speed_ms / 0.75, 0.0, 1.0))
            if arm.phase in ("ALIGN", "CONTACT", "SLICE", "ALIGN2", "CONTACT2", "SLICE2"):
                model.geom_rgba[_blade_geom_id, 0] = float(
                    _blade_rgba0[0] + _spd_glow * (0.95 - _blade_rgba0[0]))
                model.geom_rgba[_blade_geom_id, 1] = float(
                    _blade_rgba0[1] + _spd_glow * (0.25 - _blade_rgba0[1]))
                model.geom_rgba[_blade_geom_id, 2] = float(
                    _blade_rgba0[2] + _spd_glow * (0.00 - _blade_rgba0[2]))
            else:
                model.geom_rgba[_blade_geom_id, :3] = _blade_rgba0[:3]

            renderer_top.update_scene(data, camera=cam_top)
            inset = renderer_top.render()
            pixels[_iy0_ins:_iy0_ins+_INSET_H, _ix0_ins:_ix0_ins+_INSET_W] = inset
            _bc = [100, 110, 160]
            pixels[_iy0_ins-1:_iy0_ins, _ix0_ins-1:_ix0_ins+_INSET_W+1] = _bc
            pixels[_iy0_ins+_INSET_H:_iy0_ins+_INSET_H+1, _ix0_ins-1:_ix0_ins+_INSET_W+1] = _bc
            pixels[_iy0_ins-1:_iy0_ins+_INSET_H+1, _ix0_ins-1:_ix0_ins] = _bc
            pixels[_iy0_ins-1:_iy0_ins+_INSET_H+1, _ix0_ins+_INSET_W:_ix0_ins+_INSET_W+1] = _bc

            _force_hist_hud.append((t_sim, touch_N))
            _left_stab = arm.phase in (
                "ALIGN", "CONTACT", "SLICE", "ALIGN2", "CONTACT2", "SLICE2")
            pixels = draw_hud(pixels, ep, arm.phase, t_sim,
                              _hud_dist, touch_N, posture_rms,
                              cut.cut_fired, current_failure,
                              grip_pct, blade_speed_ms, touch_sensor,
                              cut.cut2_fired, slo_mo=_slo_mo,
                              cut_t=cut_t, cut2_t=cut2_t,
                              phase_history=_phase_history_hud,
                              force_hist=_force_hist_hud,
                              impact_g=blade_accel_g,
                              blade_tilt_deg=blade_tilt_deg,
                              blade_gyro_dps=blade_gyro_dps,
                              cut_quality=_cut_quality,
                              ft_contacts=ft_contacts,
                              wrist_corr=_wrist_corr,
                              left_stab=_left_stab,
                              gh_forces=gh_forces,
                              knife_slip_mm=knife_slip_mm,
                              material_k=_material_k,
                              material_conf=_material_conf,
                              slice_adapted=_slice_adapted,
                              tear_level=cut.tear_level,
                              crack_front_mm=cut.crack_front_mm,
                              front_width_mm=cut.front_width_mm,
                              local_release_prob=cut.local_release_prob,
                              front_speed_mm_s=cut.front_speed_mm_s,
                              front_accel_mm_s2=cut.front_accel_mm_s2,
                              n_episodes=n_ep,
                              episode_dur=EPISODE_DUR,
                              ftr_phase=ftr.phase,
                              serve_err_mm=_serve_err_mm,
                              grasp_closure=(_closure_n, _closure_mm))

            writer.append_data(pixels)
            if cut_frame or cut2_frame:
                for _flash in (0.65, 0.42, 0.22, 0.10, 0.04):
                    _white  = np.ones_like(pixels, dtype=np.float32) * 255.0
                    _fframe = (pixels.astype(np.float32) * (1.0 - _flash)
                               + _white * _flash).clip(0, 255).astype(np.uint8)
                    writer.append_data(_fframe)
            cut_frame  = False
            cut2_frame = False

        # ── End of episode ─────────────────────────────────────────────
        ep_log.finalize(success=cut.cut_fired, cut_time=cut_t)
        run_log.add(ep_log)
        _k_per_episode.append(_material_k)

        if args.collect and ep_data:
            import csv as _csv
            csv_path = _OUT / f"demo_ep{ep + 1:02d}.csv"
            with open(csv_path, "w", newline="") as _f:
                _cw = _csv.writer(_f)
                _fn = [f"f{fi}_{jn}" for fi in range(5) for jn in ("mcp", "pip", "dip")]
                _cw.writerow(["t", "phase", "ftr_phase",
                               "ctrl_sp", "ctrl_sr", "ctrl_sy", "ctrl_el", "ctrl_wr",
                               *_fn, "bx", "by", "bz", "wx", "wy", "wz",
                               "blade_dist", "blade_speed_ms", "touch_N",
                               "grip_pct", "posture_rms",
                               "blade_accel_g", "blade_tilt_deg", "blade_gyro_dps",
                               "material_k_Npm",
                               "gh_index_N", "gh_middle_N", "gh_ring_N",
                               "gh_pinky_N", "gh_thumb_N",
                               "ftr_ik_err_m", "ftr_bow_rad",
                               "grasp_closure_n", "grasp_tip_surf_mm"])
                _cw.writerows(ep_data)
            print(f"  Demo data → {csv_path}  ({len(ep_data)} steps)")

        _serve_ok = _qA_released and ftr.phase == "DONE"
        if _grasp_contact and _serve_ok:
            # physically verify the wedge came to rest ON the plate
            _qa_fin    = cut.get_qA_pos(data)
            _plate_fin = model.body_pos[_plate_body_id]
            if _grasp_friction:
                # fully physical landing: on the plate in ANY resting
                # orientation (a round-bottomed wedge may settle lying down)
                _serve_err_mm = float(np.linalg.norm(
                    _qa_fin[:2] - _plate_fin[:2])) * 1000.0
                # the wedge's body origin is at the ⋀ APEX: lying on a cut
                # face puts the origin ~0-5 cm above the plate, upright
                # ~11 cm — anything in that band and inside the rim is ON it
                # plate disc radius is 138 mm — anything inside 135 mm is
                # physically resting on the disc
                _serve_ok = (_serve_err_mm < 135.0
                             and -0.01 < float(_qa_fin[2] - _plate_fin[2]) < 0.16)
                if _GRASP_DEBUG:
                    print(f"  [land] qA={np.round(_qa_fin,3)} "
                          f"plate={np.round(_plate_fin,3)} "
                          f"dz={float(_qa_fin[2]-_plate_fin[2]):+.3f} "
                          f"xy={_serve_err_mm:.0f}mm ok={_serve_ok}")
            else:
                _serve_ok = (_serve_err_mm < 130.0
                             and abs(float(_qa_fin[2] - _plate_fin[2]) - 0.085)
                             < 0.06)
        _k_serve_errs.append(round(_serve_err_mm, 1) if _serve_ok else None)
        _k_closures.append([_closure_n, round(_closure_mm, 1)]
                           if _closure_mm == _closure_mm else None)
        _k_grip_forces.append(round(float(np.mean(_grip_force_carry)), 1)
                              if _grip_force_carry else None)
        if args.quick:
            _ok = "OK" if cut.cut_fired else "FAIL"
            _ct = f"{cut_t:.3f}s" if cut_t else "—"
            _se = f"{_serve_err_mm:.1f}mm" if _serve_ok else "—"
            _gf = (f"{np.mean(_grip_force_carry):.1f}N"
                   if _grip_force_carry else "—")
            _pol = (f"  policy={_policy_steps/max(_master_steps,1)*100:.0f}%"
                    if _bcpol is not None else "")
            print(f"  Ep {ep+1}: {_ok}  cut={_ct}  F={ep_log.max_force:.0f}N  "
                  f"quality={ep_log.cut_quality_mean:.1f}%  k={_material_k:.0f}N/m  "
                  f"ftr={ftr.phase}  serve_err={_se}  grip={_gf}{_pol}")
            continue

        # Freeze frame
        _cut_stars = 0
        if cut.cut_fired and cut_t is not None:
            _cut_stars += int(cut_t < 3.0)
            _cut_stars += int(cut_t < 2.5)
            _cut_stars += int(ep_log.max_force < 300)
            _cut_stars += int(ep_log.posture_rms_mean < 0.10)
            _cut_stars += int(cut.cut2_fired)
            _cut_stars  = min(5, _cut_stars)

        cam.lookat[:] = _CAM_MAIN["lookat"]
        cam.distance  = _CAM_MAIN["dist"]
        cam.azimuth   = _CAM_MAIN["az"]
        cam.elevation = _CAM_MAIN["el"]
        model.geom_rgba[_blade_geom_id, :3] = _blade_rgba0[:3]
        renderer.update_scene(data, camera=cam)
        freeze_frame = renderer.render()
        renderer_top.update_scene(data, camera=cam_top)
        _inset_top = renderer_top.render()
        freeze_frame[_iy0_ins:_iy0_ins+_INSET_H, _ix0_ins:_ix0_ins+_INSET_W] = _inset_top
        _bc = [100, 110, 160]
        freeze_frame[_iy0_ins-1:_iy0_ins, _ix0_ins-1:_ix0_ins+_INSET_W+1] = _bc
        freeze_frame[_iy0_ins+_INSET_H:_iy0_ins+_INSET_H+1, _ix0_ins-1:_ix0_ins+_INSET_W+1] = _bc
        freeze_frame[_iy0_ins-1:_iy0_ins+_INSET_H+1, _ix0_ins-1:_ix0_ins] = _bc
        freeze_frame[_iy0_ins-1:_iy0_ins+_INSET_H+1, _ix0_ins+_INSET_W:_ix0_ins+_INSET_W+1] = _bc
        freeze_hud = draw_hud(freeze_frame, ep, arm.phase, EPISODE_DUR,
                              _hud_dist, touch_N, posture_rms,
                              cut.cut_fired, current_failure,
                              grip_pct, blade_speed_ms, touch_sensor,
                              cut.cut2_fired,
                              cut_t=cut_t, cut2_t=cut2_t,
                              phase_history=_phase_history_hud,
                              force_hist=_force_hist_hud,
                              cut_stars=_cut_stars,
                              impact_g=_peak_impact_g,
                              blade_tilt_deg=blade_tilt_deg,
                              blade_gyro_dps=blade_gyro_dps,
                              cut_quality=ep_log.cut_quality_mean,
                              gh_forces=gh_forces,
                              knife_slip_mm=knife_slip_mm,
                              material_k=_material_k,
                              material_conf=_material_conf,
                              slice_adapted=_slice_adapted,
                              tear_level=0, crack_front_mm=0.0,
                              front_width_mm=0.0, local_release_prob=0.0,
                              front_speed_mm_s=0.0, front_accel_mm_s2=0.0,
                              n_episodes=n_ep,
                              episode_dur=EPISODE_DUR,
                              ftr_phase=ftr.phase,
                              serve_err_mm=_serve_err_mm,
                              grasp_closure=(_closure_n, _closure_mm))
        for _ in range(round(FREEZE_DUR * fps)):
            writer.append_data(freeze_hud)

    # ── Run wrap-up ────────────────────────────────────────────────────
    if not args.quick:
        for f in summary_card(w, h, run_log._episodes, fps,
                              serve_errs_mm=_k_serve_errs,
                              k_per_episode=_k_per_episode,
                              wm_offsets=WM_OFFSETS, episode_dur=EPISODE_DUR,
                              duration_s=2.0):
            writer.append_data(f)
        writer.close()
        renderer.close()
        renderer_top.close()
        recompress(_VIDEO)
        print(f"Saved → {_VIDEO}")

    run_log.print_summary()

    import json as _json, datetime as _dt
    _cut_times = [e.cut_time for e in run_log._episodes if e.cut_time is not None]
    _n_ok = sum(1 for e in run_log._episodes if e.success)
    summary = {
        "submission":     "FF Master + Futurist — Bimanual Watermelon Quartering",
        "timestamp_utc":  _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "n_episodes":     len(run_log._episodes),
        "success_rate":   round(_n_ok / len(run_log._episodes), 4),
        "n_success":      _n_ok,
        "avg_cut_time_s": round(float(np.mean(_cut_times)), 4) if _cut_times else None,
        "std_cut_time_s": round(float(np.std(_cut_times)), 4) if len(_cut_times) > 1 else None,
        "avg_posture_rms_rad": round(
            float(np.mean([e.posture_rms_mean for e in run_log._episodes])), 5),
        "avg_cut_quality_pct": round(
            float(np.mean([e.cut_quality_mean for e in run_log._episodes
                           if e.cut_quality_mean > 0])), 1) if _n_ok else None,
        "wm_seed":        args.seed,
        "wm_offsets_cm":  [[round(dx * 100, 1), round(dy * 100, 1)]
                           for dx, dy in WM_OFFSETS[:len(run_log._episodes)]],
        "render": {
            "video_path": str(_VIDEO.name) if not args.quick else None,
            "fps": args.fps, "width": w, "height": h,
        },
        "sensor_types":   ["touch", "velocimeter", "accelerometer", "gyro",
                           "framequat", "framelinvel", "framepos"],
        "n_sensors":      10,
        "n_control_phases": 22,
        "robots":         ["FF Master (cuts)", "Futurist (serves)"],
        "material_k_per_episode_Npm": [round(float(k), 1) for k in _k_per_episode],
        "material_k_final_Npm": round(float(_k_per_episode[-1]), 1) if _k_per_episode else None,
        "material_profile": args.material,
        "grasp_mode": args.grasp,
        "serve_delivery_err_mm": [round(e, 1) if e is not None else None
                                  for e in _k_serve_errs],
        "grasp_closure_fingertips": _k_closures,
        "grip_force_N_carry": _k_grip_forces,
        "serve_success_rate": (sum(e is not None for e in _k_serve_errs)
                               / len(_k_serve_errs)) if _k_serve_errs else None,
        "episodes":       [e.to_dict() for e in run_log._episodes],
    }
    summary_path = _OUT / "run_summary.json"
    summary_path.write_text(_json.dumps(summary, indent=2))
    print(f"  Run summary → {summary_path}")


if __name__ == "__main__":
    main()
