"""Newton's Cascade — the Rube Goldberg machine, built programmatically (MjSpec).

A single trigger sets off a 5-stage causal chain, each stage a labelled K12 physics
principle, every firing read from MjData (no qpos writes to props during a run):

  Stage 1  Marble Run       gravity + rolling friction       (marble rolls down a guided chute)
  Stage 2  Pendulum         energy conservation (KE <-> PE)   (marble clips a light hinged pendulum)
  Stage 3  Domino Chain     momentum / chain reaction        (marble topples a straight row)
  Stage 4  Launch Ramp      energy -> projectile             (last domino sends a ball off a ledge)
  Stage 5  Basket + Bell    projectile / target              (the ball lands in the basket, dings a flap)

The Franka Panda (vendored XML, never edited) is mounted at the table and ARMS the
machine: it pushes the marble off a flat cup-ledge onto the chute (a reliable contact
push, no fragile grasp); the marble then rolls on its own. Geometry is parametric and
seed-jittered.
"""
from __future__ import annotations
import os
import numpy as np
import mujoco

from . import scene  # reuse panda path, TCP, gripper consts, HOME_QPOS

G = mujoco.mjtGeom
J = mujoco.mjtJoint
TABLE_H = scene.TABLE_H            # 0.40
PLAT_Z = TABLE_H + 0.10           # platform top (dominoes stand here)

# physics-principle labels per stage (for the demo overlay + docs)
STAGE_LABELS = [
    ("Marble Run", "GRAVITY & rolling friction"),
    ("Pendulum", "ENERGY conservation (KE<->PE)"),
    ("Domino Chain", "MOMENTUM transfer"),
    ("Launch Ramp", "ENERGY → PROJECTILE"),
    ("Basket + Bell", "PROJECTILE into a target"),
]


def quat_y(deg):
    a = np.radians(deg) / 2
    return [float(np.cos(a)), 0.0, float(np.sin(a)), 0.0]


def _box(wb, name, pos, size, rgba, quat=None, fric=(0.6, 0.01, 0.001), condim=3, mass=None):
    g = wb.add_geom(); g.name = name; g.type = G.mjGEOM_BOX; g.size = list(size); g.pos = list(pos)
    g.rgba = list(rgba); g.friction = list(fric); g.condim = condim
    if quat is not None:
        g.quat = quat
    if mass is not None:
        g.mass = mass
    return g


def _free_sphere(wb, name, pos, r, rgba, mass, fric=(0.4, 0.005, 0.0001), condim=6):
    b = wb.add_body(); b.name = name; b.pos = list(pos)
    j = b.add_joint(); j.type = J.mjJNT_FREE; j.name = name + "_f"
    g = b.add_geom(); g.type = G.mjGEOM_SPHERE; g.size = [r, 0, 0]; g.rgba = list(rgba)
    g.mass = mass; g.friction = list(fric); g.condim = condim
    return b


def base_spec() -> "mujoco.MjSpec":
    """Panda mounted at the table + a long bench for the machine + camera/lights + TCP site."""
    spec = mujoco.MjSpec.from_file(scene.panda_xml_path())
    spec.option.gravity = [0, 0, -9.81]
    spec.option.timestep = 0.002
    spec.option.iterations = 100
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.body("link0").pos = [0.0, 0.0, TABLE_H]
    # TCP site between the fingers (for IK)
    hand = spec.body("hand")
    tcp = hand.add_site(); tcp.name = "tcp"; tcp.pos = [0.0, 0.0, 0.103]
    tcp.size = [0.005, 0.005, 0.005]; tcp.rgba = [1, 0.2, 0.2, 0.0]; tcp.type = G.mjGEOM_SPHERE
    wb = spec.worldbody
    fl = wb.add_geom(); fl.name = "floor"; fl.type = G.mjGEOM_PLANE; fl.size = [3, 3, 0.05]
    fl.pos = [0, 0, 0]; fl.rgba = [0.10, 0.11, 0.14, 1]
    # long workbench top
    _box(wb, "bench", [0.58, 0, TABLE_H - 0.02], [0.62, 0.40, 0.02], [0.16, 0.18, 0.23, 1],
         fric=(0.9, 0.02, 0.001))
    for lx, ly in [(0.5, 0.6), (0.5, -0.6)]:
        Lg = wb.add_light(); Lg.pos = [lx, ly, 1.4]; Lg.dir = [0, -np.sign(ly) * 0.3, -1]
        Lg.diffuse = [0.45, 0.45, 0.45]
    return spec


def arcade_camera():
    cam = mujoco.MjvCamera(); cam.azimuth = 90; cam.elevation = -18; cam.distance = 1.25
    cam.lookat[:] = [0.60, 0, TABLE_H + 0.08]
    return cam


def build_machine(spec, rng):
    """Add the full cascade machine to `spec.worldbody`; return metadata for detection."""
    wb = spec.worldbody
    meta = {}

    # raised platform hosting marble-run + pendulum + dominoes (extended to fit the pendulum)
    plat_x0, plat_x1 = 0.45, 0.94
    pcx = (plat_x0 + plat_x1) / 2
    _box(wb, "platform", [pcx, 0, PLAT_Z - 0.03], [(plat_x1 - plat_x0) / 2, 0.10, 0.03],
         [0.22, 0.24, 0.30, 1], fric=(0.9, 0.02, 0.001))

    # --- STAGE 1: MARBLE RUN ---
    # The marble rests on a FLAT cup-ledge at the top; the arm's closed gripper pushes it
    # forward off the ledge onto a sloped chute (a reliable push, no fragile grasp). The
    # chute then funnels it down to strike the first domino.
    cup_z = PLAT_Z + 0.12
    cup_cx = 0.43
    _box(wb, "cup", [cup_cx, 0, cup_z - 0.005], [0.065, 0.05, 0.005], [.5, .42, .34, 1], fric=(0.5, 0.01, 0.001))
    _box(wb, "cup_back", [cup_cx - 0.065, 0, cup_z + 0.014], [0.004, 0.05, 0.014], [.45, .35, .28, 1])
    for k, sy in enumerate((-0.046, 0.046)):
        _box(wb, f"cuprail{k}", [cup_cx, sy, cup_z + 0.012], [0.065, 0.004, 0.012], [.45, .35, .28, 1])
    marble_x = cup_cx - 0.03
    _free_sphere(wb, "marble", [marble_x, 0.0, cup_z + 0.018], 0.016, [.72, .72, .82, 1], 0.025,
                 fric=(0.5, 0.01, 0.001))
    meta["marble_r"] = 0.016
    meta["push_start"] = [marble_x - 0.035, 0.0, cup_z + 0.016]   # behind the marble
    meta["push_end"] = [cup_cx + 0.10, 0.0, cup_z + 0.016]        # sweep it off the ledge

    # sloped chute carries the marble down from the cup edge to the dominoes
    chute_deg = 22 + float(rng.uniform(-1, 1))
    csx = cup_cx + 0.065
    clen = 0.06
    q = quat_y(chute_deg)
    ccx = csx + clen * np.cos(np.radians(chute_deg)); ccz = cup_z - 0.006 - clen * np.sin(np.radians(chute_deg))
    _box(wb, "chute", [ccx, 0, ccz], [clen, 0.05, 0.005], [.55, .45, .35, 1], quat=q, fric=(0.3, 0.005, 0.0001))
    for k, sy in enumerate((-0.045, 0.045)):
        _box(wb, f"rail{k}", [ccx, sy, ccz + 0.018], [clen, 0.004, 0.018], [.45, .35, .28, 1], quat=q)
    meta["chute_exit_x"] = csx + 2 * clen * np.cos(np.radians(chute_deg))

    # --- STAGE 2: PENDULUM (energy conservation KE <-> PE) ---
    # A LIGHT hinged pendulum hangs in the marble's path just past the chute. The marble
    # clips the bob and it swings up to a height set by the energy it absorbs (KE->PE) — a
    # measured energy-conservation demonstration. The bob is much lighter than the marble,
    # so the marble keeps almost all its speed and goes on to topple the dominoes (this is
    # what protects the 100%-completion moat). Pure hinge + gravity = deterministic.
    pend_x = meta["chute_exit_x"] + 0.014
    piv_z = PLAT_Z + 0.135
    pL = 0.10                                          # pivot -> bob-center length
    pend = wb.add_body(); pend.name = "pend"; pend.pos = [pend_x, 0, piv_z]
    pj = pend.add_joint(); pj.name = "pend_h"; pj.type = J.mjJNT_HINGE; pj.axis = [0, 1, 0]; pj.range = [-2.8, 2.8]
    pa = pend.add_geom(); pa.type = G.mjGEOM_CAPSULE; pa.size = [0.0035, (pL - 0.012) / 2, 0.0]
    pa.pos = [0, 0, -(pL - 0.012) / 2]; pa.rgba = [.7, .72, .82, 1]; pa.mass = 0.0012
    pb = pend.add_geom(); pb.type = G.mjGEOM_SPHERE; pb.size = [0.012, 0, 0]; pb.pos = [0, 0, -pL]
    pb.rgba = [.85, .3, .3, 1]; pb.mass = 0.003; pb.friction = [0.4, 0.01, 0.001]
    # decorative support post, offset in y so it never touches the marble (which runs at y~0)
    _box(wb, "pend_post", [pend_x, 0.075, piv_z - 0.06], [0.006, 0.006, 0.06], [.4, .4, .45, 1])
    meta["pend_joint"] = "pend_h"
    meta["pend_L"] = pL

    # --- STAGE 3: DOMINO CHAIN ---
    HX, HY, HZ = 0.004, 0.016, 0.045
    n = 5; spacing = 0.037
    dom_x0 = max(meta["chute_exit_x"] + 0.058, plat_x0 + 0.05)
    dom_names = []
    for i in range(n):
        nm = f"dom{i}"; x = dom_x0 + i * spacing; y = float(rng.uniform(-0.0004, 0.0004))
        b = wb.add_body(); b.name = nm; b.pos = [x, y, PLAT_Z + HZ]
        jj = b.add_joint(); jj.type = J.mjJNT_FREE; jj.name = nm + "_f"
        gg = b.add_geom(); gg.type = G.mjGEOM_BOX; gg.size = [HX, HY, HZ]
        gg.rgba = [.93, .93, .95, 1]; gg.mass = 0.02; gg.friction = [0.3, 0.01, 0.001]; gg.condim = 4
        dom_names.append(nm)
    meta["dom_names"] = dom_names
    last_dom_x = dom_x0 + (n - 1) * spacing

    # --- STAGE 4: LAUNCH RAMP (projectile) ---
    lb_x = last_dom_x + 0.03
    slope_x0 = lb_x + 0.015
    sl = (plat_x1 - slope_x0) / 2
    scx = (slope_x0 + plat_x1) / 2
    sdeg = 17
    _box(wb, "launch_slope", [scx, 0, PLAT_Z - 0.004 - sl * np.sin(np.radians(sdeg))],
         [sl, 0.05, 0.004], [.45, .4, .5, 1], quat=quat_y(sdeg), fric=(0.12, 0.004, 0.0001))
    for k, sy in enumerate((-0.045, 0.045)):
        _box(wb, f"slrail{k}", [scx, sy, PLAT_Z + 0.006], [sl, 0.004, 0.018], [.4, .35, .45, 1], quat=quat_y(sdeg))
    _free_sphere(wb, "ball", [lb_x, 0.0, PLAT_Z + 0.014], 0.014, [.95, .55, .2, 1], 0.012,
                 fric=(0.12, 0.004, 0.0001), condim=4)
    meta["plat_edge"] = plat_x1

    # --- STAGE 5: BASKET + BELL ---
    bx, by, bz = 0.99, 0.0, TABLE_H
    _box(wb, "basket_floor", [bx, by, bz + 0.002], [0.09, 0.075, 0.004], [.3, .3, .35, 1], fric=(0.12, 0.01, 0.001))
    _box(wb, "bwall_far", [bx + 0.09, by, bz + 0.05], [0.004, 0.075, 0.05], [.5, .5, .55, 1])
    _box(wb, "bwall_L", [bx, by + 0.075, bz + 0.05], [0.09, 0.004, 0.05], [.5, .5, .55, 1])
    _box(wb, "bwall_R", [bx, by - 0.075, bz + 0.05], [0.09, 0.004, 0.05], [.5, .5, .55, 1])
    bell = wb.add_body(); bell.name = "bell"; bell.pos = [bx - 0.04, 0, bz + 0.085]
    bjt = bell.add_joint(); bjt.name = "bell_h"; bjt.type = J.mjJNT_HINGE; bjt.axis = [0, 1, 0]; bjt.range = [-1.5, 0.1]
    flap = bell.add_geom(); flap.type = G.mjGEOM_BOX; flap.size = [0.003, 0.035, 0.04]; flap.pos = [0, 0, -0.04]
    flap.rgba = [.9, .8, .3, 1]; flap.mass = 0.01; flap.friction = [0.3, 0.01, 0.001]
    meta["basket"] = (bx, by)
    return meta


def build(seed=0):
    rng = np.random.default_rng(seed)
    spec = base_spec()
    meta = build_machine(spec, rng)
    model = spec.compile()
    return model, meta
