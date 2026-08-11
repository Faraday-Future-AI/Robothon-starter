"""Programmatic MJCF construction for the Weft scenes.

Everything in this project is generated from code — there are no external mesh
or model assets. That keeps the install to `pip install mujoco numpy` and makes
every scene parameter (cloth resolution, rope stiffness, arm geometry) a single
number in one place rather than a magic constant buried in a binary asset.

Two facts about MuJoCo 3.11 shape the code below; both were established
empirically (see README, "Engine notes"):

  1. 2D flex elasticity is *not* the old `mujoco.elasticity.shell` plugin any
     more — it is native, via <elasticity young/poisson/thickness/elastic2d>.
     `elastic2d` defaults to "none", so a flex with a Young's modulus set but no
     `elastic2d` compiles fine and silently has no elastic forces at all.
  2. <pin> together with <elasticity> corrupts memory and segfaults the process
     on the *second* model compilation. We never pin: cloth is anchored with
     equality constraints, which is also how the grippers hold it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Scene constants (metres, kilograms, seconds)
# --------------------------------------------------------------------------

TABLE_TOP = 0.40  # height of the work surface
TABLE_HALF = (0.40, 0.30, 0.02)  # half-extents of the table slab


@dataclass(frozen=True)
class ArmSpec:
    """A 6-DOF arm with a parallel-jaw gripper, mounted on a pedestal."""

    name: str
    base_pos: tuple[float, float, float]
    base_yaw: float = 0.0  # degrees, rotation of the whole arm about +Z
    # Tall enough that the shoulder sits above the bench: a shoulder below the
    # work surface forces the elbow to come up through the table, which the
    # collision geometry (correctly) refuses to allow.
    pedestal: float = 0.44
    upper: float = 0.36
    fore: float = 0.32
    wrist: float = 0.09
    finger: float = 0.05
    rgba: str = "0.72 0.74 0.78 1"
    accent: str = "0.20 0.55 0.85 1"


@dataclass(frozen=True)
class ClothSpec:
    """A rectangular flex sheet.

    `count` is vertices per side; the sheet spans (count-1)*spacing metres.
    11x11 sustains ~2x realtime with two grippers attached, which is the
    working point the tasks are tuned around.
    """

    name: str = "cloth"
    count: tuple[int, int] = (11, 11)
    spacing: float = 0.026
    pos: tuple[float, float, float] = (0.0, 0.0, TABLE_TOP + 0.004)
    mass: float = 0.12
    radius: float = 0.003
    young: float = 8e3
    poisson: float = 0.30
    thickness: float = 1.5e-3
    damping: float = 2e-3
    elastic2d: str = "both"  # none | bend | stretch | both
    # Sliding friction against the bench. High friction pins the trailing edge
    # while the grippers carry the leading edge away, and since a sheet cannot
    # stretch, the run measures that as strain instead of as motion. 0.35 is
    # fabric on a smooth worktop; 0.8 is fabric on rubber.
    friction: float = 0.35
    # Layers must collide, or a folded sheet quietly passes through itself and
    # both halves settle at the same height. Costs about half the step rate
    # (7.2x -> 3.6x realtime on the fold task), which is affordable.
    selfcollide: str = "auto"
    rgba: str = "0.90 0.36 0.30 1"


@dataclass(frozen=True)
class RopeSpec:
    """A cable-plugin rope.

    bend/twist are the elastic moduli fed to mujoco.elasticity.cable. They are
    *very* sensitive: at 2e4 a 0.7 m rope behaves like a steel bar and will not
    even sag under its own weight. Floppy-but-stable lives near 1e2.
    """

    name: str = "rope"
    count: int = 44
    length: float = 0.62
    radius: float = 0.007
    pos: tuple[float, float, float] = (-0.31, 0.0, TABLE_TOP + 0.02)
    bend: float = 1.2e2
    twist: float = 1.0e3
    damping: float = 0.012
    armature: float = 5e-4
    rgba: str = "0.95 0.72 0.15 1"


# --------------------------------------------------------------------------
# Fragment builders
# --------------------------------------------------------------------------


def _arm(spec: ArmSpec) -> str:
    """Serial 6R arm: pan, lift, elbow, wrist pitch, wrist roll, jaw.

    Joint ranges are deliberately generous — the IK is damped least-squares and
    clamps to these, so tight limits show up as unreachable targets rather than
    as solver failures.
    """
    n, a = spec.name, spec.accent
    x, y, z = spec.base_pos
    return f"""
    <body name="{n}_base" pos="{x} {y} {z}" euler="0 0 {spec.base_yaw}">
      <geom name="{n}_pedestal" type="cylinder" size="0.055 {spec.pedestal / 2}"
            pos="0 0 {spec.pedestal / 2}" rgba="0.30 0.32 0.36 1"/>
      <body name="{n}_shoulder" pos="0 0 {spec.pedestal + 0.05}">
        <joint name="{n}_pan" type="hinge" axis="0 0 1" range="-180 180"
               damping="1.2" armature="0.02"/>
        <geom name="{n}_g_shoulder" type="sphere" size="0.048" rgba="{a}"/>
        <body name="{n}_upper" pos="0 0 0.03">
          <joint name="{n}_lift" type="hinge" axis="0 1 0" range="-120 120"
                 damping="1.2" armature="0.02"/>
          <geom name="{n}_g_upper" type="capsule" size="0.034"
                fromto="0 0 0 0 0 {spec.upper}" rgba="{spec.rgba}"/>
          <body name="{n}_fore" pos="0 0 {spec.upper}">
            <joint name="{n}_elbow" type="hinge" axis="0 1 0" range="-160 160"
                   damping="0.9" armature="0.015"/>
            <geom name="{n}_g_elbow" type="sphere" size="0.036" rgba="{a}"/>
            <geom name="{n}_g_fore" type="capsule" size="0.028"
                  fromto="0 0 0 0 0 {spec.fore}" rgba="{spec.rgba}"/>
            <body name="{n}_wrist" pos="0 0 {spec.fore}">
              <joint name="{n}_pitch" type="hinge" axis="0 1 0" range="-160 160"
                     damping="0.5" armature="0.008"/>
              <geom name="{n}_g_wrist" type="capsule" size="0.024"
                    fromto="0 0 0 0 0 {spec.wrist}" rgba="{spec.rgba}"/>
              <body name="{n}_palm" pos="0 0 {spec.wrist}">
                <joint name="{n}_roll" type="hinge" axis="0 0 1" range="-180 180"
                       damping="0.4" armature="0.006"/>
                <geom name="{n}_g_palm" type="box" size="0.030 0.014 0.014"
                      rgba="{a}"/>
                <!-- Grasp reference frame: the point midway between the jaws.
                     IK targets this site; grasp proximity is measured from it. -->
                <site name="{n}_pinch" pos="0 0 {0.014 + spec.finger}"
                      size="0.006" rgba="0 1 0 0.35"/>
                <body name="{n}_jaw_l" pos="-0.020 0 0.016">
                  <joint name="{n}_grip_l" type="slide" axis="1 0 0"
                         range="-0.014 0.020" damping="4" armature="0.004"/>
                  <geom name="{n}_g_jaw_l" type="box"
                        size="0.006 0.012 {spec.finger / 2}"
                        pos="0 0 {spec.finger / 2}" rgba="0.15 0.16 0.18 1"
                        friction="1.4 0.02 0.001" condim="4"/>
                </body>
                <body name="{n}_jaw_r" pos="0.020 0 0.016">
                  <joint name="{n}_grip_r" type="slide" axis="-1 0 0"
                         range="-0.014 0.020" damping="4" armature="0.004"/>
                  <geom name="{n}_g_jaw_r" type="box"
                        size="0.006 0.012 {spec.finger / 2}"
                        pos="0 0 {spec.finger / 2}" rgba="0.15 0.16 0.18 1"
                        friction="1.4 0.02 0.001" condim="4"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def _arm_actuators(spec: ArmSpec) -> str:
    n = spec.name
    # kp/kv chosen so a step of ~10 cm at the pinch settles in ~0.4 s without
    # overshooting into the cloth. The jaws are deliberately softer: a stiff jaw
    # against a 3 mm flex vertex is a numerical spike.
    return f"""
    <position name="{n}_a_pan"   joint="{n}_pan"    kp="220" kv="18"/>
    <position name="{n}_a_lift"  joint="{n}_lift"   kp="320" kv="26"/>
    <position name="{n}_a_elbow" joint="{n}_elbow"  kp="220" kv="16"/>
    <position name="{n}_a_pitch" joint="{n}_pitch"  kp="110" kv="8"/>
    <position name="{n}_a_roll"  joint="{n}_roll"   kp="60"  kv="4"/>
    <position name="{n}_a_gl"    joint="{n}_grip_l" kp="180" kv="12"/>
    <position name="{n}_a_gr"    joint="{n}_grip_r" kp="180" kv="12"/>"""


def _cloth(spec: ClothSpec) -> str:
    nx, ny = spec.count
    s = spec.spacing
    x, y, z = spec.pos
    return f"""
    <flexcomp name="{spec.name}" type="grid" count="{nx} {ny} 1"
              spacing="{s} {s} {s}" pos="{x} {y} {z}" dim="2"
              mass="{spec.mass}" radius="{spec.radius}" rgba="{spec.rgba}">
      <elasticity young="{spec.young}" poisson="{spec.poisson}"
                  thickness="{spec.thickness}" damping="{spec.damping}"
                  elastic2d="{spec.elastic2d}"/>
      <contact selfcollide="{spec.selfcollide}" internal="false"
               solref="0.008 1" solimp="0.9 0.95 0.001"
               friction="{spec.friction} 0.005 0.0001"/>
    </flexcomp>"""


def _rope(spec: RopeSpec) -> str:
    x, y, z = spec.pos
    return f"""
    <composite prefix="{spec.name}" type="cable" curve="s 0 0"
               count="{spec.count} 1 1" size="{spec.length}"
               offset="{x} {y} {z}" initial="none">
      <plugin plugin="mujoco.elasticity.cable">
        <config key="bend"  value="{spec.bend}"/>
        <config key="twist" value="{spec.twist}"/>
        <config key="vmax"  value="0"/>
      </plugin>
      <joint kind="main" damping="{spec.damping}" armature="{spec.armature}"/>
      <geom type="capsule" size="{spec.radius}" rgba="{spec.rgba}"
            condim="3" friction="0.9 0.01 0.001"/>
    </composite>"""


def cloth_vertex_body(spec: ClothSpec, ix: int, iy: int) -> str:
    """Body name flexcomp generates for grid vertex (ix, iy).

    flexcomp flattens a grid to `<name>_<k>` with **k = iy + ny*ix** — the
    second index varies fastest, not the first. Getting this backwards is
    invisible on a square sheet at rest (both orderings name real vertices in
    the right places) and only shows up as the far corner being grasped instead
    of the near one. tests/test_cloth_index.py pins it against the engine.
    """
    _, ny = spec.count
    return f"{spec.name}_{iy + ny * ix}"


def rope_segments(spec: RopeSpec) -> int:
    """Number of bodies a cable composite actually creates.

    `count` is the number of control points; the composite builds one body per
    *interval*, so there are count-1 of them. Indexing to `count` walks off the
    end of the chain and the model fails to compile with an unhelpful message
    about an unknown element in an equality constraint.
    """
    return spec.count - 1


def rope_body(spec: RopeSpec, i: int) -> str:
    """Body name for rope segment i (0-based, i < rope_segments(spec))."""
    n = rope_segments(spec)
    if not 0 <= i < n:
        raise IndexError(f"rope segment {i} out of range (0..{n - 1})")
    if i == 0:
        return f"{spec.name}B_first"
    if i == n - 1:
        return f"{spec.name}B_last"
    return f"{spec.name}B_{i}"


def _welds(arms: list[ArmSpec], targets: list[str], solref: str = "0.006 1") -> str:
    """One (inactive) weld per gripper x graspable body.

    MuJoCo needs every equality declared at compile time, so a "pick any vertex"
    grasp means predeclaring the whole cross product. Inactive equalities cost
    nothing at runtime (they never enter nefc), so this is cheap; only the
    model-compile side grows.
    """
    out = []
    for arm in arms:
        for t in targets:
            out.append(
                f'    <weld name="grasp_{arm.name}_{t}" body1="{arm.name}_palm" '
                f'body2="{t}" active="false" solref="{solref}" '
                f'solimp="0.95 0.99 0.001"/>'
            )
    return "\n".join(out)


# --------------------------------------------------------------------------
# Scene assembly
# --------------------------------------------------------------------------


@dataclass
class Scene:
    """A compiled-ready MJCF document plus the specs used to build it."""

    xml: str
    arms: list[ArmSpec]
    cloth: ClothSpec | None
    rope: RopeSpec | None
    grasp_targets: list[str] = field(default_factory=list)


_HEADER = """<mujoco model="weft">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{dt}" solver="CG" iterations="{iters}" tolerance="1e-8"
          integrator="implicitfast" cone="elliptic" gravity="0 0 -9.81"/>
  <size memory="64M"/>
  <visual>
    <!-- The offscreen framebuffer defaults to 640x480 and the renderer refuses
         any larger request, so the demo resolution has to be declared here. -->
    <global offwidth="1920" offheight="1080"/>
    <headlight ambient="0.42 0.42 0.45" diffuse="0.55 0.55 0.55"
               specular="0.15 0.15 0.15"/>
    <rgba haze="0.12 0.13 0.16 1"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map znear="0.02" zfar="24"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient"
             rgb1="0.10 0.12 0.16" rgb2="0.02 0.02 0.04" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.16 0.17 0.20" rgb2="0.21 0.22 0.26"/>
    <material name="floor" texture="grid" texrepeat="6 6" reflectance="0.08"/>
    <material name="bench" rgba="0.26 0.28 0.33 1" reflectance="0.05"/>
  </asset>
  <default>
    <geom solref="0.008 1" solimp="0.9 0.95 0.001"/>
  </default>
"""


def build_scene(
    arms: list[ArmSpec],
    cloth: ClothSpec | None = None,
    rope: RopeSpec | None = None,
    extra_bodies: str = "",
    extra_equality: str = "",
    grasp_targets: list[str] | None = None,
    dt: float = 0.002,
    iterations: int = 100,
) -> Scene:
    """Assemble a full MJCF document.

    `grasp_targets` are body names a gripper may weld to. Pass an explicit list
    to keep the cross product small — for cloth the boundary vertices are the
    only ones a jaw can realistically pinch.
    """
    targets = list(grasp_targets or [])
    needs_cable = rope is not None

    parts = [_HEADER.format(dt=dt, iters=iterations)]
    if needs_cable:
        parts.append(
            '  <extension>\n'
            '    <plugin plugin="mujoco.elasticity.cable"/>\n'
            '  </extension>\n'
        )
    parts.append("  <worldbody>\n")
    parts.append(
        '    <light name="key" pos="0.6 -0.8 2.0" dir="-0.3 0.4 -1" '
        'diffuse="0.8 0.8 0.8" specular="0.2 0.2 0.2" castshadow="true"/>\n'
        '    <light name="fill" pos="-0.9 0.7 1.6" dir="0.4 -0.3 -1" '
        'diffuse="0.3 0.32 0.36" castshadow="false"/>\n'
        '    <geom name="floor" type="plane" size="4 4 0.1" material="floor"/>\n'
    )
    tw, td, th = TABLE_HALF
    parts.append(
        f'    <body name="table" pos="0 0 {TABLE_TOP - th}">\n'
        f'      <geom name="table_top" type="box" size="{tw} {td} {th}" '
        f'material="bench" friction="0.9 0.01 0.001" condim="4"/>\n'
        f'    </body>\n'
    )
    # Cameras: `demo` is the hero shot used for the video, `top` is the metric
    # view (a flat overhead read of cloth coverage is easy to eyeball), `wrist`
    # rides the left arm.
    parts.append(
        # Framed on the bench centre at (0, 0, 0.42). The xyaxes are the camera's
        # right and up vectors, computed rather than eyeballed — the first
        # hand-picked pose cropped the right arm out of frame.
        '    <camera name="demo" fovy="50" pos="1.05 -1.20 1.10" '
        'xyaxes="0.7526 0.6584 0 -0.2583 0.2952 0.9198"/>\n'
        '    <camera name="top" fovy="45" pos="0 0 1.32" xyaxes="1 0 0 0 1 0"/>\n'
        '    <camera name="front" fovy="48" pos="0 -1.25 0.82" '
        'xyaxes="1 0 0 0 0.42 0.91"/>\n'
    )
    for arm in arms:
        parts.append(_arm(arm))
    if cloth is not None:
        parts.append(_cloth(cloth))
    if rope is not None:
        parts.append(_rope(rope))
    parts.append(extra_bodies)
    parts.append("\n  </worldbody>\n")

    weld_xml = _welds(arms, targets)
    if weld_xml or extra_equality:
        parts.append("  <equality>\n")
        parts.append(weld_xml)
        parts.append("\n" + extra_equality if extra_equality else "")
        parts.append("\n  </equality>\n")

    parts.append("  <actuator>\n")
    for arm in arms:
        parts.append(_arm_actuators(arm))
    parts.append("\n  </actuator>\n")
    parts.append("</mujoco>\n")

    return Scene(
        xml="".join(parts), arms=arms, cloth=cloth, rope=rope, grasp_targets=targets
    )


def cloth_boundary_targets(spec: ClothSpec) -> list[str]:
    """Boundary vertices of the sheet — the set a jaw can actually pinch."""
    nx, ny = spec.count
    out = []
    for iy in range(ny):
        for ix in range(nx):
            if ix in (0, nx - 1) or iy in (0, ny - 1):
                out.append(cloth_vertex_body(spec, ix, iy))
    return out


def default_arms() -> list[ArmSpec]:
    """Bimanual layout: two arms on stands just outside the bench footprint.

    Mounted beside the bench, not in front of it: a front-mounted pair cannot
    cover the far half of the sheet with the jaw pointing straight down, because
    holding that orientation puts the wrist origin 0.154 m directly above the
    target and pushes the shoulder-to-wrist distance past upper+fore.

    Each arm owns its own half of the sheet with a margin of overlap across the
    centreline, which is also how a real bimanual cell divides the work.
    """
    x = TABLE_HALF[0] + 0.04
    return [
        ArmSpec(name="left", base_pos=(-x, -0.26, 0.0), base_yaw=0.0),
        ArmSpec(name="right", base_pos=(x, -0.26, 0.0), base_yaw=0.0),
    ]
