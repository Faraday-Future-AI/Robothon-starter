"""Procedurally generate the Braille MuJoCo scene (MJCF) from input text.

Two stations in one world:

  READ station   — a row of tiles with raised dot geoms encoding `text`.
                   A tactile probe rasters them; a `touch` sensor reads dots.
  WRITE station  — a blank tile plus a tray of pegs. The probe carries pegs to
                   the 2x3 dot positions of `reply`, forming Braille by placement.

All rigid-body, fully deterministic. Dimensions are exaggerated (cm-scale dots)
for clean, reproducible contact.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from braille_encoder import dot_offset, text_to_cells, char_to_dots

# ---- geometry constants (metres) -------------------------------------------
DOT_PITCH = 0.012        # centre-to-centre dot spacing within a cell
CELL_PITCH = 0.045       # centre-to-centre spacing between adjacent cells (x)
DOT_RADIUS = 0.0035      # raised dot / peg half-size (x,y)
DOT_HEIGHT = 0.004       # dot/peg half-height (protrusion = 2x this)
TILE_THICK = 0.005       # tile base half-thickness
PROBE_RADIUS = 0.003     # fingertip sphere radius
TILE_Z = 0.02            # tile centre height above floor
WRITE_GAP = 0.06         # x gap between read row end and write tile
PEG_STAGE_Y = -0.040     # staging row y on the write tile
PEG_STAGE_DX = 0.013     # x spacing of staged pegs


@dataclass(frozen=True)
class SceneInfo:
    """Geometry the controllers need to plan scan + write."""
    text: str
    reply: str
    n_cells: int
    cell_pitch: float
    dot_pitch: float
    tile_top_z: float
    probe_radius: float
    dot_height: float        # actual protrusion above tile top
    cell_x0: float
    probe_init: tuple[float, float, float]
    write_tile_x: float
    reply_dots: list[int] = field(default_factory=list)   # dot numbers to place
    peg_names: list[str] = field(default_factory=list)
    peg_init: list[tuple[float, float, float]] = field(default_factory=list)


def _cell_x(i: int, x0: float) -> float:
    return x0 + i * CELL_PITCH


def build_scene_xml(text: str, reply: str = "") -> tuple[str, SceneInfo]:
    """Return (mjcf_xml, SceneInfo) for the reading text and optional reply."""
    cells = text_to_cells(text)
    n = len(cells)
    x0 = 0.0
    tile_top = TILE_Z + TILE_THICK
    write_x = _cell_x(n - 1, x0) + WRITE_GAP if n else WRITE_GAP

    # ---- READ tiles --------------------------------------------------------
    tiles_xml: list[str] = []
    for i, dots in enumerate(cells):
        cx = _cell_x(i, x0)
        tiles_xml.append(f'    <body name="tile_{i}" pos="{cx:.5f} 0 {TILE_Z:.5f}">')
        tiles_xml.append(
            f'      <geom name="tilebase_{i}" type="box" '
            f'size="{CELL_PITCH/2 - 0.002:.5f} {DOT_PITCH*1.6:.5f} {TILE_THICK:.5f}" '
            f'rgba="0.85 0.85 0.88 1"/>'
        )
        for dot in sorted(dots):
            dx, dy = dot_offset(dot, DOT_PITCH)
            dz = TILE_THICK + DOT_HEIGHT
            tiles_xml.append(
                f'      <geom name="dot_{i}_{dot}" type="box" '
                f'pos="{dx:.5f} {dy:.5f} {dz:.5f}" '
                f'size="{DOT_RADIUS:.5f} {DOT_RADIUS:.5f} {DOT_HEIGHT:.5f}" '
                f'rgba="0.15 0.45 0.95 1"/>'
            )
        tiles_xml.append("    </body>")
    tiles_block = "\n".join(tiles_xml)

    # ---- WRITE station -----------------------------------------------------
    reply_dots = sorted(char_to_dots(reply[0])) if reply else []
    write_xml: list[str] = []
    peg_names: list[str] = []
    peg_init: list[tuple[float, float, float]] = []
    if reply:
        # blank write tile (wider, to host targets + staging row)
        write_xml.append(
            f'    <body name="write_tile" pos="{write_x:.5f} 0 {TILE_Z:.5f}">'
        )
        write_xml.append(
            f'      <geom name="write_base" type="box" '
            f'size="0.022 0.055 {TILE_THICK:.5f}" rgba="0.80 0.82 0.78 1"/>'
        )
        # faint target markers at the reply dot positions (visual only)
        for dot in reply_dots:
            dx, dy = dot_offset(dot, DOT_PITCH)
            write_xml.append(
                f'      <site name="target_{dot}" type="cylinder" '
                f'pos="{dx:.5f} {dy:.5f} {TILE_THICK + 0.0005:.5f}" '
                f'size="{DOT_RADIUS*1.3:.5f} 0.0005" rgba="0.2 0.8 0.4 0.5"/>'
            )
        write_xml.append("    </body>")
        # pegs staged on the write tile surface, free joints
        peg_rest_z = tile_top + DOT_HEIGHT
        for k, dot in enumerate(reply_dots):
            name = f"peg_{k}"
            pxk = write_x + (k - (len(reply_dots) - 1) / 2) * PEG_STAGE_DX
            pyk = PEG_STAGE_Y
            peg_names.append(name)
            peg_init.append((pxk, pyk, peg_rest_z))
            write_xml.append(
                f'    <body name="{name}" pos="{pxk:.5f} {pyk:.5f} {peg_rest_z:.5f}">'
            )
            write_xml.append(f'      <freejoint name="{name}_j"/>')
            write_xml.append(
                f'      <geom name="{name}_g" type="box" '
                f'size="{DOT_RADIUS:.5f} {DOT_RADIUS:.5f} {DOT_HEIGHT:.5f}" '
                f'mass="0.002" rgba="0.95 0.55 0.15 1"/>'
            )
            write_xml.append("    </body>")
    write_block = "\n".join(write_xml)

    # probe travel limits must cover both stations
    x_lo, x_hi = -0.1, write_x + 0.05
    px = _cell_x(0, x0)
    xml = f"""<mujoco model="braille_hands">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
  </visual>
  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001" friction="1 0.05 0.005"/>
  </default>

  <worldbody>
    <light name="top" pos="0.2 0 0.6" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.2 0.2 0.22 1"/>

    <!-- READ tiles -->
{tiles_block}

    <!-- WRITE station -->
{write_block}

    <!-- tactile probe: sphere on x/y/z slides -->
    <body name="probe" pos="{px:.5f} 0 {tile_top + 0.05:.5f}">
      <joint name="px" type="slide" axis="1 0 0" range="{x_lo:.5f} {x_hi:.5f}" damping="2"/>
      <joint name="py" type="slide" axis="0 1 0" range="-0.07 0.05" damping="2"/>
      <joint name="pz" type="slide" axis="0 0 1" range="-0.12 0.15" damping="2"/>
      <geom name="probe_tip" type="sphere" size="{PROBE_RADIUS:.5f}" rgba="0.95 0.3 0.2 1"/>
      <site name="tip_site" type="sphere" pos="0 0 0" size="{PROBE_RADIUS*2.2:.5f}"/>
    </body>
  </worldbody>

  <actuator>
    <position name="ax" joint="px" kp="80"  ctrlrange="{x_lo:.5f} {x_hi:.5f}"/>
    <position name="ay" joint="py" kp="80"  ctrlrange="-0.07 0.05"/>
    <position name="az" joint="pz" kp="120" ctrlrange="-0.12 0.15"/>
  </actuator>

  <sensor>
    <touch name="tip_touch" site="tip_site"/>
  </sensor>
</mujoco>
"""
    info = SceneInfo(
        text=text,
        reply=reply,
        n_cells=n,
        cell_pitch=CELL_PITCH,
        dot_pitch=DOT_PITCH,
        tile_top_z=tile_top,
        probe_radius=PROBE_RADIUS,
        dot_height=2 * DOT_HEIGHT,
        cell_x0=x0,
        probe_init=(px, 0.0, tile_top + 0.05),
        write_tile_x=write_x,
        reply_dots=reply_dots,
        peg_names=peg_names,
        peg_init=peg_init,
    )
    return xml, info


if __name__ == "__main__":
    import sys

    txt = sys.argv[1] if len(sys.argv) > 1 else "cat"
    rep = sys.argv[2] if len(sys.argv) > 2 else ""
    xml, info = build_scene_xml(txt, rep)
    import os

    os.makedirs("scene", exist_ok=True)
    with open("scene/braille_scene.xml", "w") as f:
        f.write(xml)
    print(f"wrote scene for text={txt!r} reply={rep!r}: "
          f"{info.n_cells} read cells, {len(info.peg_names)} pegs")
    import mujoco

    m = mujoco.MjModel.from_xml_string(xml)
    print(f"loaded OK: {m.nbody} bodies, {m.nsensor} sensors, {m.nu} actuators")
