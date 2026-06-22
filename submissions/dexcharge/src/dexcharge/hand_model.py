from __future__ import annotations

from pathlib import Path

import mujoco

from . import hand_names
from .config import PROJECT_ROOT


MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_phase2a_hand.xml"

HANDLE_RADIUS = 0.0118
PAD_RADIUS = 0.0030
PAD_HALF_LENGTH = 0.0030
STAGE_BASE_X = -0.020
FINGER_BASE_Y = 0.024

FINGER_STATIONS = {
    "thumb": -0.034,
    "index": -0.056,
    "middle": -0.044,
    "ring": -0.030,
    "little": -0.016,
}


def _finger_xml(name: str, material: str) -> str:
    station = FINGER_STATIONS[name]
    local_x = station - STAGE_BASE_X
    side = 1.0 if name == "thumb" else -1.0
    pad_z = 0.0055 if name == "thumb" else -0.0055
    base_y = side * FINGER_BASE_Y
    flex_range = "-0.016 0.000" if side > 0 else "0.000 0.016"
    dip_range = "-0.006 0.000" if side > 0 else "0.000 0.006"
    return f"""
        <body name="{name}" pos="{local_x:.4f} {base_y:.4f} 0.0000">
          <joint name="{name}_mcp_abd" type="slide" axis="1 0 0" range="-0.004 0.004" damping="0.30" armature="0.0006"/>
          <inertial pos="0 0 0" mass="0.010" diaginertia="0.000004 0.000004 0.000004"/>
          <body name="{name}_mcp_body">
            <joint name="{name}_mcp_flex" type="slide" axis="0 1 0" range="{flex_range}" damping="0.45" armature="0.0008"/>
            <geom name="{name}_proximal" type="capsule" fromto="0 0 0 0 {(-side * 0.010):.4f} 0" size="0.0022" material="{material}" contype="0" conaffinity="0"/>
            <body name="{name}_pip_body">
              <joint name="{name}_pip_flex" type="slide" axis="0 0 1" range="-0.003 0.003" damping="0.25" armature="0.0005"/>
              <geom name="{name}_middle" type="capsule" fromto="0 0 0 0 {(-side * 0.006):.4f} 0" size="0.0019" material="{material}" contype="0" conaffinity="0"/>
              <body name="{name}_dip_body">
                <joint name="{name}_dip_flex" type="slide" axis="0 1 0" range="{dip_range}" damping="0.35" armature="0.0006"/>
                <geom name="{name}_distal" type="capsule" fromto="0 0 0 0 {(-side * 0.004):.4f} 0" size="0.0017" material="{material}" contype="0" conaffinity="0"/>
                <body name="{name}_tip_body">
                  <geom name="{name}_pad" type="capsule" fromto="-{PAD_HALF_LENGTH:.4f} 0 {pad_z:.4f} {PAD_HALF_LENGTH:.4f} 0 {pad_z:.4f}" size="{PAD_RADIUS:.4f}" material="mat_pad" contype="2" conaffinity="3" friction="1.8 0.08 0.02"/>
                  <site name="{name}_tip_site" type="box" pos="0 0 {pad_z:.4f}" size="0.0036 0.0037 0.0037" rgba="0.1 0.8 1.0 0.32"/>
                  <site name="{name}_distal_marker" type="sphere" pos="0 0 {pad_z:.4f}" size="0.0030" rgba="0.1 0.8 1.0 0.18"/>
                  <geom name="{name}_nail_visual" type="box" pos="0 {(-side * 0.002):.4f} {(pad_z + 0.0024):.4f}" size="0.0030 0.0010 0.0007" material="mat_nail" contype="0" conaffinity="0"/>
                </body>
              </body>
            </body>
          </body>
        </body>"""


def build_xml() -> str:
    finger_specs = [
        ("thumb", "mat_thumb"),
        ("index", "mat_index"),
        ("middle", "mat_middle"),
        ("ring", "mat_ring"),
        ("little", "mat_little"),
    ]
    fingers = "\n".join(_finger_xml(*spec) for spec in finger_specs)
    joint_sensors = "\n".join(
        f'    <jointpos name="{joint}_pos" joint="{joint}"/>\n    <jointvel name="{joint}_vel" joint="{joint}"/>'
        for joint in hand_names.STAGE_JOINTS + hand_names.COMPLIANCE_JOINTS + hand_names.FINGER_JOINTS
    )
    actuator_sensors = "\n".join(
        f'    <actuatorfrc name="{actuator}_force" actuator="{actuator}"/>'
        for actuator in hand_names.ALL_ACTUATORS
    )
    finger_actuators = "\n".join(_finger_actuator_xml(joint) for joint in hand_names.FINGER_JOINTS)
    touch_sensors = "\n".join(f'    <touch name="touch_{digit}" site="{digit}_tip_site"/>' for digit in hand_names.DIGITS)
    return f"""<mujoco model="dexcharge_phase2a_hand">
  <compiler angle="radian" eulerseq="xyz" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="6"/>
  <visual>
    <global offwidth="960" offheight="544"/>
  </visual>

  <default>
    <geom friction="1.05 0.06 0.02" solref="0.020 1" solimp="0.86 0.98 0.003" density="900"/>
    <joint damping="0.20" armature="0.002"/>
    <site rgba="0.1 0.8 1.0 0.35"/>
  </default>

  <asset>
    <material name="mat_floor" rgba="0.13 0.14 0.15 1"/>
    <material name="mat_palm" rgba="0.82 0.72 0.58 1"/>
    <material name="mat_palm_pad" rgba="0.12 0.12 0.10 1"/>
    <material name="mat_thumb" rgba="0.88 0.60 0.46 1"/>
    <material name="mat_index" rgba="0.70 0.76 0.92 1"/>
    <material name="mat_middle" rgba="0.62 0.82 0.70 1"/>
    <material name="mat_ring" rgba="0.90 0.75 0.46 1"/>
    <material name="mat_little" rgba="0.88 0.58 0.70 1"/>
    <material name="mat_pad" rgba="0.05 0.08 0.10 1"/>
    <material name="mat_nail" rgba="0.93 0.96 1.0 1"/>
    <material name="mat_connector" rgba="0.18 0.21 0.24 1"/>
    <material name="mat_handle" rgba="0.08 0.16 0.20 1"/>
    <material name="mat_key" rgba="0.04 0.45 1.0 1"/>
    <material name="mat_socket" rgba="0.32 0.34 0.38 1"/>
    <material name="mat_cradle" rgba="0.45 0.48 0.52 1"/>
    <material name="mat_target" rgba="0.1 0.8 0.25 0.45"/>
    <material name="mat_warn" rgba="1.0 0.22 0.12 0.9"/>
  </asset>

  <worldbody>
    <light name="key_light" pos="-0.35 -0.65 1.1" dir="0.35 0.55 -1" diffuse="0.9 0.9 0.84"/>
    <light name="fill_light" pos="0.45 0.45 0.7" dir="-0.3 -0.4 -1" diffuse="0.35 0.38 0.45"/>
    <camera name="hand_overview_cam" pos="0.12 -0.36 0.30" xyaxes="0.93 0.36 0 -0.18 0.47 0.86"/>
    <camera name="cradle_closeup_cam" pos="-0.040 -0.190 0.155" xyaxes="0.98 0.20 0 -0.07 0.34 0.94"/>
    <camera name="fingertip_closeup_cam" pos="-0.045 -0.115 0.130" xyaxes="0.97 0.25 0 -0.10 0.39 0.92"/>
    <camera name="transport_cam" pos="0.070 -0.310 0.250" xyaxes="0.93 0.36 0 -0.20 0.52 0.83"/>
    <camera name="tug_test_view_cam" pos="0.155 -0.170 0.150" xyaxes="0.97 0.24 0 -0.08 0.34 0.94"/>

    <geom name="floor" type="plane" size="1.0 0.7 0.04" material="mat_floor"/>

    <body name="cradle" pos="-0.020 0 0.0890">
      <geom name="cradle_base" type="box" pos="-0.018 0 -0.006" size="0.055 0.041 0.004" material="mat_cradle" contype="0" conaffinity="0"/>
      <geom name="cradle_saddle_visual" type="box" pos="-0.032 0 -0.0030" size="0.027 0.010 0.0018" material="mat_cradle" contype="4" conaffinity="1"/>
      <geom name="cradle_front_saddle_visual" type="box" pos="0.030 0 -0.0040" size="0.026 0.010 0.0012" material="mat_cradle" contype="4" conaffinity="1"/>
      <geom name="cradle_left_rail" type="capsule" fromto="-0.060 0.0104 0 -0.002 0.0104 0" size="0.0028" material="mat_cradle" contype="4" conaffinity="1"/>
      <geom name="cradle_right_rail" type="capsule" fromto="-0.060 -0.0104 0 -0.002 -0.0104 0" size="0.0028" material="mat_cradle" contype="4" conaffinity="1"/>
      <geom name="cradle_front_left_rail" type="capsule" fromto="0.010 0.0104 0 0.054 0.0104 0" size="0.0028" material="mat_cradle" contype="0" conaffinity="0"/>
      <geom name="cradle_front_right_rail" type="capsule" fromto="0.010 -0.0104 0 0.054 -0.0104 0" size="0.0028" material="mat_cradle" contype="0" conaffinity="0"/>
      <site name="cradle_frame" pos="-0.026 0 0.012" size="0.0025" rgba="1 1 0 1"/>
    </body>

    <body name="free_connector" pos="0.000 0 0.100">
      <freejoint name="connector_free"/>
      <inertial pos="-0.010 0 0" mass="0.36" diaginertia="0.00042 0.00036 0.00036"/>
      <geom name="connector_handle" type="capsule" fromto="-0.058 0 0 -0.006 0 0" size="{HANDLE_RADIUS:.4f}" material="mat_handle" contype="1" conaffinity="6" friction="1.8 0.08 0.02"/>
      <geom name="connector_handle_rib_a" type="box" pos="-0.047 0 0.012" size="0.0012 0.010 0.0010" material="mat_key" contype="1" conaffinity="6" friction="1.8 0.08 0.02"/>
      <geom name="connector_handle_rib_b" type="box" pos="-0.033 0 0.012" size="0.0012 0.010 0.0010" material="mat_key" contype="1" conaffinity="6" friction="1.8 0.08 0.02"/>
      <geom name="connector_handle_rib_c" type="box" pos="-0.019 0 0.012" size="0.0012 0.010 0.0010" material="mat_key" contype="1" conaffinity="6" friction="1.8 0.08 0.02"/>
      <geom name="connector_shoulder" type="box" pos="-0.001 0 0" size="0.006 0.0135 0.0135" material="mat_connector" contype="1" conaffinity="6"/>
      <geom name="connector_body" type="box" pos="0.015 0 0" size="0.014 0.0090 0.0090" material="mat_connector" contype="1" conaffinity="6"/>
      <geom name="connector_nose" type="box" pos="0.035 0 0" size="0.014 0.0062 0.0062" material="mat_connector" contype="1" conaffinity="6"/>
      <geom name="connector_nose_top_chamfer" type="box" pos="0.048 0 0.0047" euler="0 -0.32 0" size="0.006 0.0058 0.0013" material="mat_connector" contype="1" conaffinity="6"/>
      <geom name="connector_nose_bottom_chamfer" type="box" pos="0.048 0 -0.0047" euler="0 0.32 0" size="0.006 0.0058 0.0013" material="mat_connector" contype="1" conaffinity="6"/>
      <geom name="connector_key_rail" type="box" pos="0.033 0.0048 0.0088" size="0.014 0.0016 0.0026" material="mat_key" contype="1" conaffinity="6"/>
      <geom name="connector_orientation_marker" type="box" pos="-0.050 -0.0104 0.0104" size="0.005 0.0012 0.0012" material="mat_key" contype="0" conaffinity="0"/>
      <site name="connector_frame" pos="0 0 0" size="0.003" rgba="0 1 0 1"/>
      <site name="connector_tip" pos="0.051 0 0" size="0.003" rgba="1 0 0 1"/>
    </body>

    <body name="stage_x_body" pos="{STAGE_BASE_X:.4f} 0 0.100">
      <joint name="stage_x" type="slide" axis="1 0 0" range="-0.090 0.240" damping="1.0" armature="0.01"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="0.00003 0.00003 0.00003"/>
      <body name="stage_y_body">
        <joint name="stage_y" type="slide" axis="0 1 0" range="-0.020 0.020" damping="0.9" armature="0.008"/>
        <inertial pos="0 0 0" mass="0.04" diaginertia="0.000025 0.000025 0.000025"/>
        <body name="stage_z_body">
          <joint name="stage_z" type="slide" axis="0 0 1" range="-0.020 0.075" damping="1.0" armature="0.008"/>
          <inertial pos="0 0 0" mass="0.04" diaginertia="0.000025 0.000025 0.000025"/>
          <body name="stage_roll_body">
            <joint name="stage_roll" type="hinge" axis="1 0 0" range="-0.18 0.18" damping="0.20" armature="0.003"/>
            <inertial pos="0 0 0" mass="0.025" diaginertia="0.000012 0.000012 0.000012"/>
            <body name="stage_pitch_body">
              <joint name="stage_pitch" type="hinge" axis="0 1 0" range="-0.16 0.16" damping="0.20" armature="0.003"/>
              <inertial pos="0 0 0" mass="0.024" diaginertia="0.000011 0.000011 0.000011"/>
              <body name="stage_yaw_body">
                <joint name="stage_yaw" type="hinge" axis="0 0 1" range="-0.22 0.22" damping="0.20" armature="0.003"/>
                <inertial pos="0 0 0" mass="0.023" diaginertia="0.000010 0.000010 0.000010"/>
                <body name="compliance_x_body">
                  <joint name="compliance_x" type="slide" axis="1 0 0" range="-0.012 0.004" stiffness="3000" damping="18.0" armature="0.002"/>
                  <inertial pos="0 0 0" mass="0.022" diaginertia="0.000010 0.000010 0.000010"/>
                  <body name="compliance_y_body">
                    <joint name="compliance_y" type="slide" axis="0 1 0" range="-0.010 0.010" stiffness="2200" damping="18.0" armature="0.001"/>
                    <inertial pos="0 0 0" mass="0.020" diaginertia="0.000009 0.000009 0.000009"/>
                    <body name="compliance_z_body">
                      <joint name="compliance_z" type="slide" axis="0 0 1" range="-0.010 0.010" stiffness="4200" damping="22.0" armature="0.001"/>
                      <inertial pos="0 0 0" mass="0.018" diaginertia="0.000008 0.000008 0.000008"/>
                      <body name="compliance_roll_body">
                        <joint name="compliance_roll" type="hinge" axis="1 0 0" range="-0.16 0.16" stiffness="0.42" damping="0.090" armature="0.0005"/>
                        <inertial pos="0 0 0" mass="0.016" diaginertia="0.000007 0.000007 0.000007"/>
                        <body name="compliance_pitch_body">
                          <joint name="compliance_pitch" type="hinge" axis="0 1 0" range="-0.18 0.18" stiffness="4.50" damping="0.420" armature="0.0005"/>
                          <inertial pos="0 0 0" mass="0.014" diaginertia="0.000006 0.000006 0.000006"/>
                          <body name="compliance_yaw_body">
                            <joint name="compliance_yaw" type="hinge" axis="0 0 1" range="-0.24 0.24" stiffness="0.45" damping="0.110" armature="0.0005"/>
                            <inertial pos="0 0 0" mass="0.012" diaginertia="0.000005 0.000005 0.000005"/>
                            <body name="palm" pos="0 0 0">
                              <inertial pos="-0.030 0 -0.010" mass="0.18" diaginertia="0.00018 0.00018 0.00012"/>
                              <geom name="palm_plate" type="box" pos="-0.030 0 -0.0200" size="0.048 0.004 0.0042" material="mat_palm" contype="0" conaffinity="0" friction="1.2 0.05 0.02"/>
                              <geom name="palm_grip_pad" type="box" pos="-0.012 0 -0.0143" size="0.030 0.0145 0.0015" material="mat_palm_pad" contype="2" conaffinity="3" friction="1.5 0.06 0.02"/>
                              <geom name="palm_back" type="box" pos="-0.030 0 0.022" size="0.045 0.030 0.004" material="mat_palm" contype="0" conaffinity="0"/>
                              <site name="palm_frame" pos="-0.030 0 0" size="0.003" rgba="0 1 0 1"/>
                              <site name="palm_touch_site" type="box" pos="-0.012 0 -0.0131" size="0.031 0.015 0.0020" rgba="0.2 1.0 0.35 0.28"/>
                              <site name="wrist_wrench_site" pos="-0.060 0 0.002" size="0.003" rgba="1 0.1 0.1 1"/>
                              {fingers}
                            </body>
                          </body>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="socket_root" pos="0.160 0 0.155" euler="0 0 0">
      <geom name="socket_mount" type="box" pos="0.010 0 0" size="0.010 0.040 0.034" material="mat_socket" contype="0" conaffinity="0"/>
      <geom name="socket_left_wall" type="capsule" fromto="-0.020 0.0122 0 0.052 0.0122 0" size="0.0020" material="mat_socket" contype="4" conaffinity="1"/>
      <geom name="socket_right_wall" type="capsule" fromto="-0.020 -0.0122 0 0.052 -0.0122 0" size="0.0020" material="mat_socket" contype="4" conaffinity="1"/>
      <geom name="socket_top_wall" type="capsule" fromto="-0.020 0 0.0122 0.052 0 0.0122" size="0.0020" material="mat_socket" contype="4" conaffinity="1"/>
      <geom name="socket_bottom_wall" type="capsule" fromto="-0.020 0 -0.0122 0.052 0 -0.0122" size="0.0020" material="mat_socket" contype="4" conaffinity="1"/>
      <geom name="socket_key_visual" type="box" pos="-0.032 0.0078 0.0145" size="0.010 0.004 0.001" material="mat_key" contype="0" conaffinity="0"/>
      <site name="socket_frame" pos="0 0 0" size="0.003" rgba="1 1 0 1"/>
      <site name="socket_entrance" pos="-0.032 0 0" size="0.002" rgba="0 1 1 1"/>
      <site name="socket_seat" pos="0.046 0 0" size="0.002" rgba="1 0.5 0 1"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_stage_x" joint="stage_x" kp="360" ctrllimited="true" ctrlrange="-0.090 0.240" forcelimited="true" forcerange="-35 35"/>
    <position name="act_stage_y" joint="stage_y" kp="360" ctrllimited="true" ctrlrange="-0.020 0.020" forcelimited="true" forcerange="-22 22"/>
    <position name="act_stage_z" joint="stage_z" kp="6000" ctrllimited="true" ctrlrange="-0.020 0.075" forcelimited="true" forcerange="-180 180"/>
    <position name="act_stage_roll" joint="stage_roll" kp="10" ctrllimited="true" ctrlrange="-0.18 0.18" forcelimited="true" forcerange="-3.0 3.0"/>
    <position name="act_stage_pitch" joint="stage_pitch" kp="10" ctrllimited="true" ctrlrange="-0.16 0.16" forcelimited="true" forcerange="-3.0 3.0"/>
    <position name="act_stage_yaw" joint="stage_yaw" kp="10" ctrllimited="true" ctrlrange="-0.22 0.22" forcelimited="true" forcerange="-3.0 3.0"/>
{finger_actuators}
  </actuator>

  <sensor>
{touch_sensors}
    <touch name="touch_palm" site="palm_touch_site"/>
{joint_sensors}
    <force name="wrist_force" site="wrist_wrench_site"/>
    <torque name="wrist_torque" site="wrist_wrench_site"/>
{actuator_sensors}
    <framepos name="palm_frame_pos" objtype="site" objname="palm_frame"/>
    <framequat name="palm_frame_quat" objtype="site" objname="palm_frame"/>
    <framepos name="connector_frame_pos" objtype="site" objname="connector_frame"/>
    <framequat name="connector_frame_quat" objtype="site" objname="connector_frame"/>
    <framepos name="connector_tip_pos" objtype="site" objname="connector_tip"/>
    <framepos name="cradle_frame_pos" objtype="site" objname="cradle_frame"/>
    <framepos name="socket_frame_pos" objtype="site" objname="socket_frame"/>
    <framequat name="socket_frame_quat" objtype="site" objname="socket_frame"/>
  </sensor>
</mujoco>
"""


def _finger_actuator_xml(joint: str) -> str:
    if joint.endswith("_mcp_abd") or joint.endswith("_pip_flex"):
        kp, force = 28.0, 1.2
    elif joint.endswith("_mcp_flex"):
        kp, force = 220.0, 18.0
    else:
        kp, force = 150.0, 9.0
    return (
        f'    <position name="act_{joint}" joint="{joint}" kp="{kp:g}" '
        f'ctrllimited="true" ctrlrange="-0.016 0.016" '
        f'forcelimited="true" forcerange="-{force:g} {force:g}"/>'
    )


def ensure_model_file(path: str | Path | None = None) -> Path:
    out = Path(path) if path is not None else MODEL_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    xml = "\n".join(line.rstrip() for line in build_xml().splitlines()) + "\n"
    out.write_text(xml, encoding="utf-8")
    return out


def load_hand_model() -> mujoco.MjModel:
    if not MODEL_PATH.exists():
        ensure_model_file()
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


def model_counts(model: mujoco.MjModel) -> dict[str, int]:
    return {
        "nbody": int(model.nbody),
        "njnt": int(model.njnt),
        "ngeom": int(model.ngeom),
        "nu": int(model.nu),
        "nsensor": int(model.nsensor),
    }


def validate_hand_objects(model: mujoco.MjModel) -> list[str]:
    missing: list[str] = []
    for body in hand_names.REQUIRED_BODIES:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body) < 0:
            missing.append(f"body:{body}")
    for joint in hand_names.STAGE_JOINTS + hand_names.COMPLIANCE_JOINTS + hand_names.FINGER_JOINTS:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint) < 0:
            missing.append(f"joint:{joint}")
    for actuator in hand_names.ALL_ACTUATORS:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator) < 0:
            missing.append(f"actuator:{actuator}")
    for site in hand_names.REQUIRED_SITES:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site) < 0:
            missing.append(f"site:{site}")
    for camera in hand_names.REQUIRED_CAMERAS:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
            missing.append(f"camera:{camera}")
    sensor_names = hand_names.FINGERTIP_TOUCH_SENSORS + ("touch_palm", "wrist_force", "wrist_torque") + hand_names.EVALUATOR_SENSOR_NAMES
    for sensor in sensor_names:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor) < 0:
            missing.append(f"sensor:{sensor}")
    return missing


def main() -> int:
    path = ensure_model_file()
    model = mujoco.MjModel.from_xml_path(str(path))
    print({"path": str(path), "counts": model_counts(model), "missing": validate_hand_objects(model)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
