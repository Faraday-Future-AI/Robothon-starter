from __future__ import annotations


DIGITS = ("thumb", "index", "middle", "ring", "little")

FINGER_JOINT_SUFFIXES = ("mcp_abd", "mcp_flex", "pip_flex", "dip_flex")

FINGER_JOINTS = tuple(f"{digit}_{suffix}" for digit in DIGITS for suffix in FINGER_JOINT_SUFFIXES)

FINGER_ACTUATORS = tuple(f"act_{joint}" for joint in FINGER_JOINTS)

FINGERTIP_TOUCH_SENSORS = tuple(f"touch_{digit}" for digit in DIGITS)

STAGE_JOINTS = (
    "stage_x",
    "stage_y",
    "stage_z",
    "stage_roll",
    "stage_pitch",
    "stage_yaw",
)

COMPLIANCE_JOINTS = (
    "compliance_x",
    "compliance_y",
    "compliance_z",
    "compliance_roll",
    "compliance_pitch",
    "compliance_yaw",
)

STAGE_ACTUATORS = (
    "act_stage_x",
    "act_stage_y",
    "act_stage_z",
    "act_stage_roll",
    "act_stage_pitch",
    "act_stage_yaw",
)

ALL_ACTUATORS = STAGE_ACTUATORS + FINGER_ACTUATORS

REQUIRED_BODIES = (
    "palm",
    "free_connector",
    "cradle",
    "socket_root",
) + DIGITS

REQUIRED_SITES = (
    "palm_frame",
    "palm_touch_site",
    "wrist_wrench_site",
    "connector_frame",
    "connector_tip",
    "cradle_frame",
    "socket_frame",
    "socket_entrance",
    "socket_seat",
) + tuple(f"{digit}_tip_site" for digit in DIGITS)

REQUIRED_CAMERAS = (
    "hand_overview_cam",
    "cradle_closeup_cam",
    "fingertip_closeup_cam",
    "transport_cam",
    "tug_test_view_cam",
)

EVALUATOR_SENSOR_NAMES = (
    "connector_frame_pos",
    "connector_frame_quat",
    "cradle_frame_pos",
    "socket_frame_pos",
    "socket_frame_quat",
)
