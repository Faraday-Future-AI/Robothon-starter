from __future__ import annotations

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

ACTUATORS = (
    "act_stage_x",
    "act_stage_y",
    "act_stage_z",
    "act_stage_roll",
    "act_stage_pitch",
    "act_stage_yaw",
)

TOUCH_SENSORS = (
    "touch_left",
    "touch_right",
    "touch_top",
    "touch_bottom",
)

REQUIRED_BODIES = (
    "stage_x_body",
    "stage_y_body",
    "stage_z_body",
    "dev_fixture",
    "connector",
    "socket_root",
)

REQUIRED_SITES = (
    "connector_frame",
    "connector_tip",
    "socket_frame",
    "socket_entrance",
    "socket_seat",
    "touch_left_site",
    "touch_right_site",
    "touch_top_site",
    "touch_bottom_site",
    "wrist_wrench_site",
    "fixture_label_site",
)

REQUIRED_CAMERAS = (
    "overview_cam",
    "connector_closeup_cam",
)

SENSOR_NAMES = TOUCH_SENSORS + (
    "stage_x_pos",
    "stage_y_pos",
    "stage_z_pos",
    "stage_roll_pos",
    "stage_pitch_pos",
    "stage_yaw_pos",
    "stage_x_vel",
    "stage_y_vel",
    "stage_z_vel",
    "stage_roll_vel",
    "stage_pitch_vel",
    "stage_yaw_vel",
    "compliance_x_pos",
    "compliance_y_pos",
    "compliance_z_pos",
    "compliance_roll_pos",
    "compliance_pitch_pos",
    "compliance_yaw_pos",
    "compliance_x_vel",
    "compliance_y_vel",
    "compliance_z_vel",
    "compliance_roll_vel",
    "compliance_pitch_vel",
    "compliance_yaw_vel",
    "wrist_force",
    "wrist_torque",
    "act_stage_x_force",
    "act_stage_y_force",
    "act_stage_z_force",
    "connector_frame_pos",
    "connector_frame_quat",
    "connector_tip_pos",
    "socket_frame_pos",
    "socket_frame_quat",
)
