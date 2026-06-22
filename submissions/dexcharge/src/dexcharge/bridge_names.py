from __future__ import annotations


OPEN_LOOP_CONTROLLER = "HandHeldOpenLoopInsertionBaseline"
TACTILE_CONTROLLER = "HandHeldTactileInsertionController"
CONTROLLERS = (OPEN_LOOP_CONTROLLER, TACTILE_CONTROLLER)

NOSE_TOUCH_SENSORS = (
    "nose_touch_left",
    "nose_touch_right",
    "nose_touch_top",
    "nose_touch_bottom",
)

REQUIRED_SOCKET_GEOMS = (
    "socket_left_leadin",
    "socket_right_leadin",
    "socket_top_leadin",
    "socket_bottom_leadin",
    "socket_left_wall",
    "socket_right_wall",
    "socket_top_wall_left",
    "socket_top_wall_key_channel",
    "socket_bottom_wall",
    "socket_anti_rotation_rib",
    "socket_seating_stop_top",
    "socket_seating_stop_bottom",
)

REQUIRED_SOCKET_SITES = (
    "socket_frame",
    "socket_entrance",
    "socket_seat",
)

REQUIRED_CONNECTOR_GEOMS = (
    "connector_handle",
    "connector_shoulder",
    "connector_body",
    "connector_nose",
    "connector_nose_top_chamfer",
    "connector_nose_bottom_chamfer",
    "connector_key_rail",
)

REQUIRED_BRIDGE_SITES = (
    "connector_frame",
    "connector_tip",
    "nose_touch_left_site",
    "nose_touch_right_site",
    "nose_touch_top_site",
    "nose_touch_bottom_site",
) + REQUIRED_SOCKET_SITES
