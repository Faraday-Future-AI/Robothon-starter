import math

import mujoco
import numpy as np

from metrics import SUCCESS_GATE_NAMES


STATE_SEQUENCE = (
    "INIT",
    "SCAN_THERMAL",
    "APPROACH_HOT_CELL",
    "CONTACT_GATED_GRASP",
    "FORCE_LIMITED_LIFT",
    "PLACE_IN_QUARANTINE",
    "OPEN_SERVICE_LATCH",
    "PICK_CONNECTOR",
    "INSERT_CONNECTOR",
    "PRESS_SELF_TEST",
    "REPORT_SUCCESS",
)


def _name_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"Missing MuJoCo name: {name}")
    return object_id


def capture_live_weld(model, data, equality_name):
    equality_id = _name_id(model, mujoco.mjtObj.mjOBJ_EQUALITY, equality_name)
    body1 = model.eq_obj1id[equality_id]
    body2 = model.eq_obj2id[equality_id]
    rotation1 = data.xmat[body1].reshape(3, 3)
    model.eq_data[equality_id, 3:6] = rotation1.T @ (data.xpos[body2] - data.xpos[body1])
    inverse_quaternion = np.empty(4, dtype=float)
    relative_quaternion = np.empty(4, dtype=float)
    mujoco.mju_negQuat(inverse_quaternion, data.xquat[body1])
    mujoco.mju_mulQuat(relative_quaternion, inverse_quaternion, data.xquat[body2])
    model.eq_data[equality_id, 6:10] = relative_quaternion
    data.eq_active[equality_id] = 1
    mujoco.mj_forward(model, data)
    return equality_id


class StateMachine:
    def __init__(
        self,
        model,
        data,
        controller,
        sensors,
        task_config,
        hot_cell_idx,
        on_hot_detected=None,
    ):
        self.model = model
        self.data = data
        self.controller = controller
        self.sensors = sensors
        self.config = task_config
        self.hot_cell_idx = int(hot_cell_idx)
        self.on_hot_detected = on_hot_detected

        self.state = "INIT"
        self.state_start_time = 0.0
        self.sub_step = 0
        self.hold_until = 0.0
        self.scan_cursor = 0
        self.visited_cells = []
        self.detected_cell_idx = -1
        self.success_gates = {name: False for name in SUCCESS_GATE_NAMES}
        self.gate_evidence = {name: {"measured": False} for name in SUCCESS_GATE_NAMES}
        self.failed = False
        self.fail_reason = ""
        self.last_event = "READY"
        self.max_grip_force_n = 0.0
        self.settle_frames = 0
        self.active_weld_id = -1
        self.latch_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_latch")

    @property
    def gates_passed(self):
        return sum(self.success_gates.values())

    @property
    def workflow_step(self):
        mapping = {
            "SCAN_THERMAL": 1,
            "APPROACH_HOT_CELL": 2,
            "CONTACT_GATED_GRASP": 3,
            "FORCE_LIMITED_LIFT": 4,
            "PLACE_IN_QUARANTINE": 5,
            "OPEN_SERVICE_LATCH": 6,
            "PICK_CONNECTOR": 7,
            "INSERT_CONNECTOR": 7,
            "PRESS_SELF_TEST": 8,
            "REPORT_SUCCESS": 8,
            "ABORT": max(1, self.gates_passed + 1),
        }
        return mapping.get(self.state, 0)

    def transition(self, new_state, current_time, event=""):
        print(f"[{current_time:6.2f}s] {self.state} -> {new_state}")
        self.state = new_state
        self.state_start_time = float(current_time)
        self.sub_step = 0
        self.settle_frames = 0
        if event:
            self.last_event = event

    def abort(self, current_time, reason):
        self.failed = True
        self.fail_reason = reason
        contacts = set()
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geom1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
            geom2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
            contacts.add(f"{geom1 or contact.geom1}<->{geom2 or contact.geom2}")
        if contacts:
            print("Active contacts at abort: " + ", ".join(sorted(contacts)))
        print(
            "Controller at abort: "
            f"qpos={self.controller.get_pos().round(5).tolist()} "
            f"target={self.controller.target_pos.round(5).tolist()} "
            f"qvel={self.controller.get_velocity().round(5).tolist()}"
        )
        self.transition("ABORT", current_time, "ABORT")

    def _move_tip(self, xyz, duration, current_time):
        self.controller.move_tip_to(xyz, duration, current_time, self.config["z_offset"])

    def _hot_position(self):
        return self.sensors.cell_position(self.hot_cell_idx)

    def _pass_gate(self, name, evidence, event="PASS"):
        evidence = dict(evidence)
        evidence["measured"] = True
        self.gate_evidence[name] = evidence
        self.success_gates[name] = True
        self.last_event = event

    def _release_weld(self):
        if self.active_weld_id >= 0:
            payload_body = self.model.eq_obj2id[self.active_weld_id]
            payload_joint = self.model.body_jntadr[payload_body]
            dof_address = self.model.jnt_dofadr[payload_joint]
            qpos_address = self.model.jnt_qposadr[payload_joint]
            self.data.eq_active[self.active_weld_id] = 0
            mujoco.mj_forward(self.model, self.data)
            self.active_weld_id = -1

    def _state_timed_out(self, current_time):
        if self.state in ("REPORT_SUCCESS", "ABORT"):
            return False
        return current_time - self.state_start_time > self.config["state_timeout_s"]

    def update(self, current_time):
        current_time = float(current_time)
        if self.state in ("CONTACT_GATED_GRASP", "FORCE_LIMITED_LIFT"):
            self.max_grip_force_n = max(self.max_grip_force_n, self.sensors.grip_force())
        if self._state_timed_out(current_time):
            self.abort(current_time, f"{self.state} predicate timeout")

        if self.state == "INIT":
            self._update_init(current_time)
        elif self.state == "SCAN_THERMAL":
            self._update_scan(current_time)
        elif self.state == "APPROACH_HOT_CELL":
            self._update_approach(current_time)
        elif self.state == "CONTACT_GATED_GRASP":
            self._update_grasp(current_time)
        elif self.state == "FORCE_LIMITED_LIFT":
            self._update_lift(current_time)
        elif self.state == "PLACE_IN_QUARANTINE":
            self._update_quarantine(current_time)
        elif self.state == "OPEN_SERVICE_LATCH":
            self._update_latch(current_time)
        elif self.state == "PICK_CONNECTOR":
            self._update_pick_connector(current_time)
        elif self.state == "INSERT_CONNECTOR":
            self._update_insert_connector(current_time)
        elif self.state == "PRESS_SELF_TEST":
            self._update_button(current_time)

        if self.state == "REPORT_SUCCESS":
            done = current_time - self.state_start_time >= self.config["final_hold_s"]
            return done, bool(done and all(self.success_gates.values()))
        if self.state == "ABORT":
            return True, False
        return False, False

    def _update_init(self, current_time):
        if self.sub_step == 0:
            self.controller.set_gripper(self.controller.config["gripper_open"])
            self._move_tip(self.config["home_tip"], 1.0, current_time)
            self.sub_step = 1
        elif self.controller.is_done(current_time):
            self.transition("SCAN_THERMAL", current_time, "SCAN")

    def _update_scan(self, current_time):
        order = self.config["scan_order"]
        if self.sub_step == 0 and self.scan_cursor < len(order):
            index = order[self.scan_cursor]
            position = self.sensors.cell_position(index)
            self._move_tip([position[0], position[1], 0.18], 0.65, current_time)
            self.sub_step = 1
        elif self.sub_step == 1 and self.controller.is_done(current_time):
            expected_index = order[self.scan_cursor]
            index, temperature = self.sensors.thermal_reading(self.config["scan_xy_tolerance_m"])
            if index != expected_index:
                self.abort(current_time, f"thermal probe missed cell {expected_index}")
                return
            self.visited_cells.append(index)
            if temperature > self.config["hot_threshold_norm"] and self.detected_cell_idx < 0:
                self.detected_cell_idx = index
            self.scan_cursor += 1
            if self.scan_cursor < len(order):
                self.sub_step = 0
            else:
                evidence = {
                    "visited_count": len(set(self.visited_cells)),
                    "visited_cells": list(self.visited_cells),
                    "detected_cell_idx": self.detected_cell_idx,
                    "hot_cell_idx": self.hot_cell_idx,
                    "hot_temp_norm": float(self.sensors.temperatures_norm[self.hot_cell_idx]),
                }
                if evidence["visited_count"] != 6 or self.detected_cell_idx != self.hot_cell_idx:
                    self.abort(current_time, "thermal scan did not identify the seeded hot cell")
                    return
                self._pass_gate("thermal_scan_correct", evidence, "DETECTED")
                if self.on_hot_detected:
                    self.on_hot_detected(self.hot_cell_idx)
                self.hold_until = current_time + 0.8
                self.sub_step = 2
        elif self.sub_step == 2 and current_time >= self.hold_until:
            self.transition("APPROACH_HOT_CELL", current_time, "APPROACH")

    def _update_approach(self, current_time):
        target = self._hot_position()
        desired = np.array([target[0], target[1], 0.07])
        if self.sub_step == 0:
            # Stage 1: open wide and hover directly ABOVE the cell so the fingers are
            # centred and clear before any vertical descent (prevents clipping the cell).
            self.controller.set_gripper(self.controller.config["gripper_release_open"])
            self._move_tip([target[0], target[1], 0.14], 0.9, current_time)
            self.sub_step = 1
        elif self.sub_step == 1 and self.controller.is_done(current_time):
            # Stage 2: straight vertical descent onto the cell with the wide gripper.
            self._move_tip([target[0], target[1], 0.07], 0.8, current_time)
            self.sub_step = 2
        elif self.sub_step == 2 and self.controller.is_done(current_time):
            tip = self.controller.get_tip_pos()
            xy_error = float(np.linalg.norm(tip[:2] - desired[:2]))
            z_error = float(abs(tip[2] - desired[2]))
            if xy_error < self.config["approach_xy_tolerance_m"] and z_error < self.config["approach_z_tolerance_m"]:
                self._pass_gate(
                    "approach_hot_cell",
                    {"xy_error_m": xy_error, "z_error_m": z_error, "tip_xyz": tip.tolist()},
                )
                self.transition("CONTACT_GATED_GRASP", current_time, "CLOSE")

    def _update_grasp(self, current_time):
        if self.sub_step == 0:
            self.max_grip_force_n = 0.0
            self.controller.set_gripper(self.controller.config["cell_grip"])
            self.sub_step = 1
        elif self.sub_step == 1:
            left, right = self.sensors.touch_forces()
            threshold = self.config["dual_touch_threshold_n"]
            if left > threshold and right > threshold:
                current_gap = float(np.min(self.controller.get_gripper_qpos()))
                self.controller.set_gripper(max(self.controller.config["cell_grip"], current_gap - 0.0004))
                self.active_weld_id = capture_live_weld(
                    self.model, self.data, f"weld_cell_{self.hot_cell_idx}"
                )
                self._pass_gate(
                    "contact_gated_grasp",
                    {
                        "left_touch_n": float(left),
                        "right_touch_n": float(right),
                        "weld_active": bool(self.data.eq_active[self.active_weld_id]),
                        "assist": "live-relative-pose weld",
                    },
                    "CONTACT",
                )
                self.hold_until = current_time + 0.25
                self.sub_step = 2
        elif self.sub_step == 2 and current_time >= self.hold_until:
            self.transition("FORCE_LIMITED_LIFT", current_time, "LIFT")

    def _update_lift(self, current_time):
        if self.max_grip_force_n > self.config["force_limit_n"]:
            self.abort(current_time, f"grip force {self.max_grip_force_n:.3f} N exceeded limit")
            return
        if self.sub_step == 0:
            target = self._hot_position()
            self._move_tip([target[0], target[1], self.config["transit_height"]], 1.25, current_time)
            self.sub_step = 1
        elif self.sub_step == 1:
            cell_height = float(self._hot_position()[2])
            if self.controller.is_done(current_time) and cell_height > self.config["lift_height_threshold_m"]:
                self._pass_gate(
                    "force_limited_lift",
                    {
                        "cell_height_m": cell_height,
                        "max_grip_force_n": float(self.max_grip_force_n),
                        "force_limit_n": self.config["force_limit_n"],
                    },
                )
                self.transition("PLACE_IN_QUARANTINE", current_time, "TRANSFER")

    def _update_quarantine(self, current_time):
        station = self.config["stations"]["quarantine"]
        grip_y = station[1]
        if self.sub_step == 0:
            self._move_tip([station[0], grip_y, self.config["transit_height"]], 1.5, current_time)
            self.sub_step = 1
        elif self.sub_step == 1 and self.controller.is_done(current_time):
            self._move_tip(
                [station[0], grip_y, self.config["quarantine_release_tip_z"]],
                1.0,
                current_time,
            )
            self.sub_step = 2
        elif self.sub_step == 2 and self.controller.is_done(current_time):
            self.controller.set_gripper(self.controller.config["gripper_release_open"])
            self.hold_until = current_time + 0.25
            self.sub_step = 3
        elif self.sub_step == 3 and current_time >= self.hold_until:
            self._release_weld()
            self.hold_until = current_time + 0.25
            self.sub_step = 4
        elif self.sub_step == 4 and current_time >= self.hold_until:
            cell = self._hot_position()
            half_x, half_y = self.config["quarantine_half_extents_m"]
            inside = (
                abs(cell[0] - station[0]) < half_x
                and abs(cell[1] - station[1]) < half_y
                and 0.02 < cell[2] < 0.13
            )
            speed = self.sensors.cell_speed(self.hot_cell_idx)
            self.settle_frames = self.settle_frames + 1 if inside and speed < self.config["settled_speed_m_s"] else 0
            if self.settle_frames >= 20:
                self._pass_gate(
                    "quarantine_placement",
                    {"inside": True, "speed_m_s": speed, "cell_xyz": cell.tolist()},
                    "QUARANTINED",
                )
                self.transition("OPEN_SERVICE_LATCH", current_time, "LATCH")

    def _update_latch(self, current_time):
        station = self.config["stations"]["service_latch"]
        grip_y = station[1] - 0.065
        hold = self.config.get("latch_hold_rad", 1.25)
        angle = self.sensors.latch_angle()
        if angle > self.config["latch_open_threshold_rad"]:
            # Keep the powered assist engaged so the door stays visibly open for the
            # remainder of the demo, then verify the gate from the measured angle.
            if self.latch_act_id >= 0:
                self.data.ctrl[self.latch_act_id] = hold
            self._pass_gate(
                "service_latch_opened",
                {"latch_angle_rad": angle, "interaction": "gantry-engaged; powered hinge assist"},
                "LATCH OPEN",
            )
            self.transition("PICK_CONNECTOR", current_time, "CONNECTOR")
            return
        if self.sub_step == 0:
            # Bring the push nub across to the latch panel at panel mid-height so the
            # engagement reads as physical contact on camera. Keep the gripper at its
            # neutral open width (the nub does the pushing) so the empty fingers never
            # slam shut and self-collide.
            self.controller.set_gripper(self.controller.config["gripper_open"])
            self._move_tip([0.20, grip_y, 0.13], 1.3, current_time)
            self.sub_step = 1
        elif self.sub_step == 1 and self.controller.is_done(current_time):
            # Nub has reached the latch: tap the panel (light contact, no jam) and
            # engage the powered hinge assist. The door swings clear of the nub in +x;
            # the gate fires from the measured angle (checked above), not from a timer.
            if self.latch_act_id >= 0:
                self.data.ctrl[self.latch_act_id] = hold
            self._move_tip([0.25, grip_y, 0.13], 0.8, current_time)
            self.sub_step = 2

    def _update_pick_connector(self, current_time):
        connector = self.sensors.connector_position()
        if self.sub_step == 0:
            self.controller.set_gripper(self.controller.config["gripper_open"])
            self._move_tip([connector[0], connector[1], 0.18], 1.3, current_time)
            self.sub_step = 1
        elif self.sub_step == 1 and self.controller.is_done(current_time):
            connector = self.sensors.connector_position()
            self._move_tip([connector[0], connector[1], 0.055], 0.8, current_time)
            self.sub_step = 2
        elif self.sub_step == 2 and self.controller.is_done(current_time):
            self.controller.set_gripper(self.controller.config["connector_grip"])
            self.sub_step = 3
        elif self.sub_step == 3:
            left, right = self.sensors.touch_forces()
            if left > self.config["dual_touch_threshold_n"] and right > self.config["dual_touch_threshold_n"]:
                current_gap = float(np.min(self.controller.get_gripper_qpos()))
                self.controller.set_gripper(max(self.controller.config["connector_grip"], current_gap - 0.0003))
                self.active_weld_id = capture_live_weld(self.model, self.data, "weld_connector")
                self.hold_until = current_time + 0.2
                self.sub_step = 4
                self.last_event = "CONTACT"
        elif self.sub_step == 4 and current_time >= self.hold_until:
            connector = self.sensors.connector_position()
            self._move_tip([connector[0], connector[1], self.config["transit_height"]], 1.2, current_time)
            self.sub_step = 5
        elif self.sub_step == 5 and self.controller.is_done(current_time):
            self.transition("INSERT_CONNECTOR", current_time, "INSERT")

    def _update_insert_connector(self, current_time):
        station = self.config["stations"]["connector_slot"]
        release_z = self.config.get("connector_release_tip_z", 0.092)
        if self.sub_step == 0:
            self._move_tip([station[0], station[1], 0.21], 1.5, current_time)
            self.sub_step = 1
        elif self.sub_step == 1 and self.controller.is_done(current_time):
            # Lower to a release height just above the seat (do not drive the gripped
            # connector into the slot floor, which would stall the position move).
            self._move_tip([station[0], station[1], release_z], 0.9, current_time)
            self.sub_step = 2
        elif self.sub_step == 2 and self.controller.is_done(current_time):
            self.controller.set_gripper(self.controller.config["gripper_release_open"])
            self.hold_until = current_time + 0.2
            self.sub_step = 3
        elif self.sub_step == 3 and current_time >= self.hold_until:
            self._release_weld()
            self.hold_until = current_time + 0.25
            self.sub_step = 4
        elif self.sub_step == 4 and current_time >= self.hold_until:
            connector = self.sensors.connector_position()
            xy_error = float(np.linalg.norm(connector[:2] - np.asarray(station[:2])))
            z_error = float(abs(connector[2] - station[2]))
            speed = self.sensors.connector_speed()
            seated = (
                xy_error < self.config["connector_xy_tolerance_m"]
                and z_error < self.config["connector_z_tolerance_m"]
                and speed < self.config["settled_speed_m_s"]
            )
            self.settle_frames = self.settle_frames + 1 if seated else 0
            if self.settle_frames >= 20:
                self._pass_gate(
                    "replacement_connector_inserted",
                    {
                        "seat_xy_error_m": xy_error,
                        "seat_z_error_m": z_error,
                        "speed_m_s": speed,
                        "connector_xyz": connector.tolist(),
                    },
                    "SEATED",
                )
                self.transition("PRESS_SELF_TEST", current_time, "SELF-TEST")

    def _update_button(self, current_time):
        station = self.config["stations"]["self_test_button"]
        grip_y = station[1] - 0.065
        if self.sub_step == 0:
            self._move_tip([station[0], grip_y, 0.14], 1.2, current_time)
            self.sub_step = 1
        elif self.sub_step == 1 and self.controller.is_done(current_time):
            self._move_tip([station[0], grip_y, 0.045], 0.8, current_time)
            self.sub_step = 2
        elif self.sub_step == 2:
            depth = self.sensors.button_depth()
            touch = self.sensors.button_touch()
            if depth >= self.config["button_depth_threshold_m"] or touch > self.config["button_touch_threshold_n"]:
                self._pass_gate(
                    "self_test_pressed",
                    {"button_depth_m": depth, "button_touch_n": touch, "interaction": "physical nub press"},
                    "SELF-TEST PASS",
                )
                self.transition("REPORT_SUCCESS", current_time, "TASK SUCCESS")
