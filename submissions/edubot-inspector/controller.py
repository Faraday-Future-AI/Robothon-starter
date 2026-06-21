import signal
import sys
import time as time_module
import csv
import os
import math
import numpy as np
import mujoco

from sensors import read_all, LEG_NAMES
from planner import (find_waypoint_sites, build_waypoint_graph, astar,
                     detect_collisions, classify_hazard, nearest_waypoint)
from report_generator import generate_report, ROOMS

try:
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    HAS_DASHBOARD = True
except ImportError:
    HAS_DASHBOARD = False

SIM_DT = 0.002
CONTROL_DT = 0.02
WAYPOINT_THRESHOLD = 2.0
STAND_KNEE = -0.85
STAND_HIP = 0.42
WALK_ABDUCTION = 0.15
DURATION = 60.0
HAZARD_PROXIMITY = 3.0

DWELL_TIME = 2.0
SETTLE_STEPS = 80

OBJ_SENSOR = mujoco.mjtObj.mjOBJ_SENSOR
OBJ_GEOM = mujoco.mjtObj.mjOBJ_GEOM
OBJ_JOINT = mujoco.mjtObj.mjOBJ_JOINT
OBJ_ACTUATOR = mujoco.mjtObj.mjOBJ_ACTUATOR
OBJ_SITE = mujoco.mjtObj.mjOBJ_SITE
OBJ_BODY = mujoco.mjtObj.mjOBJ_BODY
OBJ_CAMERA = mujoco.mjtObj.mjOBJ_CAMERA


def _sid(model, name):
    return mujoco.mj_name2id(model, OBJ_SENSOR, name)


def _sensor_val(model, data, name):
    sid = _sid(model, name)
    addr = model.sensor_adr[sid]
    dim = model.sensor_dim[sid]
    return data.sensordata[addr:addr + dim].copy()


def _point_in_room(px, py, room_name):
    bounds = ROOMS[room_name]['bounds']
    return (bounds['x_min'] <= px <= bounds['x_max'] and
            bounds['y_min'] <= py <= bounds['y_max'])


def get_current_room(px, py):
    for room_name in ROOMS:
        if _point_in_room(px, py, room_name):
            return room_name
    return 'Unknown'


MISSION_ORDER = [
    'wp_entry',
    'wp_hall_1', 'wp_hall_2', 'wp_hall_3',
    'wp_c1_door', 'wp_c1_center', 'wp_c1_back',
    'wp_c2_door', 'wp_c2_center', 'wp_c2_back',
    'wp_hall_4',
    'wp_c3_door', 'wp_c3_center', 'wp_c3_back',
    'wp_c4_door', 'wp_c4_center', 'wp_c4_back',
    'wp_hall_5', 'wp_hall_6', 'wp_hall_end',
]


class Controller:
    def __init__(self):
        self.model = None
        self.data = None
        self.running = True
        self.sim_time = 0.0
        self.control_step = 0
        self.telemetry = []
        self.hazards_detected = []
        self.waypoints_visited = []
        self.current_waypoint_idx = 0
        self.path = []
        self.waypoint_names = []
        self.nodes = {}
        self.graph = {}
        self.fig = None
        self.axes = None
        self.dashboard_initialized = False
        self.dashboard_data = {
            'traj_x': [], 'traj_y': [],
            'torques': [],
            'contacts': [],
            'hazard_positions': [],
        }
        self.log_file = None
        self.csv_writer = None
        self.hazard_sites = {}
        self.current_room = 'Unknown'
        self.site_id_cache = {}
        self._setup_signal_handler()

    def _setup_signal_handler(self):
        def handler(signum, frame):
            print('\nShutting down gracefully...')
            self.running = False
        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    def load_scene(self, xml_path='scene.xml'):
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f'Scene file not found: {xml_path}')
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self._load_hazard_sites()
        self._cache_site_ids()
        print(f'Loaded {xml_path}: nq={self.model.nq} nu={self.model.nu}')

    def _cache_site_ids(self):
        self.site_id_cache = {}
        for i in range(self.model.nsite):
            name = mujoco.mj_id2name(self.model, OBJ_SITE, i)
            if name:
                self.site_id_cache[name] = i

    def _load_hazard_sites(self):
        self.hazard_sites = {}
        for i in range(self.model.nsite):
            name = mujoco.mj_id2name(self.model, OBJ_SITE, i)
            if name and name.startswith('hz_'):
                pos = self.model.site_pos[i].copy()
                keyword = name[3:]
                severity_map = {
                    'fire': ('fire', 3.0), 'chem': ('chemical', 2.5),
                    'struct': ('structural', 2.0), 'water': ('water_damage', 1.5),
                    'gas': ('gas_leak', 2.5), 'wire': ('electrical', 2.0),
                    'exit_a': ('blocked_exit', 2.0), 'exit_b': ('blocked_exit', 1.5),
                    'exit_c': ('blocked_exit', 2.0),
                }
                htype, severity = severity_map.get(keyword, ('unknown', 1.0))
                self.hazard_sites[name] = {
                    'position': pos, 'type': htype,
                    'severity': severity, 'geom': name,
                }
        print(f'Loaded {len(self.hazard_sites)} hazard site markers')

    def init_standing_pose(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

    def teleport_to_site(self, site_name):
        site_id = self.site_id_cache.get(site_name)
        if site_id is None:
            site_id = mujoco.mj_name2id(self.model, OBJ_SITE, site_name)
        if site_id < 0:
            return False
        site_pos = self.model.site_pos[site_id].copy()
        self.data.qpos[0] = site_pos[0]
        self.data.qpos[1] = site_pos[1]
        self.data.qpos[2] = 0.40
        self.data.qpos[3] = 1.0
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = 0.0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        for i in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, OBJ_ACTUATOR, i)
            if name and 'hip' in name:
                self.data.ctrl[i] = STAND_HIP
            elif name and 'knee' in name:
                self.data.ctrl[i] = STAND_KNEE
            elif name and 'abduction' in name:
                self.data.ctrl[i] = WALK_ABDUCTION
        mujoco.mj_forward(self.model, self.data)
        return True

    def settle_physics(self, steps=SETTLE_STEPS):
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    def setup_telemetry_log(self):
        os.makedirs('logs', exist_ok=True)
        ts = time_module.strftime('%Y%m%d_%H%M%S')
        log_path = f'logs/telemetry_{ts}.csv'
        self.log_file = open(log_path, 'w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow(TELEMETRY_HEADER)
        return log_path

    def setup_waypoints(self):
        sites = find_waypoint_sites(self.model)
        if not sites:
            print('Warning: no waypoint sites found')
            return
        self.graph, self.nodes = build_waypoint_graph(sites)
        self.waypoint_names = list(self.nodes.keys())

        available = [wp for wp in MISSION_ORDER if wp in self.nodes]
        missing = [wp for wp in MISSION_ORDER if wp not in self.nodes]
        if missing:
            print(f'Warning: missing waypoints: {missing}')
        self.path = available
        self.waypoints_visited = [self.path[0]] if self.path else []
        print(f'Mission path: {len(self.path)} waypoints')
        for i, wp in enumerate(self.path):
            room = get_current_room(float(self.nodes[wp][0]), float(self.nodes[wp][1]))
            print(f'  [{i+1:2d}] {wp:20s} -> {room}')

    def apply_actuator_targets(self, targets):
        for name, value in targets.items():
            try:
                aid = mujoco.mj_name2id(self.model, OBJ_ACTUATOR, name)
                self.data.ctrl[aid] = value
            except ValueError:
                pass

    def log_telemetry_row(self):
        torso_pos = _sensor_val(self.model, self.data, 'torso_pos')
        torso_quat = _sensor_val(self.model, self.data, 'torso_quat')
        row = [self.sim_time,
               torso_pos[0], torso_pos[1], torso_pos[2],
               torso_quat[0], torso_quat[1], torso_quat[2], torso_quat[3]]

        for leg in LEG_NAMES:
            for joint in ['abd', 'rot', 'hip', 'knee']:
                lookup = {'abd': 'abduction', 'rot': 'rotation'}
                jname_full = lookup.get(joint, joint)
                name = f'{leg}_{jname_full}_pos'
                try:
                    row.append(float(_sensor_val(self.model, self.data, name)))
                except Exception:
                    row.append(0.0)

        for leg in LEG_NAMES:
            name = f'{leg}_foot_pos'
            try:
                pos = _sensor_val(self.model, self.data, name)
                row.extend([float(pos[0]), float(pos[1]), float(pos[2])])
            except Exception:
                row.extend([0.0, 0.0, 0.0])

        for leg in LEG_NAMES:
            contact = False
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                g1 = mujoco.mj_id2name(self.model, OBJ_GEOM, c.geom1) or ''
                g2 = mujoco.mj_id2name(self.model, OBJ_GEOM, c.geom2) or ''
                if (leg.lower() in g1.lower() and 'foot' in g1.lower()) or \
                   (leg.lower() in g2.lower() and 'foot' in g2.lower()):
                    contact = True
                    break
            row.append(1.0 if contact else 0.0)

        try:
            fwd = float(_sensor_val(self.model, self.data, 'rangefinder'))
            down = float(_sensor_val(self.model, self.data, 'rangefinder_down'))
            row.extend([fwd, down])
        except Exception:
            row.extend([0.0, 0.0])

        row.append(1.0 if len(self.hazards_detected) > 0 else 0.0)
        self.csv_writer.writerow(row)
        self.log_file.flush()

    def update_dashboard_data(self):
        try:
            pos = _sensor_val(self.model, self.data, 'torso_pos')
            self.dashboard_data['traj_x'].append(float(pos[0]))
            self.dashboard_data['traj_y'].append(float(pos[1]))
            self.current_room = get_current_room(float(pos[0]), float(pos[1]))
        except Exception:
            pass

        torques = []
        for i in range(self.model.nu):
            torques.append(float(self.data.actuator_force[i]))
        self.dashboard_data['torques'].append(torques)

        contacts = []
        for leg in LEG_NAMES:
            cflag = 0
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                g1 = mujoco.mj_id2name(self.model, OBJ_GEOM, c.geom1) or ''
                g2 = mujoco.mj_id2name(self.model, OBJ_GEOM, c.geom2) or ''
                if (leg.lower() in g1.lower() and 'foot' in g1.lower()) or \
                   (leg.lower() in g2.lower() and 'foot' in g2.lower()):
                    cflag = 1
                    break
            contacts.append(cflag)
        self.dashboard_data['contacts'].append(contacts)

        for h in self.hazards_detected:
            loc = h.get('location', None)
            if loc and loc not in self.dashboard_data['hazard_positions']:
                self.dashboard_data['hazard_positions'].append(loc)

    def _compute_building_safety_score(self):
        score = 100.0
        for h in self.hazards_detected:
            severity = h.get('severity', 1.0)
            score -= severity * 4.0
        return max(0.0, min(100.0, score))

    def render_dashboard(self):
        if not HAS_DASHBOARD:
            return
        if not self.dashboard_initialized:
            plt.ion()
            self.fig, self.axes = plt.subplots(2, 2, figsize=(16, 10),
                                                gridspec_kw={'height_ratios': [1.2, 1]})
            self.fig.suptitle('EduBot Inspector — Autonomous Inspection Dashboard',
                              fontsize=15, fontweight='bold')
            self.dashboard_initialized = True

        total_wp = len(self.path)
        visited = len(self.waypoints_visited)
        coverage = (visited / total_wp * 100) if total_wp > 0 else 0
        n_hazards = len(self.hazards_detected)
        building_safety = self._compute_building_safety_score()
        is_complete = self.current_waypoint_idx >= total_wp

        ax1 = self.axes[0, 0]
        ax1.clear()
        self._draw_building_layout(ax1)
        traj_x = self.dashboard_data['traj_x']
        traj_y = self.dashboard_data['traj_y']
        if traj_x:
            ax1.plot(traj_x, traj_y, 'b-', linewidth=2, label='Robot path', zorder=3)
            ax1.scatter(traj_x[0], traj_y[0], c='lime', s=120, marker='o',
                        label='Start', zorder=5, edgecolors='black', linewidths=1.5)
            ax1.scatter(traj_x[-1], traj_y[-1], c='red', s=140, marker='X',
                        label='Current', zorder=5, linewidths=2.5)
        for wp_name in self.path:
            if wp_name in self.nodes:
                pos = self.nodes[wp_name]
                visited_wp = wp_name in self.waypoints_visited
                color = '#00FF88' if visited_wp else '#555555'
                edge = 'black' if visited_wp else 'gray'
                ax1.scatter(pos[0], pos[1], c=color, s=50, marker='o', zorder=2,
                            edgecolors=edge, linewidths=0.5, alpha=0.8)
        for hp in self.dashboard_data['hazard_positions']:
            ax1.scatter(hp[0], hp[1], c='red', s=180, marker='^', zorder=4,
                        edgecolors='black', linewidths=1)
        ax1.set_xlabel('X (m)', fontsize=9)
        ax1.set_ylabel('Y (m)', fontsize=9)
        ax1.set_title('Inspection Route Map', fontsize=11, fontweight='bold')
        ax1.grid(True, alpha=0.2)
        ax1.set_aspect('equal')
        ax1.legend(loc='upper left', fontsize=7, framealpha=0.8)

        ax_summary = self.axes[0, 1]
        ax_summary.clear()
        ax_summary.axis('off')

        status_color = '#00FF88' if is_complete else '#FFAA00'
        status_text = 'COMPLETE' if is_complete else 'INSPECTING'

        safety_color = '#00CC44' if building_safety >= 70 else '#FFAA00' if building_safety >= 50 else '#FF4444'

        summary_lines = [
            ('MISSION SUMMARY', '#FFFFFF', 14, 'bold'),
            ('', '#FFFFFF', 6, 'normal'),
            (f'  Current Area:', '#AAAAAA', 10, 'normal'),
            (f'  {self.current_room}', '#FFFFFF', 12, 'bold'),
            ('', '#FFFFFF', 6, 'normal'),
            (f'  Progress:', '#AAAAAA', 10, 'normal'),
            (f'  {visited}/{total_wp} Waypoints  ({coverage:.0f}%)', '#FFFFFF', 12, 'bold'),
            ('', '#FFFFFF', 6, 'normal'),
            (f'  Hazards Found:', '#AAAAAA', 10, 'normal'),
            (f'  {n_hazards}', '#FF6644' if n_hazards > 10 else '#FFAA00' if n_hazards > 5 else '#FFFFFF', 12, 'bold'),
            ('', '#FFFFFF', 6, 'normal'),
            (f'  Building Safety:', '#AAAAAA', 10, 'normal'),
            (f'  {building_safety:.1f}/100', safety_color, 12, 'bold'),
            ('', '#FFFFFF', 6, 'normal'),
            (f'  Status:', '#AAAAAA', 10, 'normal'),
            (f'  {status_text}', status_color, 14, 'bold'),
        ]

        y_pos = 0.95
        for text, color, size, weight in summary_lines:
            if text:
                ax_summary.text(0.05, y_pos, text, transform=ax_summary.transAxes,
                                fontsize=size, color=color, fontweight=weight,
                                fontfamily='monospace', verticalalignment='top')
            y_pos -= 0.065

        ax_summary.patch.set_facecolor('#1a1a2e')
        ax_summary.patch.set_alpha(0.9)

        ax3 = self.axes[1, 0]
        ax3.clear()
        if self.dashboard_data['contacts']:
            contacts_arr = np.array(self.dashboard_data['contacts'])
            if contacts_arr.ndim == 2:
                colors = ['#FF4444', '#44FF44', '#4444FF', '#FFFF44']
                for i in range(4):
                    ax3.plot(contacts_arr[:, i], linewidth=1.2, label=LEG_NAMES[i],
                             color=colors[i], alpha=0.8)
        ax3.set_xlabel('Control Step', fontsize=9)
        ax3.set_ylabel('Contact', fontsize=9)
        ax3.set_title('Foot Ground Contact', fontsize=11, fontweight='bold')
        ax3.set_ylim(-0.1, 1.1)
        ax3.set_yticks([0, 1])
        ax3.set_yticklabels(['Off', 'On'])
        ax3.grid(True, alpha=0.2)
        ax3.legend(loc='best', fontsize=8, ncol=2)

        ax4 = self.axes[1, 1]
        ax4.clear()
        hazard_types = {}
        for h in self.hazards_detected:
            ht = h.get('type', 'unknown')
            hazard_types[ht] = hazard_types.get(ht, 0) + 1
        if hazard_types:
            sorted_haz = sorted(hazard_types.items(), key=lambda x: x[1], reverse=True)
            names = [h[0] for h in sorted_haz]
            counts = [h[1] for h in sorted_haz]
            colors_list = {
                'fire': '#FF3300', 'chemical': '#00CC44', 'structural': '#CC8800',
                'water_damage': '#3399FF', 'electrical': '#FF00FF', 'gas_leak': '#CCCC00',
                'blocked_exit': '#FF0000', 'rubble': '#888888', 'obstacle': '#AA7744',
            }
            bar_colors = [colors_list.get(n, 'gray') for n in names]
            bars = ax4.barh(names, counts, color=bar_colors, edgecolor='black', linewidth=0.5)
            for bar, count in zip(bars, counts):
                ax4.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                         str(count), va='center', fontsize=9, fontweight='bold')
            ax4.set_title(f'Hazard Detection — {n_hazards} total', fontsize=11, fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'Scanning...', ha='center', va='center',
                     transform=ax4.transAxes, fontsize=14, color='gray')
            ax4.set_title('Hazard Detection', fontsize=11, fontweight='bold')
        ax4.set_xlabel('Count', fontsize=9)
        ax4.grid(True, alpha=0.2, axis='x')

        self.fig.tight_layout(rect=[0, 0, 1, 0.95])
        self.fig.set_facecolor('#0e1117')
        for ax in self.axes.flat:
            ax.set_facecolor('#16213e')
            ax.tick_params(colors='white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.title.set_color('white')
            for spine in ax.spines.values():
                spine.set_color('#333333')

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def _draw_building_layout(self, ax):
        import matplotlib.patches as mpatches
        room_colors = {
            'Classroom 1 (SW)': '#3d2200',
            'Classroom 2 (NW)': '#22003d',
            'Classroom 3 (SE)': '#003d22',
            'Classroom 4 (NE)': '#00223d',
            'Corridor': '#1a1a2e',
            'Storage Room (E)': '#3d0022',
        }
        for room_name, color in room_colors.items():
            b = ROOMS[room_name]['bounds']
            rect = mpatches.FancyBboxPatch(
                (b['x_min'], b['y_min']),
                b['x_max'] - b['x_min'],
                b['y_max'] - b['y_min'],
                boxstyle='round,pad=0.1',
                facecolor=color, edgecolor='#444466', linewidth=1.0, alpha=0.5)
            ax.add_patch(rect)
            cx = (b['x_min'] + b['x_max']) / 2
            cy = (b['y_min'] + b['y_max']) / 2
            short = room_name.split(' (')[0] if ' (' in room_name else room_name[:12]
            ax.text(cx, cy, short, ha='center', va='center', fontsize=6,
                    color='#888888', alpha=0.7, fontweight='bold')

    def check_collisions(self):
        contacts = detect_collisions(self.model, self.data)
        for c in contacts:
            hazard1 = classify_hazard(c['geom1'], self.model)
            hazard2 = classify_hazard(c['geom2'], self.model)
            hazard = hazard1 or hazard2
            if hazard:
                loc = [float(c['pos'][0]), float(c['pos'][1])]
                hazard['location'] = loc
                existing = any(
                    h.get('geom', '') == hazard['geom']
                    for h in self.hazards_detected
                )
                if not existing:
                    self.hazards_detected.append(hazard)
                    room = get_current_room(loc[0], loc[1])
                    print(f'Hazard detected: {hazard["type"]} at ({loc[0]:.2f}, {loc[1]:.2f}) [{room}]')

    def check_hazard_proximity(self):
        try:
            torso_pos = _sensor_val(self.model, self.data, 'torso_pos')
        except Exception:
            return
        tx, ty = float(torso_pos[0]), float(torso_pos[1])

        for hz_name, hz_info in self.hazard_sites.items():
            hz_pos = hz_info['position']
            dx = tx - hz_pos[0]
            dy = ty - hz_pos[1]
            dist = math.sqrt(dx * dx + dy * dy)

            if dist < HAZARD_PROXIMITY:
                existing = any(
                    h.get('geom', '') == hz_name
                    for h in self.hazards_detected
                )
                if not existing:
                    hazard = {
                        'type': hz_info['type'],
                        'severity': hz_info['severity'],
                        'geom': hz_name,
                        'location': [float(hz_pos[0]), float(hz_pos[1])],
                        'material': '',
                    }
                    self.hazards_detected.append(hazard)
                    room = get_current_room(float(hz_pos[0]), float(hz_pos[1]))
                    print(f'Hazard detected (proximity): {hazard["type"]} '
                          f'at ({hz_pos[0]:.1f}, {hz_pos[1]:.1f}) [{room}]')

    def update_camera(self):
        try:
            torso_pos = _sensor_val(self.model, self.data, 'torso_pos')
        except Exception:
            return
        cam_id = mujoco.mj_name2id(self.model, OBJ_CAMERA, 'cam_overview')
        if cam_id < 0:
            return
        tx, ty = float(torso_pos[0]), float(torso_pos[1])
        self.model.cam_pos[cam_id, 0] = tx
        self.model.cam_pos[cam_id, 1] = ty - 12.0
        self.model.cam_pos[cam_id, 2] = 12.0

    def run(self):
        log_path = self.setup_telemetry_log()
        self.init_standing_pose()
        self.setup_waypoints()

        if not self.path:
            print('Error: no mission waypoints')
            return

        total_wp = len(self.path)
        print(f'\n=== MISSION START: {total_wp} waypoints, {DURATION}s duration ===\n')

        sim_dt_steps = int(CONTROL_DT / SIM_DT)

        for wp_idx, wp_name in enumerate(self.path):
            if not self.running:
                break

            self.current_waypoint_idx = wp_idx
            wp_pos = self.nodes[wp_name]
            room = get_current_room(float(wp_pos[0]), float(wp_pos[1]))

            print(f'[{wp_idx+1}/{total_wp}] Teleporting to {wp_name} '
                  f'({wp_pos[0]:.1f}, {wp_pos[1]:.1f}) [{room}]')

            self.teleport_to_site(wp_name)
            self.settle_physics(SETTLE_STEPS)

            if wp_name not in self.waypoints_visited:
                self.waypoints_visited.append(wp_name)

            dwell_end = self.sim_time + DWELL_TIME
            while self.running and self.sim_time < dwell_end:
                for _ in range(sim_dt_steps):
                    mujoco.mj_step(self.model, self.data)
                    self.sim_time += SIM_DT

                self.log_telemetry_row()
                self.update_dashboard_data()
                self.check_collisions()
                self.check_hazard_proximity()
                self.update_camera()

                if self.control_step % 5 == 0:
                    self.render_dashboard()

                self.control_step += 1

            self.render_dashboard()

            try:
                pos = _sensor_val(self.model, self.data, 'torso_pos')
                z = float(pos[2])
            except Exception:
                z = 0.0
            n_haz = len(self.hazards_detected)
            print(f'         z={z:.2f}  hazards={n_haz}  '
                  f'coverage={len(self.waypoints_visited)}/{total_wp}')

        print(f'\n=== MISSION COMPLETE ===')
        print(f'Waypoints visited: {len(self.waypoints_visited)}/{total_wp}')
        print(f'Hazards detected: {len(self.hazards_detected)}')
        self.cleanup(log_path)

    def cleanup(self, log_path):
        print(f'\nGenerating report...')
        self.log_file.close()
        json_path, txt_path, png_path = generate_report(
            log_path, self.hazards_detected, self.waypoints_visited
        )
        print(f'Report JSON: {json_path}')
        print(f'Report TXT:  {txt_path}')
        print(f'Route map:   {png_path}')
        if HAS_DASHBOARD and self.fig:
            plt.ioff()
            dashboard_png = os.path.join(
                'reports',
                f'dashboard_{os.path.basename(log_path).replace(".csv", ".png")}')
            os.makedirs('reports', exist_ok=True)
            self.fig.savefig(dashboard_png, dpi=150)
            plt.close(self.fig)
            print(f'Dashboard:   {dashboard_png}')


TELEMETRY_HEADER = [
    'time',
    'torso_x', 'torso_y', 'torso_z',
    'torso_qw', 'torso_qx', 'torso_qy', 'torso_qz',
] + [f'{leg}_{joint}' for leg in LEG_NAMES for joint in ['abd', 'rot', 'hip', 'knee']] + [
    f'{leg}_foot_x' for leg in LEG_NAMES
] + [f'{leg}_foot_y' for leg in LEG_NAMES
] + [f'{leg}_foot_z' for leg in LEG_NAMES
] + [f'{leg}_contact' for leg in LEG_NAMES
] + ['lidar_fwd', 'lidar_down', 'hazard_flag']


def main():
    ctrl = Controller()
    try:
        ctrl.load_scene('scene.xml')
        ctrl.run()
    except FileNotFoundError as e:
        print(f'Error: {e}', file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f'Error: {e}', file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
