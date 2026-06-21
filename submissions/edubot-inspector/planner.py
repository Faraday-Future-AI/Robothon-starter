import heapq
import math
import numpy as np
import mujoco

OBJ_SITE = mujoco.mjtObj.mjOBJ_SITE
OBJ_GEOM = mujoco.mjtObj.mjOBJ_GEOM
OBJ_MATERIAL = mujoco.mjtObj.mjOBJ_MATERIAL

MAX_EDGE_DIST = 5.0
HAZARD_WEIGHT_MULTIPLIER = 3.0
REROUTE_COOLDOWN = 2.0
COLLISION_CLEARANCE = 0.6

HAZARD_MATERIALS = {
    'hazard_fire': ('fire', 3.0),
    'hazard_chem': ('chemical', 2.5),
    'hazard_chem_blue': ('chemical', 2.0),
    'hazard_struct': ('structural', 2.0),
    'hazard_water': ('water_damage', 1.5),
    'hazard_stripe': ('warning', 0.5),
    'debris_concrete': ('rubble', 1.0),
    'debris_brick': ('rubble', 0.8),
}

HAZARD_SITE_KEYWORDS = {
    'hz_fire': 'fire',
    'hz_chem': 'chemical',
    'hz_struct': 'structural',
    'hz_water': 'water_damage',
    'hz_gas': 'gas_leak',
    'hz_wire': 'electrical',
    'hz_exit_a': 'blocked_exit',
    'hz_exit_b': 'blocked_exit',
    'hz_exit_c': 'blocked_exit',
}

HAZARD_RADIUS = 1.5


class Planner:
    def __init__(self):
        self.graph = {}
        self.nodes = {}
        self.path = []
        self.waypoint_names = []
        self.hazard_zones = []
        self.blocked_exits = set()
        self.current_waypoint_idx = 0
        self.waypoints_visited = []
        self.hazards_detected = []
        self.last_reroute_time = 0.0
        self.reroute_count = 0
        self.blocked_edges = set()

    def build_from_model(self, model):
        sites = self._extract_waypoint_sites(model)
        if not sites:
            print('Planner: no waypoint sites found')
            return
        self.hazard_zones = self._extract_hazard_sites(model)
        self.blocked_exits = self._find_blocked_exits(model)
        self.waypoint_names = [name for name, _ in sites]
        self.nodes = {name: pos for name, pos in sites}
        self.graph = self._build_weighted_graph(self.nodes, self.hazard_zones)
        self._mark_blocked_edges(model)
        print(f'Planner: {len(self.nodes)} waypoints, {len(self.hazard_zones)} hazard zones, '
              f'{len(self.blocked_exits)} blocked exits')
        for name, (htype, severity, _) in self.hazard_zones.items():
            print(f'  hazard: {name} ({htype}, severity={severity})')

    def plan_path(self, start_name, goal_name):
        path = astar(self.graph, start_name, goal_name, self.nodes,
                     blocked=self.blocked_edges, hazard_zones=self.hazard_zones)
        if path:
            self.path = path
            self.current_waypoint_idx = 0
            self.waypoints_visited = [path[0]] if path else []
            print(f'Planner: path planned {" -> ".join(path)}')
        else:
            print(f'Planner: no path from {start_name} to {goal_name}, using direct sequence')
            self.path = list(self.waypoint_names)
            self.current_waypoint_idx = 0
            self.waypoints_visited = [self.path[0]] if self.path else []
        return path

    def update(self, torso_pos, sim_time, model, data):
        if not self.path or self.current_waypoint_idx >= len(self.path):
            return None

        target_name = self.path[self.current_waypoint_idx]
        target_pos = self.nodes.get(target_name)
        if target_pos is None:
            return None

        dx = target_pos[0] - torso_pos[0]
        dy = target_pos[1] - torso_pos[1]
        dist = math.sqrt(dx * dx + dy * dy)

        if dist < 1.5:
            self.current_waypoint_idx += 1
            if self.current_waypoint_idx < len(self.path):
                wp = self.path[self.current_waypoint_idx]
                if wp not in self.waypoints_visited:
                    self.waypoints_visited.append(wp)
                print(f'Planner: reached waypoint {self.current_waypoint_idx}/{len(self.path)}: {wp}')
            return {'event': 'waypoint_reached', 'dist_to_target': 0.0}

        collision = self._check_hazard_collision(torso_pos, data, model)
        if collision:
            should_reroute = (sim_time - self.last_reroute_time) > REROUTE_COOLDOWN
            if should_reroute:
                self._handle_hazard_collision(collision, torso_pos, sim_time, model)

        obstacle = self._check_obstacle_collision(torso_pos, data, model)
        if obstacle:
            should_reroute = (sim_time - self.last_reroute_time) > REROUTE_COOLDOWN
            if should_reroute:
                self._handle_obstacle_collision(obstacle, torso_pos, sim_time, model)

        return {'event': 'navigating', 'dist_to_target': dist,
                'target': target_name, 'target_pos': target_pos.tolist()}

    def get_current_target(self):
        if not self.path or self.current_waypoint_idx >= len(self.path):
            return None
        name = self.path[self.current_waypoint_idx]
        pos = self.nodes.get(name)
        return {'name': name, 'pos': pos} if pos is not None else None

    def get_heading_angle(self, torso_pos):
        target = self.get_current_target()
        if target is None:
            return 0.0
        dx = target['pos'][0] - torso_pos[0]
        dy = target['pos'][1] - torso_pos[1]
        return math.atan2(dy, dx)

    def _extract_waypoint_sites(self, model):
        sites = []
        for i in range(model.nsite):
            name = mujoco.mj_id2name(model, OBJ_SITE, i)
            if name and name.startswith('wp_'):
                pos = model.site_pos[i].copy()
                sites.append((name, pos))
        sites.sort(key=lambda s: s[0])
        return sites

    def _extract_hazard_sites(self, model):
        hazards = {}
        for i in range(model.nsite):
            name = mujoco.mj_id2name(model, OBJ_SITE, i)
            if name and name.startswith('hz_'):
                pos = model.site_pos[i].copy()
                keyword = HAZARD_SITE_KEYWORDS.get(name, 'unknown')
                severity = 1.0
                for mat_prefix, (htype, sev) in HAZARD_MATERIALS.items():
                    if keyword == htype:
                        severity = sev
                        break
                hazards[name] = (keyword, severity, pos)
        return hazards

    def _find_blocked_exits(self, model):
        blocked = set()
        for i in range(model.nsite):
            name = mujoco.mj_id2name(model, OBJ_SITE, i)
            if name and name.startswith('hz_exit'):
                blocked.add(name)
        return blocked

    def _build_weighted_graph(self, nodes, hazard_zones):
        graph = {name: {} for name in nodes}
        names = list(nodes.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ni, nj = names[i], names[j]
                dist = float(np.linalg.norm(nodes[ni] - nodes[nj]))
                if dist <= MAX_EDGE_DIST:
                    weight = self._compute_edge_weight(nodes[ni], nodes[nj], dist, hazard_zones)
                    graph[ni][nj] = weight
                    graph[nj][ni] = weight
        return graph

    def _compute_edge_weight(self, pos_a, pos_b, base_dist, hazard_zones):
        weight = base_dist
        midpoint = (pos_a + pos_b) / 2.0
        for hz_name, (htype, severity, hz_pos) in hazard_zones.items():
            dist_to_edge = float(np.linalg.norm(midpoint - hz_pos[:3]))
            if dist_to_edge < HAZARD_RADIUS:
                weight *= (1.0 + severity * HAZARD_WEIGHT_MULTIPLIER)
            elif dist_to_edge < HAZARD_RADIUS * 2.0:
                weight *= (1.0 + severity * 0.5)
        return weight

    def _mark_blocked_edges(self, model):
        self.blocked_edges = set()
        exit_positions = []
        for hz_name in self.blocked_exits:
            if hz_name in self.hazard_zones:
                _, _, pos = self.hazard_zones[hz_name]
                exit_positions.append(pos[:2])
        for node_a in self.graph:
            for node_b in self.graph[node_a]:
                if (node_a, node_b) in self.blocked_edges:
                    continue
                pos_a = self.nodes[node_a][:2]
                pos_b = self.nodes[node_b][:2]
                midpoint = (pos_a + pos_b) / 2.0
                for exit_pos in exit_positions:
                    dist = float(np.linalg.norm(midpoint - exit_pos))
                    if dist < 1.5:
                        self.blocked_edges.add((node_a, node_b))
                        self.blocked_edges.add((node_b, node_a))
                        break

    def _check_hazard_collision(self, torso_pos, data, model):
        for i in range(data.ncon):
            c = data.contact[i]
            g1 = mujoco.mj_id2name(model, OBJ_GEOM, c.geom1) or ''
            g2 = mujoco.mj_id2name(model, OBJ_GEOM, c.geom2) or ''
            is_foot = ('foot' in g1.lower() or 'foot' in g2.lower())
            is_ground = ('ground' in g1.lower() or 'ground' in g2.lower())
            if is_foot and is_ground:
                continue
            hazard = classify_hazard(g1, model) or classify_hazard(g2, model)
            if hazard:
                contact_pos = c.pos.copy()
                dist_to_torso = float(np.linalg.norm(contact_pos - torso_pos))
                if dist_to_torso < COLLISION_CLEARANCE:
                    return {'hazard': hazard, 'pos': contact_pos, 'geom1': g1, 'geom2': g2}
        return None

    def _check_obstacle_collision(self, torso_pos, data, model):
        for i in range(data.ncon):
            c = data.contact[i]
            g1 = mujoco.mj_id2name(model, OBJ_GEOM, c.geom1) or ''
            g2 = mujoco.mj_id2name(model, OBJ_GEOM, c.geom2) or ''
            is_foot = ('foot' in g1.lower() or 'foot' in g2.lower())
            is_ground = ('ground' in g1.lower() or 'ground' in g2.lower())
            if is_foot or is_ground:
                continue
            hazard = classify_hazard(g1, model) or classify_hazard(g2, model)
            if hazard:
                continue
            contact_pos = c.pos.copy()
            dist_to_torso = float(np.linalg.norm(contact_pos - torso_pos))
            if dist_to_torso < COLLISION_CLEARANCE:
                return {'geom1': g1, 'geom2': g2, 'pos': contact_pos}
        return None

    def _handle_hazard_collision(self, collision, torso_pos, sim_time, model):
        hazard = collision['hazard']
        geom_name = hazard.get('geom', '')
        existing = any(h.get('geom', '') == geom_name for h in self.hazards_detected)
        if not existing:
            loc = [float(collision['pos'][0]), float(collision['pos'][1])]
            hazard['location'] = loc
            self.hazards_detected.append(hazard)
            print(f'Planner: hazard detected - {hazard["type"]} at ({loc[0]:.2f}, {loc[1]:.2f})')

        nearest = self._find_nearest_safe_waypoint(torso_pos, hazard)
        if nearest and nearest != self.path[self.current_waypoint_idx]:
            self._reroute_from(nearest, sim_time)

    def _handle_obstacle_collision(self, obstacle, torso_pos, sim_time, model):
        g1, g2 = obstacle['geom1'], obstacle['geom2']
        edge_key = tuple(sorted([g1, g2]))
        self.blocked_edges.add(edge_key)
        self.blocked_edges.add((g2, g1))
        nearest = self._find_nearest_waypoint_to_pos(torso_pos)
        if nearest:
            self._reroute_from(nearest, sim_time)

    def _find_nearest_safe_waypoint(self, torso_pos, hazard):
        hazard_pos = np.array(hazard.get('location', [0, 0]))
        best = None
        best_dist = float('inf')
        for name, pos in self.nodes.items():
            dist_to_hazard = float(np.linalg.norm(pos[:2] - hazard_pos))
            if dist_to_hazard < HAZARD_RADIUS:
                continue
            dist_to_torso = float(np.linalg.norm(pos[:2] - torso_pos[:2]))
            if dist_to_torso < best_dist:
                best_dist = dist_to_torso
                best = name
        return best

    def _find_nearest_waypoint_to_pos(self, pos):
        best = None
        best_dist = float('inf')
        for name, node_pos in self.nodes.items():
            dist = float(np.linalg.norm(pos[:2] - node_pos[:2]))
            if dist < best_dist:
                best_dist = dist
                best = name
        return best

    def _reroute_from(self, start_name, sim_time):
        if not self.path or self.current_waypoint_idx >= len(self.path):
            return
        goal_name = self.path[-1]
        new_path = astar(self.graph, start_name, goal_name, self.nodes,
                         blocked=self.blocked_edges, hazard_zones=self.hazard_zones)
        if new_path:
            self.path = new_path
            self.current_waypoint_idx = 0
            self.last_reroute_time = sim_time
            self.reroute_count += 1
            print(f'Planner: reroute #{self.reroute_count} from {start_name} -> {" -> ".join(new_path)}')
        else:
            print(f'Planner: reroute failed, no path from {start_name}')


def find_waypoint_sites(model):
    sites = []
    for i in range(model.nsite):
        name = mujoco.mj_id2name(model, OBJ_SITE, i)
        if name and name.startswith('wp_'):
            pos = model.site_pos[i].copy()
            sites.append((name, pos))
    sites.sort(key=lambda s: s[0])
    return sites


def build_waypoint_graph(sites):
    nodes = {name: pos for name, pos in sites}
    graph = {name: {} for name in nodes}
    names = list(nodes.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ni, nj = names[i], names[j]
            dist = float(np.linalg.norm(nodes[ni] - nodes[nj]))
            if dist <= MAX_EDGE_DIST:
                graph[ni][nj] = dist
                graph[nj][ni] = dist
    return graph, nodes


def astar(graph, start, goal, nodes=None, blocked=None, hazard_zones=None):
    if start not in graph or goal not in graph:
        return None
    if start == goal:
        return [start]

    blocked = blocked or set()
    open_set = [(0.0, start)]
    came_from = {}
    g_score = {start: 0.0}
    f_score = {start: _heuristic(start, goal, nodes)}
    visited = set()

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        if current in visited:
            continue
        visited.add(current)

        for neighbor, cost in graph.get(current, {}).items():
            if (current, neighbor) in blocked:
                continue
            if neighbor in visited:
                continue

            edge_penalty = _edge_hazard_penalty(current, neighbor, nodes, hazard_zones)
            weighted_cost = cost * edge_penalty
            tentative = g_score[current] + weighted_cost

            if tentative < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                f_score[neighbor] = tentative + _heuristic(neighbor, goal, nodes)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return None


def _heuristic(a, b, nodes):
    if nodes is None:
        return 0.0
    return float(np.linalg.norm(nodes[a] - nodes[b]))


def _edge_hazard_penalty(node_a, node_b, nodes, hazard_zones):
    if not hazard_zones or nodes is None:
        return 1.0
    pos_a = nodes[node_a]
    pos_b = nodes[node_b]
    midpoint = (pos_a + pos_b) / 2.0
    max_penalty = 1.0
    for hz_name, (htype, severity, hz_pos) in hazard_zones.items():
        dist = float(np.linalg.norm(midpoint[:2] - hz_pos[:2]))
        if dist < HAZARD_RADIUS:
            penalty = 1.0 + severity * HAZARD_WEIGHT_MULTIPLIER
            max_penalty = max(max_penalty, penalty)
        elif dist < HAZARD_RADIUS * 2.0:
            penalty = 1.0 + severity * 0.5
            max_penalty = max(max_penalty, penalty)
    return max_penalty


def detect_collisions(model, data):
    contacts = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1 = mujoco.mj_id2name(model, OBJ_GEOM, c.geom1) or ''
        g2 = mujoco.mj_id2name(model, OBJ_GEOM, c.geom2) or ''
        is_foot = ('foot' in g1.lower() or 'foot' in g2.lower())
        is_ground = ('ground' in g1.lower() or 'ground' in g2.lower())
        if is_foot and is_ground:
            continue
        if is_foot:
            continue
        contacts.append({
            'geom1': g1, 'geom2': g2,
            'pos': c.pos.copy(),
            'dist': c.dist,
        })
    return contacts


def classify_hazard(geom_name, model):
    if not geom_name:
        return None

    geom_id = mujoco.mj_name2id(model, OBJ_GEOM, geom_name)
    if geom_id < 0:
        return None

    lower = geom_name.lower()
    keyword_map = {
        'exit_a': ('blocked_exit', 2.0),
        'exit_b': ('blocked_exit', 1.5),
        'exit_c': ('blocked_exit', 2.0),
        'fire': ('fire', 3.0),
        'flame': ('fire', 3.0),
        'smoke': ('fire', 2.0),
        'chem': ('chemical', 2.5),
        'chemical': ('chemical', 2.5),
        'toxic': ('chemical', 2.5),
        'puddle': ('water_damage', 1.5),
        'water': ('water_damage', 1.5),
        'struct': ('structural', 2.0),
        'structural': ('structural', 2.0),
        'beam': ('structural', 2.0),
        'crack': ('structural', 1.5),
        'fallen': ('structural', 1.5),
        'collapsed': ('structural', 1.5),
        'gas': ('gas_leak', 2.5),
        'valve': ('gas_leak', 2.0),
        'wire': ('electrical', 2.0),
        'spark': ('electrical', 2.5),
        'electric': ('electrical', 2.5),
        'exit': ('blocked_exit', 1.5),
        'shelf': ('obstacle', 0.5),
        'desk': ('obstacle', 0.3),
        'cabinet': ('obstacle', 0.5),
    }

    for keyword, (htype, severity) in keyword_map.items():
        if keyword in lower:
            return {'type': htype, 'severity': severity, 'geom': geom_name, 'material': ''}

    mat_id = model.geom_matid[geom_id]
    if mat_id >= 0:
        mat_name = mujoco.mj_id2name(model, OBJ_MATERIAL, mat_id) or ''
        for prefix, (htype, severity) in HAZARD_MATERIALS.items():
            if mat_name.startswith(prefix):
                return {'type': htype, 'severity': severity, 'geom': geom_name, 'material': mat_name}

    return None


def nearest_waypoint(pos, nodes):
    best = None
    best_dist = float('inf')
    for name, node_pos in nodes.items():
        dist = float(np.linalg.norm(np.array(pos) - node_pos))
        if dist < best_dist:
            best_dist = dist
            best = name
    return best
