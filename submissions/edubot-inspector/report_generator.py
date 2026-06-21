import json
import os
import csv
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from datetime import datetime

REPORT_DIR = 'reports'

ROOMS = {
    'Classroom 1 (SW)': {
        'bounds': {'x_min': -13.0, 'x_max': -6.0, 'y_min': -6.5, 'y_max': -1.5},
        'waypoints': ['wp_c1_door', 'wp_c1_center', 'wp_c1_back'],
        'hazards': ['hz_struct'],
        'floor_area_m2': 28.0,
        'description': 'Structural damage, collapsed beam, scattered debris',
    },
    'Classroom 2 (NW)': {
        'bounds': {'x_min': -13.0, 'x_max': -6.0, 'y_min': 1.5, 'y_max': 6.5},
        'waypoints': ['wp_c2_door', 'wp_c2_center', 'wp_c2_back'],
        'hazards': ['hz_water'],
        'floor_area_m2': 28.0,
        'description': 'Water damage from burst pipe, flooding',
    },
    'Classroom 3 (SE)': {
        'bounds': {'x_min': -4.0, 'x_max': 3.0, 'y_min': -6.5, 'y_max': -1.5},
        'waypoints': ['wp_c3_door', 'wp_c3_center', 'wp_c3_back'],
        'hazards': ['hz_chem'],
        'floor_area_m2': 28.0,
        'description': 'Chemical spill, toxic puddle, containers',
    },
    'Classroom 4 (NE)': {
        'bounds': {'x_min': -4.0, 'x_max': 3.0, 'y_min': 1.5, 'y_max': 6.5},
        'waypoints': ['wp_c4_door', 'wp_c4_center', 'wp_c4_back'],
        'hazards': [],
        'floor_area_m2': 28.0,
        'description': 'Minor debris, moderate damage',
    },
    'Corridor': {
        'bounds': {'x_min': -14.0, 'x_max': 14.0, 'y_min': -1.5, 'y_max': 1.5},
        'waypoints': ['wp_entry', 'wp_hall_1', 'wp_hall_2', 'wp_hall_3',
                       'wp_hall_4', 'wp_hall_5', 'wp_hall_6', 'wp_hall_end'],
        'hazards': ['hz_fire', 'hz_wire', 'hz_gas'],
        'floor_area_m2': 84.0,
        'description': 'Main corridor, fire zone, electrical hazard, gas leak',
    },
    'Storage Room (E)': {
        'bounds': {'x_min': 5.0, 'x_max': 14.0, 'y_min': -3.0, 'y_max': 3.0},
        'waypoints': [],
        'hazards': ['hz_gas'],
        'floor_area_m2': 54.0,
        'description': 'Collapsed ceiling beam, scattered crates, gas leak risk',
    },
}

EXIT_STATUS = {
    'hz_exit_a': {
        'name': 'Exit A (West)',
        'position': [-14.0, 0.0],
        'status': 'BLOCKED',
        'blockage': 'complete',
        'description': 'Collapsed concrete beam + 4 rubble pieces',
        'clearance_difficulty': 'high',
        'estimated_clear_time_min': 45,
    },
    'hz_exit_b': {
        'name': 'Exit B (East)',
        'position': [14.0, 0.0],
        'status': 'BLOCKED',
        'blockage': 'partial',
        'description': 'Overturned metal cabinet + pipe + debris',
        'clearance_difficulty': 'medium',
        'estimated_clear_time_min': 20,
    },
    'hz_exit_c': {
        'name': 'Exit C (South Emergency)',
        'position': [-6.0, -6.5],
        'status': 'BLOCKED',
        'blockage': 'complete',
        'description': 'Concrete rubble pile (5 pieces)',
        'clearance_difficulty': 'high',
        'estimated_clear_time_min': 35,
    },
}

HAZARD_SEVERITY = {
    'fire': 3.0,
    'chemical': 2.5,
    'gas_leak': 2.5,
    'structural': 2.0,
    'electrical': 2.0,
    'water_damage': 1.5,
    'blocked_exit': 2.0,
    'rubble': 1.0,
    'obstacle': 0.5,
    'warning': 0.3,
}

HAZARD_COLORS = {
    'fire': '#FF3300',
    'chemical': '#00CC44',
    'gas_leak': '#CCCC00',
    'structural': '#CC8800',
    'electrical': '#FF00FF',
    'water_damage': '#3399FF',
    'blocked_exit': '#FF0000',
    'rubble': '#888888',
    'obstacle': '#AA7744',
    'warning': '#FFAA00',
}


def read_telemetry(csv_path):
    data = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)
    return data


def _point_in_room(px, py, room_name):
    bounds = ROOMS[room_name]['bounds']
    return (bounds['x_min'] <= px <= bounds['x_max'] and
            bounds['y_min'] <= py <= bounds['y_max'])


def _assign_hazard_to_room(hazard_pos):
    px, py = hazard_pos[0], hazard_pos[1]
    for room_name, room_def in ROOMS.items():
        if _point_in_room(px, py, room_name):
            return room_name
    return 'Corridor'


def _distance(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


def _classify_hazard_from_dict(hazard):
    htype = hazard.get('type', 'rubble')
    severity = hazard.get('severity', 1.0)
    return htype, severity


def compute_hazard_scores(hazards):
    scores = []
    for h in hazards:
        htype, severity = _classify_hazard_from_dict(h)
        loc = h.get('location', [0, 0])
        room = _assign_hazard_to_room(loc)

        proximity_to_exit = min(
            _distance(loc, EXIT_STATUS[ex]['position'])
            for ex in EXIT_STATUS
        )
        proximity_factor = max(0.5, 1.0 - proximity_to_exit / 30.0)

        score = severity * 10.0 * proximity_factor

        scores.append({
            'type': htype,
            'severity': severity,
            'location': [round(loc[0], 2), round(loc[1], 2)],
            'room': room,
            'proximity_to_exit_m': round(proximity_to_exit, 2),
            'proximity_factor': round(proximity_factor, 3),
            'hazard_score': round(score, 2),
        })

    scores.sort(key=lambda s: s['hazard_score'], reverse=True)
    return scores


def compute_building_hazard_score(hazard_scores):
    if not hazard_scores:
        return {'total': 0.0, 'density': 0.0, 'max_single': 0.0, 'category': 'LOW'}

    total = sum(s['hazard_score'] for s in hazard_scores)
    max_single = max(s['hazard_score'] for s in hazard_scores)
    density = total / len(hazard_scores)

    if total > 100:
        category = 'CRITICAL'
    elif total > 60:
        category = 'HIGH'
    elif total > 30:
        category = 'MODERATE'
    else:
        category = 'LOW'

    return {
        'total': round(total, 2),
        'density': round(density, 2),
        'max_single': round(max_single, 2),
        'count': len(hazard_scores),
        'category': category,
    }


def compute_room_safety_scores(hazard_scores, waypoints_visited):
    room_scores = {}

    for room_name, room_def in ROOMS.items():
        score = 100.0
        deductions = []
        room_hazards = [s for s in hazard_scores if s['room'] == room_name]

        for rh in room_hazards:
            deduction = rh['severity'] * 12.0
            score -= deduction
            deductions.append({
                'type': rh['type'],
                'severity': rh['severity'],
                'deduction': round(deduction, 2),
                'reason': f"{rh['type']} hazard (severity {rh['severity']}) in room",
            })

        room_wps = room_def['waypoints']
        if room_wps:
            visited_in_room = [wp for wp in room_wps if wp in waypoints_visited]
            coverage = len(visited_in_room) / len(room_wps)
            if coverage < 1.0:
                coverage_penalty = (1.0 - coverage) * 5.0
                score -= coverage_penalty
                deductions.append({
                    'type': 'incomplete_inspection',
                    'severity': 0,
                    'deduction': round(coverage_penalty, 2),
                    'reason': f"Only {coverage*100:.0f}% of room inspected",
                })

        if room_name == 'Storage Room (E)' and not room_wps:
            score -= 10.0
            deductions.append({
                'type': 'no_waypoints',
                'severity': 0,
                'deduction': 10.0,
                'reason': 'Room not accessible — no inspection waypoints',
            })

        score = max(0.0, min(100.0, score))

        if score >= 80:
            rating = 'SAFE'
            color = '#00CC44'
        elif score >= 60:
            rating = 'CAUTION'
            color = '#FFAA00'
        elif score >= 40:
            rating = 'RESTRICTED'
            color = '#FF6600'
        else:
            rating = 'UNSAFE'
            color = '#FF0000'

        room_scores[room_name] = {
            'score': round(score, 1),
            'rating': rating,
            'rating_color': color,
            'hazards_found': len(room_hazards),
            'deductions': deductions,
            'area_m2': room_def['floor_area_m2'],
            'description': room_def['description'],
        }

    return room_scores


def compute_inspection_completion(waypoints_visited):
    all_waypoints = []
    room_waypoints = {}
    for room_name, room_def in ROOMS.items():
        room_waypoints[room_name] = room_def['waypoints']
        all_waypoints.extend(room_def['waypoints'])

    unique_all = list(dict.fromkeys(all_waypoints))
    unique_visited = [wp for wp in waypoints_visited if wp in unique_all]

    total = len(unique_all)
    visited = len(unique_visited)
    percentage = (visited / total * 100) if total > 0 else 0.0

    room_breakdown = {}
    for room_name, wps in room_waypoints.items():
        if not wps:
            room_breakdown[room_name] = {
                'total': 0, 'visited': 0, 'percentage': 0.0,
                'status': 'NOT_ACCESSIBLE',
            }
            continue
        room_visited = [wp for wp in wps if wp in waypoints_visited]
        room_total = len(wps)
        room_pct = (len(room_visited) / room_total * 100) if room_total > 0 else 0

        if room_pct >= 100:
            status = 'COMPLETE'
        elif room_pct >= 50:
            status = 'PARTIAL'
        elif room_pct > 0:
            status = 'MINIMAL'
        else:
            status = 'NOT_INSPECTED'

        room_breakdown[room_name] = {
            'total': room_total,
            'visited': len(room_visited),
            'percentage': round(room_pct, 1),
            'status': status,
            'waypoints_visited': room_visited,
            'waypoints_missed': [wp for wp in wps if wp not in waypoints_visited],
        }

    if percentage >= 90:
        overall_status = 'COMPREHENSIVE'
    elif percentage >= 70:
        overall_status = 'SUBSTANTIAL'
    elif percentage >= 50:
        overall_status = 'PARTIAL'
    elif percentage > 0:
        overall_status = 'MINIMAL'
    else:
        overall_status = 'NONE'

    return {
        'total_waypoints': total,
        'visited_waypoints': visited,
        'completion_percentage': round(percentage, 1),
        'overall_status': overall_status,
        'room_breakdown': room_breakdown,
    }


def compute_evacuation_routes(hazard_scores, room_safety):
    routes = {}

    for room_name, room_def in ROOMS.items():
        room_pos = [
            (room_def['bounds']['x_min'] + room_def['bounds']['x_max']) / 2,
            (room_def['bounds']['y_min'] + room_def['bounds']['y_max']) / 2,
        ]

        exit_options = []
        for ex_id, ex_info in EXIT_STATUS.items():
            dist = _distance(room_pos, ex_info['position'])
            ex_hazards = [s for s in hazard_scores if s['type'] == 'blocked_exit']
            nearby_hazards = [h for h in ex_hazards
                              if _distance(h['location'], ex_info['position']) < 3.0]

            if ex_info['blockage'] == 'complete':
                accessibility = 0.1
                risk = 9.0
            else:
                accessibility = 0.5
                risk = 5.0

            route_score = (accessibility * 30) - (dist * 2) - (risk * 5)
            route_score = max(0, route_score)

            exit_options.append({
                'exit_id': ex_id,
                'exit_name': ex_info['name'],
                'distance_m': round(dist, 2),
                'blockage': ex_info['blockage'],
                'accessibility': accessibility,
                'risk_level': round(risk, 1),
                'route_score': round(route_score, 2),
                'clearance_difficulty': ex_info['clearance_difficulty'],
                'estimated_clear_time_min': ex_info['estimated_clear_time_min'],
            })

        exit_options.sort(key=lambda e: e['route_score'], reverse=True)

        primary = exit_options[0] if exit_options else None
        backup = exit_options[1] if len(exit_options) > 1 else None

        room_rating = room_safety.get(room_name, {}).get('rating', 'UNKNOWN')
        if room_rating in ('SAFE', 'CAUTION'):
            shelter_viable = True
            shelter_score = room_safety[room_name]['score']
        else:
            shelter_viable = False
            shelter_score = 0

        routes[room_name] = {
            'room_center': room_pos,
            'primary_exit': primary,
            'backup_exit': backup,
            'shelter_in_place': {
                'viable': shelter_viable,
                'score': round(shelter_score, 1),
                'reason': 'Room rated SAFE — viable shelter fallback' if shelter_viable
                          else 'Room rated RESTRICTED/UNSAFE — not viable for shelter',
            },
            'recommendation': _generate_recommendation(
                room_name, primary, backup, shelter_viable, shelter_score),
        }

    return routes


def _generate_recommendation(room_name, primary, backup, shelter_viable, shelter_score):
    if primary and primary['blockage'] == 'partial':
        rec = (f"EVACUATE via {primary['exit_name']} after clearing debris "
               f"(~{primary['estimated_clear_time_min']} min). "
               f"Backup: {backup['exit_name']}.")
    elif primary and primary['blockage'] == 'complete':
        if shelter_viable:
            rec = (f"All exits blocked. SHELTER IN PLACE in {room_name} "
                   f"(safety score: {shelter_score}/100). "
                   f"Nearest exit: {primary['exit_name']} — requires heavy equipment.")
        else:
            rec = (f"CRITICAL: All exits blocked, room unsafe for shelter. "
                   f"Priority: clear {primary['exit_name']} "
                   f"({primary['estimated_clear_time_min']} min).")
    else:
        rec = f"Proceed to nearest exit: {primary['exit_name']}."
    return rec


def compute_navigation_metrics(telemetry):
    if not telemetry:
        return {}

    times = [float(r['time']) for r in telemetry]
    total_time = times[-1] - times[0] if len(times) > 1 else 0

    x = [float(r.get('torso_x', 0)) for r in telemetry]
    y = [float(r.get('torso_y', 0)) for r in telemetry]
    z = [float(r.get('torso_z', 0)) for r in telemetry]

    total_path = 0.0
    for i in range(1, len(x)):
        total_path += math.sqrt((x[i] - x[i-1])**2 + (y[i] - y[i-1])**2)

    straight = math.sqrt((x[-1] - x[0])**2 + (y[-1] - y[0])**2)
    efficiency = (straight / total_path) if total_path > 0 else 0

    max_incline = 0.0
    for i in range(1, len(z)):
        dz = abs(z[i] - z[i-1])
        dx = math.sqrt((x[i] - x[i-1])**2 + (y[i] - y[i-1])**2)
        if dx > 0.01:
            incline = math.degrees(math.atan2(dz, dx))
            max_incline = max(max_incline, incline)

    avg_clearance = 0.0
    count = 0
    for r in telemetry:
        for leg in ['FL', 'FR', 'RL', 'RR']:
            fz = float(r.get(f'{leg}_foot_z', 0))
            if fz > 0.01:
                avg_clearance += fz
                count += 1
    avg_clearance = avg_clearance / count if count > 0 else 0

    lidar_fwd = [float(r.get('lidar_fwd', 0)) for r in telemetry]
    lidar_down = [float(r.get('lidar_down', 0)) for r in telemetry]

    return {
        'total_time_sec': round(total_time, 2),
        'total_path_length_m': round(total_path, 2),
        'straight_line_distance_m': round(straight, 2),
        'path_efficiency': round(efficiency, 3),
        'max_incline_deg': round(max_incline, 2),
        'avg_foot_clearance_m': round(avg_clearance, 3),
        'avg_lidar_forward_m': round(np.mean(lidar_fwd), 3) if lidar_fwd else 0,
        'avg_lidar_down_m': round(np.mean(lidar_down), 3) if lidar_down else 0,
        'min_lidar_forward_m': round(min(lidar_fwd), 3) if lidar_fwd else 0,
    }


def generate_route_map(telemetry, hazard_scores, room_safety,
                       evacuation_routes, inspection, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('EduBot Inspector — Disaster Assessment Report', fontsize=16, fontweight='bold')

    x = [float(r.get('torso_x', 0)) for r in telemetry]
    y = [float(r.get('torso_y', 0)) for r in telemetry]

    ax1 = axes[0, 0]
    _draw_building_layout(ax1)
    ax1.plot(x, y, 'b-', linewidth=1.5, label='Robot path', zorder=3)
    ax1.scatter(x[0], y[0], c='lime', s=100, marker='o', label='Start', zorder=5, edgecolors='black')
    ax1.scatter(x[-1], y[-1], c='red', s=100, marker='x', label='End', zorder=5, linewidths=2)

    for hs in hazard_scores:
        htype = hs['type']
        color = HAZARD_COLORS.get(htype, 'gray')
        loc = hs['location']
        ax1.scatter(loc[0], loc[1], c=color, s=150, marker='^', zorder=4,
                    edgecolors='black', linewidths=0.5)
        ax1.annotate(f"{htype}\n({hs['hazard_score']:.0f})",
                     (loc[0], loc[1]), textcoords="offset points",
                     xytext=(8, 5), fontsize=6, color=color, fontweight='bold')

    for room_name, ev in evacuation_routes.items():
        if ev['primary_exit']:
            center = ev['room_center']
            ex_id = ev['primary_exit']['exit_id']
            ex_pos = EXIT_STATUS[ex_id]['position']
            ax1.annotate('', xy=(ex_pos[0], ex_pos[1]),
                         xytext=(center[0], center[1]),
                         arrowprops=dict(arrowstyle='->', color='lime', lw=1.5, ls='--'))

    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('Inspection Route & Hazard Map')
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    legend_elements = [
        mpatches.Patch(color='lime', label='SAFE room'),
        mpatches.Patch(color='#FFAA00', label='CAUTION'),
        mpatches.Patch(color='#FF6600', label='RESTRICTED'),
        mpatches.Patch(color='red', label='UNSAFE'),
    ]
    ax1.legend(handles=legend_elements, loc='upper left', fontsize=7)

    ax2 = axes[0, 1]
    room_names = list(room_safety.keys())
    room_scores_vals = [room_safety[r]['score'] for r in room_names]
    room_colors = [room_safety[r]['rating_color'] for r in room_names]
    short_names = [n.split(' (')[0] if ' (' in n else n[:12] for n in room_names]

    bars = ax2.barh(short_names, room_scores_vals, color=room_colors, edgecolor='black', linewidth=0.5)
    ax2.set_xlim(0, 105)
    ax2.set_xlabel('Safety Score')
    ax2.set_title('Room Safety Assessment')
    ax2.axvline(x=80, color='green', linestyle='--', alpha=0.5, label='SAFE threshold')
    ax2.axvline(x=60, color='orange', linestyle='--', alpha=0.5, label='CAUTION threshold')
    ax2.axvline(x=40, color='red', linestyle='--', alpha=0.5, label='RESTRICTED threshold')

    for bar, score, rating in zip(bars, room_scores_vals, [room_safety[r]['rating'] for r in room_names]):
        ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                 f'{score:.0f} ({rating})', va='center', fontsize=8, fontweight='bold')
    ax2.legend(fontsize=7)

    ax3 = axes[1, 0]
    htypes = {}
    for hs in hazard_scores:
        t = hs['type']
        htypes[t] = htypes.get(t, 0) + hs['hazard_score']
    if htypes:
        sorted_types = sorted(htypes.items(), key=lambda x: x[1], reverse=True)
        names = [t[0] for t in sorted_types]
        vals = [t[1] for t in sorted_types]
        colors = [HAZARD_COLORS.get(n, 'gray') for n in names]
        ax3.bar(names, vals, color=colors, edgecolor='black', linewidth=0.5)
        ax3.set_ylabel('Aggregate Hazard Score')
        ax3.set_title('Hazard Breakdown by Type')
        ax3.tick_params(axis='x', rotation=30)
    else:
        ax3.text(0.5, 0.5, 'No hazards detected', ha='center', va='center',
                 transform=ax3.transAxes, fontsize=12)
    ax3.grid(True, alpha=0.3, axis='y')

    ax4 = axes[1, 1]
    ax4.axis('off')
    summary_text = _build_summary_text(room_safety, inspection, hazard_scores)
    ax4.text(0.02, 0.98, summary_text, transform=ax4.transAxes,
             fontsize=8, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _draw_building_layout(ax):
    bounds = [
        (ROOMS['Classroom 1 (SW)']['bounds'], '#FFE0CC'),
        (ROOMS['Classroom 2 (NW)']['bounds'], '#E0CCFF'),
        (ROOMS['Classroom 3 (SE)']['bounds'], '#CCFFE0'),
        (ROOMS['Classroom 4 (NE)']['bounds'], '#CCE0FF'),
        (ROOMS['Corridor']['bounds'], '#F5F5F5'),
        (ROOMS['Storage Room (E)']['bounds'], '#FFE0E0'),
    ]
    for b, color in bounds:
        rect = mpatches.FancyBboxPatch(
            (b['x_min'], b['y_min']),
            b['x_max'] - b['x_min'],
            b['y_max'] - b['y_min'],
            boxstyle='round,pad=0.1',
            facecolor=color, edgecolor='black', linewidth=1.5, alpha=0.4)
        ax.add_patch(rect)

    for ex_id, ex_info in EXIT_STATUS.items():
        pos = ex_info['position']
        color = '#FF4444' if ex_info['blockage'] == 'complete' else '#FF8800'
        ax.scatter(pos[0], pos[1], c=color, s=200, marker='s', zorder=6,
                   edgecolors='black', linewidths=1.5)
        ax.annotate(f"{ex_info['name']}\n({ex_info['blockage']})",
                    (pos[0], pos[1]), textcoords="offset points",
                    xytext=(10, 10), fontsize=6, fontweight='bold', color=color)


def _build_summary_text(room_safety, inspection, hazard_scores):
    lines = []
    lines.append('DISASTER ASSESSMENT SUMMARY')
    lines.append('=' * 35)
    lines.append('')

    overall_score = np.mean([r['score'] for r in room_safety.values()])
    if overall_score >= 70:
        verdict = 'PARTIALLY HABITABLE'
    elif overall_score >= 45:
        verdict = 'NOT HABITABLE (cleanup needed)'
    else:
        verdict = 'NOT HABITABLE (major damage)'

    lines.append(f'Overall Safety: {overall_score:.0f}/100')
    lines.append(f'Building Status: {verdict}')
    lines.append(f'Inspection: {inspection["completion_percentage"]:.0f}%')
    lines.append(f'Hazards Found: {len(hazard_scores)}')
    lines.append('')

    lines.append('ROOM RATINGS:')
    for name, data in room_safety.items():
        short = name.split(' (')[0] if ' (' in name else name[:15]
        lines.append(f'  {short:15s} {data["score"]:5.1f}  {data["rating"]}')
    lines.append('')

    blocked = [e for e in EXIT_STATUS.values() if e['blockage'] == 'complete']
    partial = [e for e in EXIT_STATUS.values() if e['blockage'] == 'partial']
    lines.append(f'Exits: {len(blocked)} blocked, {len(partial)} partial')
    if partial:
        lines.append(f'  Fastest to clear: {partial[0]["name"]} (~{partial[0]["estimated_clear_time_min"]}min)')
    lines.append('')

    if hazard_scores:
        top = hazard_scores[0]
        lines.append(f'Top Hazard: {top["type"]} (score {top["hazard_score"]:.0f})')
        lines.append(f'  at ({top["location"][0]}, {top["location"][1]})')

    return '\n'.join(lines)


def generate_report(telemetry_csv, hazards, waypoints_visited):
    os.makedirs(REPORT_DIR, exist_ok=True)
    telemetry = read_telemetry(telemetry_csv)

    nav_metrics = compute_navigation_metrics(telemetry)
    hazard_scores = compute_hazard_scores(hazards)
    building_hazard = compute_building_hazard_score(hazard_scores)
    room_safety = compute_room_safety_scores(hazard_scores, waypoints_visited)
    inspection = compute_inspection_completion(waypoints_visited)
    evacuation = compute_evacuation_routes(hazard_scores, room_safety)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    report_data = {
        'report_metadata': {
            'generated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'mission_duration_sec': nav_metrics.get('total_time_sec', 0),
            'inspector': 'EduBot Quadruped Inspector v1.0',
        },
        'building_assessment': {
            'overall_safety_score': round(
                np.mean([r['score'] for r in room_safety.values()]), 1),
            'building_status': _get_building_status(room_safety),
            'total_floor_area_m2': sum(r['floor_area_m2'] for r in ROOMS.values()),
            'inspected_area_m2': _compute_inspected_area(inspection),
        },
        'hazard_assessment': {
            'building_hazard_score': building_hazard,
            'hazards': hazard_scores,
        },
        'room_assessment': room_safety,
        'inspection_completion': inspection,
        'evacuation_recommendations': evacuation,
        'navigation_metrics': nav_metrics,
    }

    json_path = os.path.join(REPORT_DIR, f'report_{timestamp}.json')
    with open(json_path, 'w') as f:
        json.dump(report_data, f, indent=2)

    txt_path = os.path.join(REPORT_DIR, f'report_{timestamp}.txt')
    _write_text_report(txt_path, report_data)

    png_path = os.path.join(REPORT_DIR, f'route_map_{timestamp}.png')
    generate_route_map(telemetry, hazard_scores, room_safety, evacuation,
                       inspection, png_path)

    return json_path, txt_path, png_path


def _get_building_status(room_safety):
    avg = np.mean([r['score'] for r in room_safety.values()])
    if avg >= 70:
        return 'PARTIALLY HABITABLE'
    elif avg >= 45:
        return 'NOT HABITABLE — CLEANUP REQUIRED'
    else:
        return 'NOT HABITABLE — MAJOR STRUCTURAL DAMAGE'


def _compute_inspected_area(inspection):
    total = 0.0
    for room_name, data in inspection['room_breakdown'].items():
        if data['total'] > 0:
            room_area = ROOMS[room_name]['floor_area_m2']
            total += room_area * (data['percentage'] / 100.0)
    return round(total, 1)


def _write_text_report(path, report):
    meta = report['report_metadata']
    bldg = report['building_assessment']
    haz = report['hazard_assessment']
    rooms = report['room_assessment']
    insp = report['inspection_completion']
    evac = report['evacuation_recommendations']
    nav = report['navigation_metrics']

    with open(path, 'w') as f:
        f.write('=' * 70 + '\n')
        f.write('   EduBot Inspector — Post-Disaster School Inspection Report\n')
        f.write('=' * 70 + '\n\n')
        f.write(f'Generated:  {meta["generated"]}\n')
        f.write(f'Inspector:  {meta["inspector"]}\n')
        f.write(f'Duration:   {meta["mission_duration_sec"]}s\n\n')

        f.write('-' * 70 + '\n')
        f.write('  BUILDING ASSESSMENT\n')
        f.write('-' * 70 + '\n')
        f.write(f'  Overall Safety Score:  {bldg["overall_safety_score"]}/100\n')
        f.write(f'  Building Status:       {bldg["building_status"]}\n')
        f.write(f'  Total Floor Area:      {bldg["total_floor_area_m2"]:.0f} m2\n')
        f.write(f'  Inspected Area:        {bldg["inspected_area_m2"]:.0f} m2\n\n')

        f.write('-' * 70 + '\n')
        f.write('  HAZARD ASSESSMENT\n')
        f.write('-' * 70 + '\n')
        bhs = haz['building_hazard_score']
        f.write(f'  Building Hazard Score:  {bhs["total"]:.1f} ({bhs["category"]})\n')
        f.write(f'  Total Hazards:          {bhs["count"]}\n')
        f.write(f'  Max Single Hazard:      {bhs["max_single"]:.1f}\n')
        f.write(f'  Avg Hazard Density:     {bhs["density"]:.1f}\n\n')

        for i, hs in enumerate(haz['hazards'], 1):
            f.write(f'  [{i}] {hs["type"].upper()}\n')
            f.write(f'      Severity:   {hs["severity"]}\n')
            f.write(f'      Location:   ({hs["location"][0]}, {hs["location"][1]})\n')
            f.write(f'      Room:       {hs["room"]}\n')
            f.write(f'      Score:      {hs["hazard_score"]:.1f}\n')
            f.write(f'      Exit dist:  {hs["proximity_to_exit_m"]:.1f}m\n\n')

        f.write('-' * 70 + '\n')
        f.write('  ROOM SAFETY ASSESSMENT\n')
        f.write('-' * 70 + '\n')
        for name, data in rooms.items():
            f.write(f'\n  {name}\n')
            f.write(f'    Score:        {data["score"]}/100  [{data["rating"]}]\n')
            f.write(f'    Area:         {data["area_m2"]:.0f} m2\n')
            f.write(f'    Hazards:      {data["hazards_found"]}\n')
            f.write(f'    Description:  {data["description"]}\n')
            if data['deductions']:
                f.write(f'    Deductions:\n')
                for d in data['deductions']:
                    f.write(f'      - {d["reason"]}: -{d["deduction"]:.1f}\n')

        f.write('\n' + '-' * 70 + '\n')
        f.write('  INSPECTION COMPLETION\n')
        f.write('-' * 70 + '\n')
        f.write(f'  Overall:       {insp["completion_percentage"]:.0f}% [{insp["overall_status"]}]\n')
        f.write(f'  Waypoints:     {insp["visited_waypoints"]}/{insp["total_waypoints"]}\n\n')
        for room_name, data in insp['room_breakdown'].items():
            short = room_name.split(' (')[0] if ' (' in room_name else room_name
            f.write(f'    {short:15s}  {data["percentage"]:5.1f}%  [{data["status"]}]\n')
            if data.get('waypoints_missed'):
                f.write(f'                    missed: {", ".join(data["waypoints_missed"])}\n')

        f.write('\n' + '-' * 70 + '\n')
        f.write('  EVACUATION RECOMMENDATIONS\n')
        f.write('-' * 70 + '\n')
        for room_name, data in evac.items():
            short = room_name.split(' (')[0] if ' (' in room_name else room_name
            f.write(f'\n  {short}:\n')
            if data['primary_exit']:
                pe = data['primary_exit']
                f.write(f'    Primary:   {pe["exit_name"]} ({pe["blockage"]}, '
                        f'{pe["distance_m"]}m, ~{pe["estimated_clear_time_min"]}min)\n')
            if data['backup_exit']:
                be = data['backup_exit']
                f.write(f'    Backup:    {be["exit_name"]} ({be["blockage"]}, '
                        f'{be["distance_m"]}m)\n')
            sp = data['shelter_in_place']
            f.write(f'    Shelter:   {"VIABLE" if sp["viable"] else "NOT VIABLE"} '
                    f'(score {sp["score"]})\n')
            f.write(f'    Advisory:  {data["recommendation"]}\n')

        f.write('\n' + '-' * 70 + '\n')
        f.write('  NAVIGATION METRICS\n')
        f.write('-' * 70 + '\n')
        f.write(f'  Path Length:      {nav.get("total_path_length_m", 0):.1f}m\n')
        f.write(f'  Straight-line:    {nav.get("straight_line_distance_m", 0):.1f}m\n')
        f.write(f'  Efficiency:       {nav.get("path_efficiency", 0):.1%}\n')
        f.write(f'  Max Incline:      {nav.get("max_incline_deg", 0):.1f} deg\n')
        f.write(f'  Avg Clearance:    {nav.get("avg_foot_clearance_m", 0):.3f}m\n')
        f.write(f'  Min Lidar Fwd:    {nav.get("min_lidar_forward_m", 0):.2f}m\n')

        f.write('\n' + '=' * 70 + '\n')
        f.write('  END OF REPORT\n')
        f.write('=' * 70 + '\n')
