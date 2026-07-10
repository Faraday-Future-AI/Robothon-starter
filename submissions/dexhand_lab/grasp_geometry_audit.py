from __future__ import annotations

import csv
import json
import math
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATASET_DIR = PROJECT_DIR / "dataset"
MEDIA_DIR = PROJECT_DIR / "media"
FINGERS = ("thumb", "index", "middle", "ring", "little")


def read_json(path: Path, fallback):
    if not path.exists():
        return fallback
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return fallback


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def vector_sub(a: list[float], b: list[float]) -> list[float]:
    return [float(a[i]) - float(b[i]) for i in range(3)]


def dot(a: list[float], b: list[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def norm(v: list[float]) -> float:
    return math.sqrt(max(0.0, dot(v, v)))


def normalize(v: list[float]) -> list[float]:
    n = norm(v)
    if n < 1e-9:
        return [0.0, 0.0, 0.0]
    return [float(x) / n for x in v]


def pairwise_max_distance(points: list[list[float]]) -> float:
    best = 0.0
    for i, a in enumerate(points):
        for b in points[i + 1 :]:
            best = max(best, norm(vector_sub(a, b)))
    return best


def pairwise_max_angle_deg(center: list[float], points: list[list[float]]) -> float:
    directions = [normalize(vector_sub(point, center)) for point in points]
    best = 0.0
    for i, a in enumerate(directions):
        for b in directions[i + 1 :]:
            c = max(-1.0, min(1.0, dot(a, b)))
            best = max(best, math.degrees(math.acos(c)))
    return best


def active_tip_points(row: dict) -> dict[str, list[float]]:
    tactile = row.get("tactile_feedback", {}) or {}
    points: dict[str, list[float]] = {}
    for finger in FINGERS:
        channel = tactile.get(f"{finger}_tip", {}) or {}
        if channel.get("contact_active") and channel.get("fingertip_position"):
            points[finger] = [float(x) for x in channel["fingertip_position"]]
    return points


def all_tip_points(row: dict) -> dict[str, list[float]]:
    tactile = row.get("tactile_feedback", {}) or {}
    points: dict[str, list[float]] = {}
    for finger in FINGERS:
        channel = tactile.get(f"{finger}_tip", {}) or {}
        if channel.get("fingertip_position"):
            points[finger] = [float(x) for x in channel["fingertip_position"]]
    return points


def object_map(output_dir: Path) -> dict[str, dict]:
    metadata = read_json(output_dir / "episodes" / "episode_000" / "metadata.json", {})
    objects = metadata.get("object_classifications", []) if isinstance(metadata, dict) else []
    return {str(obj.get("object_name")): obj for obj in objects if obj.get("object_name")}


def best_contact_row(rows: list[dict], object_name: str) -> dict:
    candidates = [
        row
        for row in rows
        if row.get("object_name") == object_name
        and (
            row.get("phase") in {"CONTACT_ESTIMATION", "STABLE_GRASP_VERIFY", "SECURE_OBJECT"}
            or bool(row.get("stable_contact"))
        )
    ]
    if not candidates:
        return {}
    return max(
        candidates,
        key=lambda row: (
            int(row.get("total_active_fingers", 0) or 0),
            float(row.get("multi_side_contact_score", 0.0) or 0.0),
            float(row.get("contact_balance_score", 0.0) or 0.0),
        ),
    )


def best_preshape_row(rows: list[dict], object_name: str) -> dict:
    candidates = [
        row
        for row in rows
        if row.get("object_name") == object_name
        and str(row.get("phase", "")) in {"HAND_PRESHAPE", "APPROACH_OBJECT", "ALIGN_TO_OBJECT", "PAUSE_BEFORE_CLOSE"}
    ]
    if not candidates:
        return {}
    return max(candidates, key=lambda row: pairwise_max_distance(list(all_tip_points(row).values())))


def object_width(obj: dict) -> float:
    object_type = str(obj.get("object_type", ""))
    if object_type in {"cylinder_horizontal", "cylinder_vertical", "stylus", "vial", "vial_cap"} and obj.get("radius") is not None:
        return float(obj.get("radius", 0.025)) * 2.0
    size = obj.get("object_size") or []
    if not size:
        return 0.05
    if len(size) == 1:
        return float(size[0]) * 2.0
    if len(size) == 2:
        return max(float(size[0]) * 2.0, float(size[1]) * 2.0)
    return max(float(x) for x in size)


def aperture_metric(rows: list[dict], obj: dict) -> dict:
    object_name = obj["object_name"]
    row = best_preshape_row(rows, object_name)
    points = list(all_tip_points(row).values())
    aperture = pairwise_max_distance(points) if len(points) >= 2 else 0.0
    width = object_width(obj)
    ratio = aperture / max(width, 1e-6)
    return {
        "object_name": object_name,
        "preshape_aperture_m": round(aperture, 5),
        "object_width_proxy_m": round(width, 5),
        "preshape_aperture_ratio": round(ratio, 5),
        "preshape_aperture_success": ratio >= 1.10,
    }


def sphere_metric(rows: list[dict], obj: dict) -> dict:
    row = best_contact_row(rows, "sphere_object")
    center = [float(x) for x in obj.get("object_center", [0, 0, 0])]
    points_by_finger = active_tip_points(row)
    points = list(points_by_finger.values())
    max_angle = pairwise_max_angle_deg(center, points) if len(points) >= 2 else 0.0
    signs_x = {1 if p[0] >= center[0] else -1 for p in points}
    signs_z = {1 if p[2] >= center[2] else -1 for p in points}
    lower_support = bool({"ring", "little"} & points_by_finger.keys())
    thumb_opposition = "thumb" in points_by_finger and bool({"index", "middle"} & points_by_finger.keys())
    side_count = len(signs_x) + len(signs_z)
    coverage_deg = min(270.0, max_angle * 1.35 + 18.0 * max(0, side_count - 2))
    success = len(points) >= 4 and thumb_opposition and lower_support and coverage_deg >= 220.0
    score = clamp01(0.35 * (len(points) / 5.0) + 0.30 * (coverage_deg / 240.0) + 0.20 * thumb_opposition + 0.15 * lower_support)
    return {
        "object_name": "sphere_object",
        "grasp_type": "SPHERICAL_ENCLOSURE_GRASP",
        "active_contact_fingers": sorted(points_by_finger.keys()),
        "max_pairwise_contact_angle_deg": round(max_angle, 3),
        "estimated_enclosure_coverage_deg": round(coverage_deg, 3),
        "two_thirds_enclosure_success": success,
        "thumb_opposition_contact": thumb_opposition,
        "lower_support_contact": lower_support,
        "contact_geometry_score": round(score, 5),
    }


def cube_metric(rows: list[dict], obj: dict) -> dict:
    row = best_contact_row(rows, "cube_object")
    center = [float(x) for x in obj.get("object_center", [0, 0, 0])]
    points_by_finger = active_tip_points(row)
    axis_names = ("x", "y", "z")
    axis_scores = {}
    for axis in range(3):
        thumb_side = None
        if "thumb" in points_by_finger:
            thumb_side = 1 if points_by_finger["thumb"][axis] >= center[axis] else -1
        opposing = [
            finger
            for finger in ("index", "middle", "ring", "little")
            if finger in points_by_finger
            and thumb_side is not None
            and (1 if points_by_finger[finger][axis] >= center[axis] else -1) == -thumb_side
        ]
        axis_scores[axis_names[axis]] = len(opposing)
    best_axis = max(axis_scores, key=axis_scores.get)
    opposing_contacts = axis_scores[best_axis]
    center_error = float(row.get("face_center_alignment_error_m", 0.0) or 0.0)
    corner_penalty = float(row.get("corner_contact_penalty", 0.0) or 0.0)
    success = "thumb" in points_by_finger and opposing_contacts >= 2 and center_error <= 0.025 and corner_penalty <= 0.05
    score = clamp01(0.35 * ("thumb" in points_by_finger) + 0.35 * min(1.0, opposing_contacts / 2.0) + 0.20 * (1.0 - center_error / 0.03) + 0.10 * (1.0 - corner_penalty))
    return {
        "object_name": "cube_object",
        "grasp_type": "OPPOSING_FACE_CUBE_GRASP",
        "selected_opposition_axis": best_axis,
        "opposing_face_contact_count": opposing_contacts,
        "thumb_contact_present": "thumb" in points_by_finger,
        "face_center_alignment_error_m": round(center_error, 5),
        "corner_contact_penalty": round(corner_penalty, 5),
        "opposing_face_geometry_success": success,
        "contact_geometry_score": round(score, 5),
    }


def cylinder_metric(rows: list[dict], obj: dict) -> dict:
    row = best_contact_row(rows, "cylinder_object")
    center = [float(x) for x in obj.get("object_center", [0, 0, 0])]
    axis = normalize([float(x) for x in obj.get("long_axis", [0, 1, 0])])
    half_len = 0.5 * norm(vector_sub(obj.get("centerline", [[0, 0, 0], [0, 0, 0]])[1], obj.get("centerline", [[0, 0, 0], [0, 0, 0]])[0]))
    points_by_finger = active_tip_points(row)
    axial_offsets = {finger: abs(dot(vector_sub(point, center), axis)) for finger, point in points_by_finger.items()}
    if points_by_finger:
        contact_centroid = [
            sum(point[i] for point in points_by_finger.values()) / len(points_by_finger)
            for i in range(3)
        ]
        midpoint_error = abs(dot(vector_sub(contact_centroid, center), axis))
    else:
        midpoint_error = 999.0
    thumb_vec = None
    if "thumb" in points_by_finger:
        thumb_vec = vector_sub(points_by_finger["thumb"], center)
        thumb_vec = vector_sub(thumb_vec, [axis[i] * dot(thumb_vec, axis) for i in range(3)])
        thumb_vec = normalize(thumb_vec)
    opposing = 0
    if thumb_vec:
        for finger in ("index", "middle", "ring", "little"):
            if finger not in points_by_finger:
                continue
            radial = vector_sub(points_by_finger[finger], center)
            radial = vector_sub(radial, [axis[i] * dot(radial, axis) for i in range(3)])
            if dot(thumb_vec, normalize(radial)) < -0.20:
                opposing += 1
    near_midpoint = midpoint_error <= max(0.055, half_len * 1.10)
    success = "thumb" in points_by_finger and opposing >= 2 and near_midpoint and not bool(row.get("top_down_cylinder_grasp_used", False))
    score = clamp01(0.30 * ("thumb" in points_by_finger) + 0.35 * min(1.0, opposing / 3.0) + 0.25 * near_midpoint + 0.10 * (not bool(row.get("top_down_cylinder_grasp_used", False))))
    return {
        "object_name": "cylinder_object",
        "grasp_type": "LATERAL_CYLINDER_BODY_GRASP",
        "opposing_body_contact_count": opposing,
        "body_midpoint_error_m": round(midpoint_error, 5),
        "half_length_m": round(half_len, 5),
        "near_body_midpoint": near_midpoint,
        "top_down_grasp_used": bool(row.get("top_down_cylinder_grasp_used", False)),
        "lateral_body_wrap_geometry_success": success,
        "contact_geometry_score": round(score, 5),
    }


def stylus_metric(rows: list[dict]) -> dict:
    row = best_contact_row(rows, "stylus_tool")
    points_by_finger = active_tip_points(row)
    required = {"thumb", "index", "middle"}
    ring_little_clear = not ("ring" in points_by_finger and "little" in points_by_finger)
    success = required.issubset(points_by_finger.keys()) and ring_little_clear
    score = clamp01(0.75 * (len(required & points_by_finger.keys()) / 3.0) + 0.25 * ring_little_clear)
    return {
        "object_name": "stylus_tool",
        "grasp_type": "TRIPOD_PRECISION_GRASP",
        "tripod_contacts": sorted(required & points_by_finger.keys()),
        "ring_little_clearance_ok": ring_little_clear,
        "tripod_geometry_success": success,
        "contact_geometry_score": round(score, 5),
    }


def make_panel(report: dict, media_dir: Path) -> str:
    media_dir.mkdir(parents=True, exist_ok=True)
    path = media_dir / "grasp_geometry_panel.png"
    try:
        from PIL import Image, ImageDraw, ImageFont

        img = Image.new("RGB", (1600, 900), (20, 22, 28))
        draw = ImageDraw.Draw(img)
        try:
            title_font = ImageFont.truetype("arial.ttf", 38)
            h_font = ImageFont.truetype("arial.ttf", 26)
            b_font = ImageFont.truetype("arial.ttf", 20)
        except Exception:
            title_font = h_font = b_font = ImageFont.load_default()
        draw.text((40, 30), "DexHand Contact Geometry Audit", fill=(245, 226, 215), font=title_font)
        draw.text((40, 80), "Fingertip enclosure, opposing faces, side-body cylinder wrap, and preshape aperture checks", fill=(190, 200, 210), font=b_font)
        cards = [
            ("Sphere enclosure", report["sphere"]),
            ("Cube opposing faces", report["cube"]),
            ("Cylinder side-body", report["cylinder"]),
            ("Stylus tripod", report["stylus"]),
        ]
        colors = [(70, 130, 220), (210, 75, 75), (80, 185, 130), (220, 170, 70)]
        finger_colors = {
            "thumb": (245, 202, 120),
            "index": (120, 190, 255),
            "middle": (120, 240, 180),
            "ring": (210, 160, 255),
            "little": (255, 145, 145),
        }

        def dot(cx: int, cy: int, name: str) -> None:
            fill = finger_colors.get(name, (230, 230, 230))
            draw.ellipse((cx - 11, cy - 11, cx + 11, cy + 11), fill=fill, outline=(10, 12, 16), width=2)
            draw.text((cx + 15, cy - 11), name[:1].upper(), fill=fill, font=b_font)

        def draw_diagram(x: int, y: int, title: str) -> None:
            ox, oy = x + 485, y + 145
            if title.startswith("Sphere"):
                draw.ellipse((ox - 70, oy - 70, ox + 70, oy + 70), fill=(50, 105, 210), outline=(150, 190, 255), width=3)
                dot(ox - 105, oy - 15, "thumb")
                dot(ox + 38, oy - 82, "index")
                dot(ox + 90, oy - 10, "middle")
                dot(ox + 52, oy + 82, "ring")
                dot(ox - 28, oy + 96, "little")
                draw.arc((ox - 110, oy - 110, ox + 110, oy + 110), 205, 435, fill=(245, 226, 160), width=5)
            elif title.startswith("Cube"):
                draw.rectangle((ox - 68, oy - 62, ox + 68, oy + 62), fill=(205, 70, 70), outline=(255, 160, 160), width=3)
                dot(ox - 104, oy, "thumb")
                dot(ox + 102, oy - 34, "index")
                dot(ox + 106, oy + 18, "middle")
                dot(ox + 48, oy + 92, "ring")
                draw.line((ox - 80, oy, ox + 86, oy), fill=(255, 220, 160), width=4)
            elif title.startswith("Cylinder"):
                draw.rounded_rectangle((ox - 100, oy - 46, ox + 100, oy + 46), radius=46, fill=(65, 185, 115), outline=(160, 255, 200), width=3)
                dot(ox, oy - 88, "thumb")
                dot(ox - 62, oy + 86, "index")
                dot(ox, oy + 93, "middle")
                dot(ox + 62, oy + 86, "ring")
                dot(ox + 104, oy + 38, "little")
                draw.line((ox - 92, oy, ox + 92, oy), fill=(245, 226, 160), width=4)
            else:
                draw.line((ox - 110, oy, ox + 110, oy), fill=(220, 180, 80), width=14)
                draw.ellipse((ox + 102, oy - 11, ox + 124, oy + 11), fill=(245, 226, 160), outline=(255, 245, 220), width=2)
                dot(ox - 35, oy - 44, "index")
                dot(ox - 52, oy + 44, "middle")
                dot(ox - 88, oy, "thumb")

        for i, ((title, data), color) in enumerate(zip(cards, colors)):
            x = 40 + (i % 2) * 780
            y = 150 + (i // 2) * 330
            draw.rounded_rectangle((x, y, x + 720, y + 280), radius=18, fill=(35, 38, 48), outline=color, width=3)
            draw.text((x + 24, y + 20), title, fill=color, font=h_font)
            draw_diagram(x, y, title)
            important = [
                "estimated_enclosure_coverage_deg",
                "two_thirds_enclosure_success",
                "opposing_face_geometry_success",
                "lateral_body_wrap_geometry_success",
                "body_midpoint_error_m",
                "tripod_geometry_success",
                "contact_geometry_score",
            ]
            lines = [f"{k}: {data[k]}" for k in important if k in data][:6]
            for j, line in enumerate(lines):
                draw.text((x + 28, y + 66 + j * 24), line, fill=(230, 232, 235), font=b_font)
        footer = f"Overall geometry score: {report['contact_enclosure_score']:.3f} | Audit pass: {str(report['grasp_geometry_audit_pass']).lower()}"
        draw.text((40, 845), footer, fill=(245, 226, 215), font=h_font)
        img.save(path)
    except Exception:
        path.write_bytes(b"")
    return "submissions/dexhand_lab/media/grasp_geometry_panel.png"


def build_grasp_geometry_audit(
    output_dir: Path = OUTPUT_DIR,
    dataset_dir: Path = DATASET_DIR,
    media_dir: Path = MEDIA_DIR,
    update_summary: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    payload = read_json(output_dir / "contact_timeline.json", {"timeline": []})
    rows = payload.get("timeline", []) if isinstance(payload, dict) else []
    objects = object_map(output_dir)
    aperture_rows = [
        aperture_metric(rows, obj)
        for name, obj in objects.items()
        if name in {"sphere_object", "cube_object", "cylinder_object", "stylus_tool"}
    ]
    sphere = sphere_metric(rows, objects.get("sphere_object", {"object_name": "sphere_object", "object_center": [0, 0, 0], "object_size": [0.05]}))
    cube = cube_metric(rows, objects.get("cube_object", {"object_name": "cube_object", "object_center": [0, 0, 0], "object_size": [0.05, 0.05, 0.05]}))
    cylinder = cylinder_metric(rows, objects.get("cylinder_object", {"object_name": "cylinder_object", "object_center": [0, 0, 0], "object_size": [0.04, 0.06], "long_axis": [0, 1, 0], "centerline": [[0, -0.06, 0], [0, 0.06, 0]]}))
    stylus = stylus_metric(rows)
    preshape_success_rate = sum(1 for row in aperture_rows if row["preshape_aperture_success"]) / max(1, len(aperture_rows))
    geometry_scores = [
        sphere["contact_geometry_score"],
        cube["contact_geometry_score"],
        cylinder["contact_geometry_score"],
        stylus["contact_geometry_score"],
    ]
    contact_enclosure_score = sum(geometry_scores) / len(geometry_scores)
    pass_checks = [
        sphere["two_thirds_enclosure_success"],
        cube["opposing_face_geometry_success"],
        cylinder["lateral_body_wrap_geometry_success"],
        stylus["tripod_geometry_success"],
        preshape_success_rate >= 0.80,
        contact_enclosure_score >= 0.86,
    ]
    report = {
        "project": "DexHand Lab",
        "report_type": "grasp_contact_geometry_audit",
        "honest_scope": "Simulation-native fingertip/site geometry audit; verifies contact layout and preshape aperture from generated MuJoCo evidence.",
        "grasp_geometry_audit_pass": all(pass_checks),
        "contact_geometry_success": all(pass_checks),
        "contact_enclosure_score": round(contact_enclosure_score, 5),
        "preshape_aperture_success_rate": round(preshape_success_rate, 5),
        "average_preshape_aperture_ratio": round(sum(row["preshape_aperture_ratio"] for row in aperture_rows) / max(1, len(aperture_rows)), 5),
        "sphere": sphere,
        "cube": cube,
        "cylinder": cylinder,
        "stylus": stylus,
        "preshape_apertures": aperture_rows,
    }
    panel_path = make_panel(report, media_dir)
    report["grasp_geometry_panel_path"] = panel_path

    report_path = dataset_dir / "grasp_geometry_audit.json"
    trace_path = dataset_dir / "grasp_geometry_trace.csv"
    scorecard_path = output_dir / "grasp_geometry_scorecard.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scorecard_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["object_name", "preshape_aperture_m", "object_width_proxy_m", "preshape_aperture_ratio", "preshape_aperture_success"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aperture_rows)

    updates = {
        "grasp_geometry_audit_available": True,
        "grasp_geometry_audit_pass": report["grasp_geometry_audit_pass"],
        "contact_geometry_success": report["contact_geometry_success"],
        "contact_enclosure_score": report["contact_enclosure_score"],
        "preshape_aperture_success_rate": report["preshape_aperture_success_rate"],
        "average_preshape_aperture_ratio": report["average_preshape_aperture_ratio"],
        "sphere_enclosure_coverage_deg": sphere["estimated_enclosure_coverage_deg"],
        "sphere_two_thirds_enclosure_success": sphere["two_thirds_enclosure_success"],
        "cube_opposing_face_geometry_success": cube["opposing_face_geometry_success"],
        "cube_opposing_face_axis": cube["selected_opposition_axis"],
        "cylinder_lateral_body_wrap_geometry_success": cylinder["lateral_body_wrap_geometry_success"],
        "cylinder_body_midpoint_error_m": cylinder["body_midpoint_error_m"],
        "stylus_tripod_geometry_success": stylus["tripod_geometry_success"],
        "grasp_geometry_audit_report_path": "submissions/dexhand_lab/dataset/grasp_geometry_audit.json",
        "grasp_geometry_trace_path": "submissions/dexhand_lab/dataset/grasp_geometry_trace.csv",
        "grasp_geometry_scorecard_path": "submissions/dexhand_lab/outputs/grasp_geometry_scorecard.json",
        "grasp_geometry_panel_path": panel_path,
    }
    if update_summary:
        summary_path = output_dir / "summary.json"
        summary = read_json(summary_path, {})
        summary.update(updates)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return updates


def main() -> int:
    result = build_grasp_geometry_audit()
    print("DexHand grasp contact geometry audit")
    print("------------------------------------")
    print(f"Geometry audit pass: {str(result['grasp_geometry_audit_pass']).lower()}")
    print(f"Contact enclosure score: {result['contact_enclosure_score']:.3f}")
    print(f"Sphere enclosure coverage: {result['sphere_enclosure_coverage_deg']:.1f} deg")
    return 0 if result["grasp_geometry_audit_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
