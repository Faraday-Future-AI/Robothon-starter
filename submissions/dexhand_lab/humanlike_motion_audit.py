from __future__ import annotations

import csv
import json
from pathlib import Path


try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - reports still work without image text
    Image = None
    ImageDraw = None
    ImageFont = None


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATASET_DIR = PROJECT_DIR / "dataset"
MEDIA_DIR = PROJECT_DIR / "media"
FINGERS = ("thumb", "index", "middle", "ring", "little")


OBJECT_AUDIT_ORDER = (
    "sphere_object",
    "cube_object",
    "cylinder_object",
    "cap_knob",
    "stylus_tool",
    "assembly_plug",
    "combination_lock_dial",
    "microsuture_needle",
)


def read_json(path: Path, fallback):
    if not path.exists():
        return fallback
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return fallback


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def contact_rows(payload) -> list[dict]:
    if isinstance(payload, dict):
        return list(payload.get("timeline", []))
    if isinstance(payload, list):
        return payload
    return []


def object_name(row: dict) -> str:
    return str(row.get("object_name") or row.get("target_object") or "")


def contact_signature(row: dict) -> str:
    return "".join(finger[0].upper() if row.get(f"{finger}_contact") else "-" for finger in FINGERS)


def first_contact_onsets(rows: list[dict], target: str) -> dict[str, float]:
    onsets: dict[str, float] = {}
    for row in rows:
        if object_name(row) != target:
            continue
        for finger in FINGERS:
            if row.get(f"{finger}_contact") and finger not in onsets:
                onsets[finger] = float(row.get("time", 0.0) or 0.0)
    return onsets


def role_set(rows: list[dict]) -> set[str]:
    roles: set[str] = set()
    ignored = {"", "none", "idle"}
    for row in rows:
        for finger in FINGERS:
            role = str(row.get(f"{finger}_role") or "").strip()
            if role.lower() not in ignored:
                roles.add(role)
    return roles


def max_contacts_for_object(rows: list[dict], target: str) -> int:
    return max(
        [int(row.get("total_active_fingers", 0) or 0) for row in rows if object_name(row) == target] or [0]
    )


def build_onset_trace(rows: list[dict]) -> list[dict]:
    trace_rows: list[dict] = []
    for target in OBJECT_AUDIT_ORDER:
        relevant = [row for row in rows if object_name(row) == target]
        if not relevant:
            continue
        onsets = first_contact_onsets(rows, target)
        if len(onsets) >= 2:
            spread = max(onsets.values()) - min(onsets.values())
        else:
            spread = 0.0
        role_snapshot = max(
            relevant,
            key=lambda row: (
                int(row.get("total_active_fingers", 0) or 0),
                float(row.get("multi_side_contact_score", 0.0) or 0.0),
            ),
        )
        trace_rows.append(
            {
                "object_name": target,
                "phase_sequence": " -> ".join(
                    str(row.get("phase", "")) for row in relevant if "CLOSE" in str(row.get("phase", "")) or "PROBE" in str(row.get("phase", "")) or "TWIST" in str(row.get("phase", "")) or "ROTATE" in str(row.get("phase", ""))
                )[:400],
                "max_active_fingers": max_contacts_for_object(rows, target),
                "first_thumb_contact_s": round(onsets.get("thumb", -1.0), 3),
                "first_index_contact_s": round(onsets.get("index", -1.0), 3),
                "first_middle_contact_s": round(onsets.get("middle", -1.0), 3),
                "first_ring_contact_s": round(onsets.get("ring", -1.0), 3),
                "first_little_contact_s": round(onsets.get("little", -1.0), 3),
                "contact_onset_spread_s": round(spread, 3),
                "contact_signature_at_best_hold": contact_signature(role_snapshot),
                "thumb_role": role_snapshot.get("thumb_role"),
                "index_role": role_snapshot.get("index_role"),
                "middle_role": role_snapshot.get("middle_role"),
                "ring_role": role_snapshot.get("ring_role"),
                "little_role": role_snapshot.get("little_role"),
                "asynchronous_contact_order": len(set(onsets.values())) >= 2 and spread >= 0.09,
            }
        )
    return trace_rows


def button_index_only_verified(rows: list[dict]) -> bool:
    button_rows = [
        row
        for row in rows
        if "BUTTON" in str(row.get("phase", ""))
        or str(row.get("grasp_type", "")) == "INDEX_FINGERTIP_PRESS"
    ]
    press_rows = [row for row in button_rows if str(row.get("phase", "")) == "BUTTON_PRESS"]
    if not press_rows:
        return False
    return any(
        bool(row.get("index_contact"))
        and not any(bool(row.get(f"{finger}_contact")) for finger in ("thumb", "middle", "ring", "little"))
        for row in press_rows
    )


def thumb_opposition_distinct(rows: list[dict]) -> bool:
    thumb_roles = {str(row.get("thumb_role") or "") for row in rows}
    index_roles = {str(row.get("index_role") or "") for row in rows}
    middle_roles = {str(row.get("middle_role") or "") for row in rows}
    opposition_roles = {
        "primary_opposition",
        "counterhold",
        "opposition_display",
        "vial_counterhold_and_no_crush_opposition",
        "needle_counterhold_and_tension_limit",
    }
    active_roles = {"tangential_push", "fingertip_precision", "upper_support", "detent_probe_and_tangential_push"}
    return bool(thumb_roles & opposition_roles) and bool((index_roles | middle_roles) & active_roles)


def finger_gaiting_evidence(rows: list[dict]) -> bool:
    gait_phases = {
        "IN_HAND_ROTATION_PREPARE",
        "IN_HAND_ROTATION",
        "ROTATION_VERIFY",
        "MINIMUM_JERK_CAP_TWIST",
        "LOCK_ROTATE_CODE_1",
        "LOCK_ROTATE_CODE_2",
        "LOCK_ROTATE_CODE_3",
    }
    gait_rows = [row for row in rows if row.get("phase") in gait_phases]
    if not gait_rows:
        return False
    signatures = {contact_signature(row) for row in gait_rows}
    roles = {str(row.get("index_role") or "") for row in gait_rows}
    support_ok = any(
        bool(row.get("thumb_contact"))
        and bool(row.get("middle_contact"))
        and int(row.get("total_active_fingers", 0) or 0) >= 3
        for row in gait_rows
    )
    return len(signatures) >= 2 and "tangential_push" in roles and support_ok


def create_panel(trace_rows: list[dict], report: dict, panel_path: Path) -> None:
    if Image is None or ImageDraw is None:
        return
    panel_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1600, 1000
    image = Image.new("RGB", (width, height), (22, 24, 28))
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype("arial.ttf", 44)
        header_font = ImageFont.truetype("arial.ttf", 28)
        body_font = ImageFont.truetype("arial.ttf", 22)
        small_font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        title_font = header_font = body_font = small_font = ImageFont.load_default()

    draw.text((52, 34), "DexHand Human-Like Finger Motion Audit", fill=(244, 221, 214), font=title_font)
    draw.text(
        (54, 91),
        "Evidence: independent timing, thumb opposition, role diversity, finger gaiting, index-only press",
        fill=(190, 205, 216),
        font=body_font,
    )

    score_text = f"Humanlike motion score: {report['humanlike_motion_score']:.3f}"
    draw.rounded_rectangle((1120, 40, 1510, 145), radius=22, fill=(38, 58, 52), outline=(114, 210, 172), width=3)
    draw.text((1150, 66), score_text, fill=(144, 238, 196), font=header_font)
    draw.text((1150, 104), "Pass" if report["humanlike_motion_audit_pass"] else "Needs review", fill=(240, 240, 230), font=body_font)

    left, top = 70, 190
    row_h = 72
    bar_x = 410
    bar_w = 760
    colors = {
        "thumb": (238, 174, 102),
        "index": (112, 190, 255),
        "middle": (136, 220, 150),
        "ring": (238, 140, 172),
        "little": (202, 169, 255),
    }
    label_offsets = {
        "thumb": (-10, 49),
        "index": (-11, 8),
        "middle": (-10, 49),
        "ring": (-8, 8),
        "little": (-6, 49),
    }
    draw.text((left, top - 46), "Contact onset order by task", fill=(244, 221, 214), font=header_font)
    for i, row in enumerate(trace_rows[:8]):
        y = top + i * row_h
        draw.text((left, y + 9), row["object_name"], fill=(235, 235, 230), font=body_font)
        draw.text((left + 250, y + 13), row["contact_signature_at_best_hold"], fill=(170, 190, 205), font=small_font)
        draw.line((bar_x, y + 34, bar_x + bar_w, y + 34), fill=(68, 78, 90), width=4)
        onset_values = [row.get(f"first_{finger}_contact_s", -1.0) for finger in FINGERS]
        valid = [float(value) for value in onset_values if float(value) >= 0.0]
        min_t = min(valid) if valid else 0.0
        max_t = max(valid) if valid else min_t + 0.1
        span = max(0.1, max_t - min_t)
        for finger in FINGERS:
            value = float(row.get(f"first_{finger}_contact_s", -1.0))
            if value < 0.0:
                continue
            x = bar_x + int(((value - min_t) / span) * bar_w)
            draw.ellipse((x - 12, y + 22, x + 12, y + 46), fill=colors[finger], outline=(12, 14, 16), width=2)
            dx, dy = label_offsets[finger]
            draw.text((x + dx, y + dy), finger[0].upper(), fill=colors[finger], font=small_font)
        draw.text(
            (bar_x + bar_w + 25, y + 13),
            f"spread {row['contact_onset_spread_s']:.2f}s",
            fill=(212, 218, 222),
            font=small_font,
        )

    metrics_x = 70
    metrics_y = 805
    draw.rounded_rectangle((metrics_x, metrics_y, 1530, 950), radius=20, fill=(31, 34, 40), outline=(78, 92, 112), width=2)
    metric_lines = [
        f"Role diversity: {report['finger_role_diversity_count']} distinct roles",
        f"Average onset spread: {report['average_contact_onset_spread_s']:.3f}s",
        f"Thumb opposition distinct: {str(report['thumb_opposition_motion_distinct']).lower()}",
        f"Finger gaiting evidence: {str(report['finger_gaiting_evidence_success']).lower()}",
        f"Index-only button verified: {str(report['index_only_button_motion_verified']).lower()}",
    ]
    for i, line in enumerate(metric_lines):
        draw.text((metrics_x + 28 + (i % 3) * 465, metrics_y + 27 + (i // 3) * 54), line, fill=(230, 236, 232), font=body_font)
    legend_y = metrics_y + 100
    for j, finger in enumerate(FINGERS):
        x = metrics_x + 28 + j * 150
        draw.ellipse((x, legend_y, x + 22, legend_y + 22), fill=colors[finger])
        draw.text((x + 32, legend_y - 2), finger, fill=(220, 226, 230), font=small_font)
    image.save(panel_path)


def build_humanlike_motion_audit(
    output_dir: Path = OUTPUT_DIR,
    dataset_dir: Path = DATASET_DIR,
    media_dir: Path = MEDIA_DIR,
    update_summary: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "summary.json"
    summary = read_json(summary_path, {})
    timeline_payload = read_json(output_dir / "contact_timeline.json", {"timeline": []})
    rows = contact_rows(timeline_payload)
    trace_rows = build_onset_trace(rows)

    onset_spreads = [float(row["contact_onset_spread_s"]) for row in trace_rows if row["max_active_fingers"] >= 3]
    asynchronous_tasks = [row for row in trace_rows if row["asynchronous_contact_order"] and row["max_active_fingers"] >= 3]
    roles = role_set(rows)
    role_diversity_count = len(roles)
    role_diversity_success = role_diversity_count >= 12
    average_spread = mean(onset_spreads)
    asynchronous_success = average_spread >= 0.12 and len(asynchronous_tasks) >= 5
    thumb_distinct = thumb_opposition_distinct(rows)
    index_only = button_index_only_verified(rows)
    gaiting_success = finger_gaiting_evidence(rows)
    independent_score = float(summary.get("independent_finger_motion_score", 0.0) or 0.0)

    humanlike_score = round(
        0.18 * clamp01(role_diversity_count / 18.0)
        + 0.18 * clamp01(average_spread / 0.22)
        + 0.16 * (1.0 if asynchronous_success else 0.0)
        + 0.14 * (1.0 if thumb_distinct else 0.0)
        + 0.12 * (1.0 if gaiting_success else 0.0)
        + 0.06 * (1.0 if index_only else 0.0)
        + 0.16 * clamp01(independent_score),
        5,
    )
    audit_pass = (
        humanlike_score >= 0.88
        and asynchronous_success
        and role_diversity_success
        and thumb_distinct
        and index_only
        and gaiting_success
    )

    trace_path = dataset_dir / "humanlike_motion_trace.csv"
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "object_name",
            "phase_sequence",
            "max_active_fingers",
            "first_thumb_contact_s",
            "first_index_contact_s",
            "first_middle_contact_s",
            "first_ring_contact_s",
            "first_little_contact_s",
            "contact_onset_spread_s",
            "contact_signature_at_best_hold",
            "thumb_role",
            "index_role",
            "middle_role",
            "ring_role",
            "little_role",
            "asynchronous_contact_order",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trace_rows)

    report = {
        "project": "DexHand Lab",
        "audit": "humanlike_finger_motion_and_role_timing",
        "humanlike_motion_audit_available": True,
        "humanlike_motion_audit_pass": audit_pass,
        "humanlike_motion_score": humanlike_score,
        "asynchronous_finger_timing_success": asynchronous_success,
        "average_contact_onset_spread_s": round(average_spread, 5),
        "asynchronous_task_count": len(asynchronous_tasks),
        "finger_role_diversity_count": role_diversity_count,
        "finger_role_diversity_success": role_diversity_success,
        "finger_roles_observed": sorted(roles),
        "thumb_opposition_motion_distinct": thumb_distinct,
        "index_only_button_motion_verified": index_only,
        "finger_gaiting_evidence_success": gaiting_success,
        "independent_finger_motion_score": round(independent_score, 5),
        "trace_rows": trace_rows,
        "limitations": [
            "This is a deterministic motion/contact audit over the MuJoCo timeline, not a learned biomechanical model.",
            "Contact onset timing is derived from sampled fingertip contact rows and controller pressure proxies.",
        ],
    }
    report_path = dataset_dir / "humanlike_motion_audit.json"
    scorecard_path = output_dir / "humanlike_motion_scorecard.json"
    panel_path = media_dir / "humanlike_motion_panel.png"
    report["humanlike_motion_audit_report_path"] = "submissions/dexhand_lab/dataset/humanlike_motion_audit.json"
    report["humanlike_motion_trace_path"] = "submissions/dexhand_lab/dataset/humanlike_motion_trace.csv"
    report["humanlike_motion_scorecard_path"] = "submissions/dexhand_lab/outputs/humanlike_motion_scorecard.json"
    report["humanlike_motion_panel_path"] = "submissions/dexhand_lab/media/humanlike_motion_panel.png"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scorecard_path.write_text(
        json.dumps(
            {
                "humanlike_motion_audit_pass": audit_pass,
                "humanlike_motion_score": humanlike_score,
                "average_contact_onset_spread_s": round(average_spread, 5),
                "finger_role_diversity_count": role_diversity_count,
                "thumb_opposition_motion_distinct": thumb_distinct,
                "index_only_button_motion_verified": index_only,
                "finger_gaiting_evidence_success": gaiting_success,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    create_panel(trace_rows, report, panel_path)

    summary_update = {
        key: value
        for key, value in report.items()
        if key
        in {
            "humanlike_motion_audit_available",
            "humanlike_motion_audit_pass",
            "humanlike_motion_score",
            "asynchronous_finger_timing_success",
            "average_contact_onset_spread_s",
            "asynchronous_task_count",
            "finger_role_diversity_count",
            "finger_role_diversity_success",
            "thumb_opposition_motion_distinct",
            "index_only_button_motion_verified",
            "finger_gaiting_evidence_success",
            "humanlike_motion_audit_report_path",
            "humanlike_motion_trace_path",
            "humanlike_motion_scorecard_path",
            "humanlike_motion_panel_path",
        }
    }
    if update_summary and summary_path.exists():
        summary.update(summary_update)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_update


def main() -> int:
    report_update = build_humanlike_motion_audit()
    print("DexHand human-like motion audit")
    print("-------------------------------")
    print(f"Pass: {report_update.get('humanlike_motion_audit_pass')}")
    print(f"Score: {report_update.get('humanlike_motion_score')}")
    print(f"Average onset spread: {report_update.get('average_contact_onset_spread_s')} s")
    print(f"Role diversity: {report_update.get('finger_role_diversity_count')}")
    return 0 if report_update.get("humanlike_motion_audit_pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
