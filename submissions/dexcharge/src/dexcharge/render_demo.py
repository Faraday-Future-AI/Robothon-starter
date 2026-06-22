from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import PROJECT_ROOT, load_config
from .episode import run_episode
from .evaluate import evaluate


WIDTH = 960
HEIGHT = 544
FPS = 12
PREFERRED_DEMO_SEED = 105


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_jsonable(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _draw_text_box(img: Image.Image, lines: list[str], xy: tuple[int, int], size: int = 20) -> None:
    draw = ImageDraw.Draw(img)
    font = _font(size)
    x, y = xy
    line_h = size + 7
    width = max(draw.textlength(line, font=font) for line in lines) if lines else 1
    draw.rectangle([x - 10, y - 8, x + int(width) + 14, y + line_h * len(lines) + 4], fill=(0, 0, 0, 155))
    for i, line in enumerate(lines):
        draw.text((x, y + i * line_h), line, fill=(255, 255, 255), font=font)


def _title_frame(text: str, subtitle: str) -> np.ndarray:
    img = Image.new("RGB", (WIDTH, HEIGHT), (18, 21, 24))
    draw = ImageDraw.Draw(img)
    draw.text((64, 170), text, fill=(245, 245, 245), font=_font(42))
    draw.text((66, 230), subtitle, fill=(215, 220, 225), font=_font(24))
    draw.text((66, 300), "PHASE 1 DEVELOPMENT FIXTURE - DEXTEROUS HAND INTEGRATION NEXT", fill=(255, 210, 80), font=_font(20))
    return np.asarray(img)


def _telemetry_lines(controller_name: str, seed: int, payload: dict[str, Any]) -> list[str]:
    metrics = payload["metrics"]
    touch = payload["touch"]
    comp = payload["compliance"]
    outcome = payload.get("outcome")
    if outcome:
        status = "PASS" if outcome["success"] else "FAIL"
        status_line = f"terminal={status}  reason={outcome['failure_reason']}"
    else:
        status_line = "terminal=LIVE"
    return [
        f"seed={seed}  controller={controller_name}  t={payload['time_s']:.2f}s",
        f"state={payload['controller_state']}  {status_line}",
        f"depth={metrics['insertion_depth_m']:.4f} m  lat={metrics['lateral_error_m']:.4f} m",
        f"roll/pitch/yaw={metrics['roll_error_deg']:.2f}/{metrics['pitch_error_deg']:.2f}/{metrics['yaw_error_deg']:.2f} deg",
        f"touch L/R/T/B={touch['left']:.2f}/{touch['right']:.2f}/{touch['top']:.2f}/{touch['bottom']:.2f} N",
        f"wrist comp x/y/z={comp['x']:.4f}/{comp['y']:.4f}/{comp['z']:.4f} m",
        f"peakF={payload['peak_contact_force_n']:.2f} N  recoveries={payload['recovery_count']}  backoffs={payload['soft_backoff_count']}",
    ]


class EpisodeFrameRecorder:
    def __init__(self, *, seed: int, controller_name: str, steps_per_frame: int):
        self.seed = seed
        self.controller_name = controller_name
        self.steps_per_frame = steps_per_frame
        self.frames: list[np.ndarray] = []
        self.payloads: list[dict[str, Any]] = []
        self.terminal_frame_index: int | None = None
        self.terminal_payload: dict[str, Any] | None = None
        self.renderer: mujoco.Renderer | None = None

    def observe(self, payload: dict[str, Any]) -> None:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(payload["model"], width=WIDTH, height=HEIGHT)
        if not payload["terminal"] and int(payload["step"]) % self.steps_per_frame != 0:
            return
        draw_payload = {
            key: payload[key]
            for key in (
                "time_s",
                "controller_state",
                "metrics",
                "touch",
                "compliance",
                "peak_contact_force_n",
                "recovery_count",
                "soft_backoff_count",
                "outcome",
            )
        }
        self.renderer.update_scene(payload["data"], camera="overview_cam")
        img = Image.fromarray(self.renderer.render())
        _draw_text_box(img, _telemetry_lines(self.controller_name, self.seed, draw_payload), (28, 24), size=18)
        _draw_text_box(img, ["PHASE 1 DEVELOPMENT FIXTURE", "DEXTEROUS HAND INTEGRATION NEXT"], (28, 430), size=20)
        frame = np.asarray(img.convert("RGB"))
        self.frames.append(frame)
        self.payloads.append(draw_payload)
        if payload["terminal"]:
            self.terminal_frame_index = len(self.frames) - 1
            self.terminal_payload = draw_payload


def _select_demo_seed(metrics: dict[str, Any]) -> int:
    paired = metrics.get("paired_rows", [])
    candidates = [int(row["seed"]) for row in paired if not bool(row["baseline_success"]) and bool(row["tactile_success"])]
    if PREFERRED_DEMO_SEED in candidates:
        return PREFERRED_DEMO_SEED
    if not candidates:
        raise RuntimeError("no paired seed has baseline failure and tactile success")
    return candidates[0]


def _final_card(metrics: dict[str, Any]) -> np.ndarray:
    img = Image.new("RGB", (WIDTH, HEIGHT), (245, 246, 248))
    draw = ImageDraw.Draw(img)
    draw.text((58, 62), "DexCharge Phase 1 Paired Evidence", fill=(15, 18, 20), font=_font(34))
    lines = [
        f"Baseline: {metrics['baseline_successes']}/{metrics['baseline_attempts']} successes",
        f"Blind tactile: {metrics['tactile_successes']}/{metrics['tactile_attempts']} successes",
        f"Paired improvement: {metrics['paired_improvement']}",
        f"Worst paired force: {metrics['worst_peak_contact_force']:.8f} N",
        f"Roll gate active: <= {metrics['roll_success_gate_result']['max_roll_error_deg']:.1f} deg",
    ]
    for i, line in enumerate(lines):
        draw.text((62, 135 + i * 42), line, fill=(25, 30, 35), font=_font(24))
    draw.text((62, 410), "PHASE 1 ENGINEERING EVIDENCE - NOT FINAL SUBMISSION", fill=(170, 65, 20), font=_font(20))
    return np.asarray(img)


def _record_hashes(record: dict[str, Any]) -> dict[str, str]:
    return {
        "state_transition_sequence_hash": _hash_jsonable([(row["state"], row.get("event", "")) for row in record["state_timeline"]]),
        "command_stream_hash": _hash_jsonable(record["stage_commands"]),
    }


def _compressed_segment(frames: list[np.ndarray], terminal_index: int, target_frames: int) -> tuple[list[np.ndarray], int]:
    if len(frames) <= target_frames:
        return frames, terminal_index
    keep_count = max(1, target_frames - 1)
    preterminal = frames[:terminal_index]
    if not preterminal:
        return [frames[terminal_index]], 0
    indexes = np.linspace(0, len(preterminal) - 1, keep_count, dtype=int)
    compressed = [preterminal[int(idx)] for idx in indexes]
    compressed.append(frames[terminal_index])
    return compressed, len(compressed) - 1


def _demo_record(seed: int, controller_key: str, record: dict[str, Any], recorder: EpisodeFrameRecorder, terminal_index: int) -> dict[str, Any]:
    if recorder.terminal_payload is None:
        raise RuntimeError(f"{controller_key} did not capture a terminal frame")
    terminal = recorder.terminal_payload
    rendered_metrics = {key: round(float(value), 8) for key, value in terminal["metrics"].items()}
    source_match = (
        bool(record["success"]) == bool(terminal["outcome"]["success"])
        and record["failure_reason"] == terminal["outcome"]["failure_reason"]
        and record["final_metrics"] == rendered_metrics
        and abs(float(record["final_time_s"]) - float(terminal["time_s"])) < 1e-6
    )
    hashes = _record_hashes(record)
    return {
        "seed": seed,
        "controller": record["controller"],
        "success": record["success"],
        "failure_reason": record["failure_reason"],
        "completion_time_s": record["completion_time_s"],
        "final_time_s": record["final_time_s"],
        "final_metrics": record["final_metrics"],
        "peak_contact_force_n": record["peak_contact_force_n"],
        "recovery_count": record["recovery_count"],
        **hashes,
        "rendered_terminal_frame_index": terminal_index,
        "rendered_terminal_simulation_time_s": round(float(terminal["time_s"]), 6),
        "rendered_terminal_metrics": rendered_metrics,
        "rendered_terminal_state": terminal["controller_state"],
        "rendered_terminal_outcome": "PASS" if terminal["outcome"]["success"] else "FAIL",
        "source_record_match": "PASS" if source_match else "FAIL",
    }


def _keyframe_montage(frames: list[np.ndarray], labels: list[str], metrics: dict[str, Any], path: Path) -> None:
    card = _final_card(metrics)
    montage_frames = (frames + [card])[:5]
    montage_labels = (labels + ["paired metrics card"])[:5]
    thumbs = []
    for frame, label in zip(montage_frames, montage_labels):
        img = Image.fromarray(frame).resize((384, 218))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 384, 30], fill=(0, 0, 0))
        draw.text((8, 7), label, fill=(255, 255, 255), font=_font(15))
        thumbs.append(img)
    canvas = Image.new("RGB", (768, 654), (235, 238, 240))
    positions = [(0, 0), (384, 0), (0, 218), (384, 218), (192, 436)]
    for img, pos in zip(thumbs, positions):
        canvas.paste(img, pos)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _run_authoritative_segment(seed: int, controller_key: str, cfg: Any) -> tuple[dict[str, Any], EpisodeFrameRecorder]:
    steps_per_frame = max(1, int(round(1.0 / FPS / cfg.simulation.timestep_s)))
    recorder = EpisodeFrameRecorder(seed=seed, controller_name=controller_key, steps_per_frame=steps_per_frame)
    record = run_episode(
        seed=seed,
        controller_name=controller_key,
        config=cfg,
        record_telemetry=True,
        step_observer=recorder.observe,
    )
    return record, recorder


def render_demo() -> dict[str, Any]:
    media = PROJECT_ROOT / "media"
    outputs = PROJECT_ROOT / "outputs"
    media.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    metrics_path = outputs / "phase1_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else evaluate("full")
    seed = _select_demo_seed(metrics)
    cfg = load_config()
    baseline_record, baseline_recorder = _run_authoritative_segment(seed, "baseline", cfg)
    tactile_record, tactile_recorder = _run_authoritative_segment(seed, "tactile", cfg)
    if baseline_record["success"] or not tactile_record["success"]:
        raise RuntimeError(f"demo seed {seed} is not baseline-fail/tactile-pass in authoritative run")
    if baseline_recorder.terminal_frame_index is None or tactile_recorder.terminal_frame_index is None:
        raise RuntimeError("authoritative demo run did not capture terminal frames")

    title_frames = [_title_frame("DexCharge Phase 1", "Blind Tactile Connector Mating")] * (FPS * 3)
    baseline_frames, baseline_terminal_index = _compressed_segment(baseline_recorder.frames, baseline_recorder.terminal_frame_index, FPS * 9)
    tactile_frames, tactile_terminal_index = _compressed_segment(tactile_recorder.frames, tactile_recorder.terminal_frame_index, FPS * 9)
    final_frames = [_final_card(metrics)] * (FPS * 4)
    baseline_terminal_video_index = len(title_frames) + baseline_terminal_index
    tactile_terminal_video_index = len(title_frames) + len(baseline_frames) + tactile_terminal_index
    all_frames = [*title_frames, *baseline_frames, *tactile_frames, *final_frames]

    video_path = media / "phase1_demo.mp4"
    keyframe_path = media / "phase1_keyframes.png"
    with imageio.get_writer(video_path, fps=FPS, codec="libx264", quality=7, macro_block_size=16) as writer:
        for frame in all_frames:
            writer.append_data(frame)

    keyframes = [
        baseline_frames[max(0, baseline_terminal_index - 2)],
        baseline_frames[baseline_terminal_index],
        tactile_frames[max(0, tactile_terminal_index // 2)],
        tactile_frames[tactile_terminal_index],
    ]
    labels = [
        f"baseline FAIL: {baseline_record['failure_reason']}",
        "baseline terminal frame",
        "tactile live search/alignment",
        "tactile PASS: success",
    ]
    _keyframe_montage(keyframes, labels, metrics, keyframe_path)

    records_path = outputs / "phase1_demo_records.json"
    demo_records = {
        "selected_seed": seed,
        "records": {
            "baseline": _demo_record(seed, "baseline", baseline_record, baseline_recorder, baseline_terminal_video_index),
            "tactile": _demo_record(seed, "tactile", tactile_record, tactile_recorder, tactile_terminal_video_index),
        },
    }
    records_path.write_text(json.dumps(demo_records, indent=2, sort_keys=True), encoding="utf-8")
    manifest_path = outputs / "phase1_demo_manifest.json"
    manifest = {
        "selected_seed": seed,
        "true_perturbation": baseline_record["true_perturbation"],
        "metrics_json_sha256": _sha256(metrics_path),
        "demo_records_sha256": _sha256(records_path),
        "baseline_terminal_outcome": "PASS" if baseline_record["success"] else "FAIL",
        "baseline_reason": baseline_record["failure_reason"],
        "tactile_terminal_outcome": "PASS" if tactile_record["success"] else "FAIL",
        "tactile_reason": tactile_record["failure_reason"],
        "terminal_frame_indexes": {
            "baseline": baseline_terminal_video_index,
            "tactile": tactile_terminal_video_index,
        },
        "terminal_simulation_times": {
            "baseline": baseline_record["final_time_s"],
            "tactile": tactile_record["final_time_s"],
        },
        "preterminal_outcome_displayed": False,
        "frame_count": len(all_frames),
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "duration_s": round(len(all_frames) / FPS, 3),
        "video_sha256": _sha256(video_path),
        "keyframes_sha256": _sha256(keyframe_path),
        "final_card_values": {
            "baseline_successes": metrics["baseline_successes"],
            "baseline_attempts": metrics["baseline_attempts"],
            "tactile_successes": metrics["tactile_successes"],
            "tactile_attempts": metrics["tactile_attempts"],
            "paired_improvement": metrics["paired_improvement"],
            "sensor_active_episodes": metrics["sensor_active_episodes"],
            "worst_peak_contact_force": metrics["worst_peak_contact_force"],
            "roll_gate_deg": metrics["roll_success_gate_result"]["max_roll_error_deg"],
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "video": str(video_path.relative_to(PROJECT_ROOT)),
        "keyframes": str(keyframe_path.relative_to(PROJECT_ROOT)),
        "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
        "records": str(records_path.relative_to(PROJECT_ROOT)),
        "selected_seed": seed,
        "frames": len(all_frames),
        "fps": FPS,
        "duration_s": round(len(all_frames) / FPS, 3),
        "width": WIDTH,
        "height": HEIGHT,
        "size_bytes": video_path.stat().st_size,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> int:
    render_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
