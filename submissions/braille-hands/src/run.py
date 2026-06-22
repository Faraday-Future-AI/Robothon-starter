"""End-to-end READ loop (headless): build scene -> scan -> decode -> metrics.

Write/peg-placement, TTS, and video are layered on in later steps; this is the
deterministic core that proves the tactile-literacy mechanic.

Usage:
    python src/run.py --text "cat"
"""

from __future__ import annotations

import argparse
import json
import os

import mujoco

from braille_encoder import text_to_cells
from scene_builder import build_scene_xml
from scan_controller import scan_and_decode
from write_controller import write_reply


def read_text(text: str, reply: str = "", log_path: str | None = None,
              record_path: str | None = None) -> dict:
    xml, info = build_scene_xml(text, reply)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    recorder = None
    if record_path:
        from video import FrameRecorder
        recorder = FrameRecorder(model, data)

    log: list[dict] = []
    decoded, cells, _forces = scan_and_decode(
        model, data, info, recorder=recorder, log=log)

    write_log: list[dict] = []
    write_summary = {}
    if reply:
        _placements, write_summary = write_reply(
            model, data, info, recorder=recorder, log=write_log)

    if recorder is not None:
        # hold final frame briefly
        for _ in range(20):
            recorder.capture()
        recorder.save(record_path)
        # speak the decoded text and mux it onto the demo video
        try:
            from tts import narrate_onto_video
            narrate_onto_video(decoded, record_path)
        except Exception:
            pass

    target = text.lower()
    correct = sum(1 for a, b in zip(decoded, target) if a == b)
    char_acc = correct / max(len(target), 1)

    # per-dot detection F1 vs ground truth
    truth_cells = text_to_cells(target)
    tp = fp = fn = 0
    for det, tru in zip(cells, truth_cells):
        tp += len(det & tru)
        fp += len(det - tru)
        fn += len(tru - det)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    result = {
        "input_text": target,
        "decoded_text": decoded,
        "char_accuracy": round(char_acc, 4),
        "dot_precision": round(prec, 4),
        "dot_recall": round(rec, 4),
        "dot_f1": round(f1, 4),
        "n_cells": info.n_cells,
        "reply": reply,
        "write": write_summary,
    }
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as f:
            json.dump({"summary": result, "scan_log": log,
                       "write_log": write_log}, f, indent=2)
        # clean dashboard metrics next to the log
        mpath = os.path.join(os.path.dirname(log_path), "metrics.json")
        with open(mpath, "w") as f:
            json.dump(result, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="cat")
    ap.add_argument("--reply", default="",
                    help="single char to write back as Braille (e.g. c)")
    ap.add_argument("--log", default="out/scan_log.json")
    ap.add_argument("--record", default=None,
                    help="path to write demo mp4 (e.g. out/demo.mp4)")
    args = ap.parse_args()

    res = read_text(args.text, reply=args.reply,
                    log_path=args.log, record_path=args.record)
    print("=" * 48)
    print(f"  input  : {res['input_text']!r}")
    print(f"  decoded: {res['decoded_text']!r}")
    print(f"  char accuracy : {res['char_accuracy']*100:.1f}%")
    print(f"  dot F1        : {res['dot_f1']:.3f} "
          f"(P={res['dot_precision']:.3f} R={res['dot_recall']:.3f})")
    if res["reply"]:
        w = res["write"]
        print(f"  WRITE reply {res['reply']!r}: "
              f"{w['success']}/{w['placed']} pegs placed "
              f"(max err {w['max_xy_err_mm']}mm)")
    print("=" * 48)


if __name__ == "__main__":
    main()
