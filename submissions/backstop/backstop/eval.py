"""The comparison: blind against guarded, over identical episodes.

Fairness by construction — same `EpisodeConfig`, same fault injector seed, same
scoring code, same skills. The only difference is whether a monitor is watching
and allowed to act.

Reported per mode:

  seated        parts in bores, out of three
  complete      all three
  detected      the injected fault raised its matching alarm
  latency       seconds from injection to that alarm
  false alarms  alarms raised that no injected fault explains. Reported next to
                detection, because a detector that fires constantly scores a
                perfect detection rate and is worthless.
  damage        contact above the hardware ceiling
"""

from __future__ import annotations

import csv
import statistics as st
from dataclasses import asdict

from .modes import MODES
from .task import Episode, EpisodeConfig


def run_suite(seeds, modes=("blind", "guarded"), progress=None):
    episode = Episode()
    rows = []
    for seed in seeds:
        cfg = EpisodeConfig.sample(seed)
        for mode in modes:
            episode.reset(cfg)
            result = MODES[mode](episode, None)
            row = asdict(result.metrics)
            row["log"] = " | ".join(result.log[-3:])
            rows.append(row)
            if progress:
                progress(seed, mode, result)
    return rows


def summarise(rows, modes=("blind", "guarded")) -> dict:
    out = {}
    for mode in modes:
        sub = [r for r in rows if r["mode"] == mode]
        if not sub:
            continue
        faulty = [r for r in sub if r["fault"] != "none"]
        clean = [r for r in sub if r["fault"] == "none"]
        detected = [r for r in faulty if r["detected"]]
        lat = [r["detect_latency"] for r in detected if r["detect_latency"] == r["detect_latency"]]
        out[mode] = {
            "n": len(sub),
            "seated": st.fmean(r["seated"] for r in sub),
            "complete": sum(r["complete"] for r in sub) / len(sub),
            "complete_clean": (sum(r["complete"] for r in clean) / len(clean)) if clean else float("nan"),
            "complete_faulty": (sum(r["complete"] for r in faulty) / len(faulty)) if faulty else float("nan"),
            "detect_rate": (len(detected) / len(faulty)) if faulty else float("nan"),
            "latency": st.fmean(lat) if lat else float("nan"),
            "false_alarms_per_clean": (st.fmean(r["false_alarms"] for r in clean)) if clean else float("nan"),
            "damage_rate": sum(1 for r in sub if r["damage_events"]) / len(sub),
            "peak": max(r["peak_contact"] for r in sub),
            "duration": st.fmean(r["duration"] for r in sub),
            "recoveries": st.fmean(r["recoveries"] for r in sub),
        }
    return out


def by_fault(rows) -> dict:
    out: dict = {}
    for fault in ("none", "slip", "jam", "fade"):
        out[fault] = {}
        for mode in ("blind", "guarded"):
            sub = [r for r in rows if r["fault"] == fault and r["mode"] == mode]
            if not sub:
                continue
            det = [r for r in sub if r["detected"]]
            out[fault][mode] = {
                "n": len(sub),
                "seated": st.fmean(r["seated"] for r in sub),
                "complete": sum(r["complete"] for r in sub) / len(sub),
                "detect_rate": len(det) / len(sub) if fault != "none" else float("nan"),
            }
    return out


def write_csv(rows, path: str) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def format_table(summary: dict, per_fault: dict) -> str:
    cols = [
        ("seated", "seated/3", "{:.2f}"),
        ("complete", "complete", "{:.0%}"),
        ("detect_rate", "detected", "{:.0%}"),
        ("latency", "latency s", "{:.1f}"),
        ("false_alarms_per_clean", "false/clean", "{:.2f}"),
        ("damage_rate", "damage", "{:.0%}"),
        ("peak", "peak N", "{:.0f}"),
        ("duration", "time s", "{:.0f}"),
    ]
    head = f"{'mode':<9}" + "".join(f"{lbl:>13}" for _, lbl, _ in cols)
    lines = [head, "-" * len(head)]
    for mode, s in summary.items():
        lines.append(f"{mode:<9}" + "".join(f"{f.format(s[k]):>13}" for k, _, f in cols))
    lines.append("")
    lines.append(f"{'fault':<9}{'blind seated':>15}{'guarded seated':>17}{'guarded detect':>17}")
    lines.append("-" * 58)
    for fault, per in per_fault.items():
        if "blind" not in per or "guarded" not in per:
            continue
        b, g = per["blind"], per["guarded"]
        dr = "n/a" if fault == "none" else f"{g['detect_rate']:.0%}"
        lines.append(f"{fault:<9}{b['seated']:>15.2f}{g['seated']:>17.2f}{dr:>17}")
    lines.append("")
    lines.append("false/clean = alarms per fault-free episode; a detector that always")
    lines.append("fires would show 100% detection and a large number here.")
    return "\n".join(lines)
