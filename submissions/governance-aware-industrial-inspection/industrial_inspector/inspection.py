"""Deterministic simulated process signals for industrial assets.

These readings are scenario signals, not claims of real physical sensing.
MuJoCo range, IMU, joint, and contact sensors remain separate in
``simulation.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InspectionResult:
    asset: str
    classification: str
    confidence: float
    evidence: dict[str, float]
    risk_score: float
    recommended_action: str
    signal_source: str = "DETERMINISTIC_SIMULATED_PROCESS_SIGNALS"


INSPECTION_POSITIONS = {
    "P-03": np.array([-2.45, 1.10]),
    "E-07": np.array([2.10, 1.80]),
    "V-02": np.array([3.50, -2.00]),
}

BASELINES = {
    "P-03": {"temperature_c": 61.0, "vibration_mm_s": 2.2, "pressure_bar": 5.4},
    "E-07": {
        "temperature_c": 44.0,
        "gas_smoke_ppm": 1.0,
        "electrical_anomaly_index": 0.08,
    },
    "V-02": {"pressure_bar": 8.2, "temperature_c": 52.0, "vibration_mm_s": 0.5},
}

ASSET_SEED_OFFSET = {"P-03": 103, "E-07": 207, "V-02": 311}


def classify(
    asset: str, evidence: dict[str, float], confidence: float
) -> tuple[str, float, str]:
    """Classify aggregated evidence using explicit, testable thresholds."""
    if confidence < 0.75:
        return "WARNING", 0.72, "REINSPECT_OR_REQUEST_HUMAN_REVIEW"

    if asset == "P-03":
        critical = (
            evidence["temperature_c"] >= 95.0
            or evidence["vibration_mm_s"] >= 8.0
            or evidence["pressure_bar"] >= 9.0
        )
        warning = (
            evidence["temperature_c"] >= 75.0
            or evidence["vibration_mm_s"] >= 5.0
            or evidence["pressure_bar"] >= 7.0
        )
    elif asset == "E-07":
        critical = (
            evidence["temperature_c"] >= 90.0
            or evidence["gas_smoke_ppm"] >= 75.0
            or evidence["electrical_anomaly_index"] >= 0.85
        )
        warning = (
            evidence["temperature_c"] >= 70.0
            or evidence["gas_smoke_ppm"] >= 25.0
            or evidence["electrical_anomaly_index"] >= 0.45
        )
    elif asset == "V-02":
        critical = (
            evidence["pressure_bar"] >= 12.0
            or evidence["temperature_c"] >= 100.0
            or evidence["vibration_mm_s"] >= 7.0
        )
        warning = (
            evidence["pressure_bar"] >= 10.0
            or evidence["temperature_c"] >= 80.0
            or evidence["vibration_mm_s"] >= 4.0
        )
    else:
        raise ValueError(f"Unknown inspection asset: {asset}")

    if critical:
        return "CRITICAL", 1.0, "STOP_AND_ESCALATE"
    if warning:
        return "WARNING", 0.58, "CONTINUE_WITH_CAUTION"
    return "NORMAL", 0.08, "CONTINUE_MISSION"


def inspect(
    asset: str,
    scenario: str,
    robot_position: np.ndarray | tuple[float, ...] | list[float] | None = None,
    *,
    seed: int = 7,
    dwell_samples: int = 20,
) -> InspectionResult:
    """Aggregate seeded scenario signals across a deterministic dwell window."""
    if asset not in BASELINES:
        raise ValueError(f"Unknown inspection asset: {asset}")
    position = (
        INSPECTION_POSITIONS[asset]
        if robot_position is None
        else np.asarray(robot_position, dtype=float)[:2]
    )
    distance = float(np.linalg.norm(position - INSPECTION_POSITIONS[asset]))
    confidence = float(np.clip(0.99 - 0.22 * max(0.0, distance - 0.25), 0.40, 0.99))
    rng = np.random.default_rng(seed + ASSET_SEED_OFFSET[asset])

    samples: list[dict[str, float]] = []
    for _ in range(dwell_samples):
        readings = {}
        for key, value in BASELINES[asset].items():
            scale = 0.025 if key == "electrical_anomaly_index" else 0.08
            readings[key] = float(value + rng.normal(0.0, scale))
        if scenario == "critical_hazard" and asset == "E-07":
            readings["temperature_c"] += 58.0
            readings["gas_smoke_ppm"] += 95.0
            readings["electrical_anomaly_index"] += 0.88
        elif scenario == "warning_asset" and asset == "P-03":
            readings["vibration_mm_s"] += 3.6
        samples.append(readings)

    evidence = {
        key: round(float(np.mean([sample[key] for sample in samples])), 3)
        for key in BASELINES[asset]
    }
    classification, risk_score, action = classify(asset, evidence, confidence)
    return InspectionResult(
        asset=asset,
        classification=classification,
        confidence=round(confidence, 3),
        evidence=evidence,
        risk_score=risk_score,
        recommended_action=action,
    )
