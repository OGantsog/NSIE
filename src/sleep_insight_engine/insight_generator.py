"""
Insight Generator
Sprint 4 — Insight Engine

Transforms structured rule outputs into
interpretable natural-language insights.

Deterministic and explainable.
"""

from __future__ import annotations
from typing import Dict, Any, List
import numpy as np


class InsightGenerator:

    def __init__(self):
        pass

    # ---------------------------------------------------------
    # PUBLIC API
    # ---------------------------------------------------------

    def generate(
        self,
        engine_output: Dict[str, Any],
    ) -> Dict[str, Any]:

        patterns = engine_output.get("patterns_detected", [])
        anomalies = engine_output.get("transition_anomalies", [])

        detailed_insights = []
        clinical_flags = []

        # -----------------------------------------------------
        # 1️⃣ Pattern-based insights
        # -----------------------------------------------------
        for pattern_obj in patterns:
            insight_text = self._pattern_to_text(pattern_obj)
            detailed_insights.append(insight_text)

            if pattern_obj["confidence"] > 0.7:
                clinical_flags.append(pattern_obj["pattern"])

        # -----------------------------------------------------
        # 2️⃣ Anomaly-based insights
        # -----------------------------------------------------
        for anomaly in anomalies:
            anomaly_text = self._anomaly_to_text(anomaly)
            detailed_insights.append(anomaly_text)

        # -----------------------------------------------------
        # 3️⃣ Overall summary
        # -----------------------------------------------------
        summary = self._generate_summary(patterns, anomalies)

        # -----------------------------------------------------
        # 4️⃣ Overall confidence
        # -----------------------------------------------------
        confidence_overall = self._aggregate_confidence(patterns)

        return {
            "summary": summary,
            "detailed_insights": detailed_insights,
            "clinical_flags": clinical_flags,
            "confidence_overall": confidence_overall,
        }

    # ---------------------------------------------------------
    # PATTERN TEXT MAPPING
    # ---------------------------------------------------------

    def _pattern_to_text(self, pattern_obj: Dict[str, Any]) -> str:

        pattern = pattern_obj["pattern"]
        confidence = pattern_obj["confidence"]
        # Describe only the evidence that fired; older pattern dicts
        # without evidence_keys fall back to the evidence strings.
        keys = pattern_obj.get("evidence_keys")
        if keys is None:
            return (
                f"{pattern} detected (confidence {confidence:.2f}): "
                + "; ".join(pattern_obj.get("evidence", []))
                + "."
            )

        if pattern == "REM_REBOUND":
            return (
                f"REM rebound pattern detected (confidence {confidence:.2f}). "
                "REM made up a larger share of sleep than the population "
                "baseline and appeared soon after sleep onset."
            )

        if pattern == "FRAGMENTED_N3":
            return (
                f"Deep sleep fragmentation detected (confidence {confidence:.2f}). "
                "N3 sleep was present but occurred in short, frequently "
                "interrupted episodes."
            )

        if pattern == "SLEEP_RESTRICTION":
            rem_parts = []
            if "reduced_rem" in keys:
                rem_parts.append("REM made up a reduced share of sleep")
            if "delayed_rem" in keys:
                rem_parts.append("the first REM period was delayed")
            return (
                f"Sleep restriction physiology detected (confidence {confidence:.2f}). "
                "Deep sleep was concentrated early in the night, and "
                + " and ".join(rem_parts)
                + "."
            )

        return f"{pattern} detected (confidence {confidence:.2f})."

    # ---------------------------------------------------------
    # ANOMALY TEXT
    # ---------------------------------------------------------

    def _anomaly_to_text(self, anomaly_obj: Dict[str, Any]) -> str:

        anomaly_name = anomaly_obj.get("anomaly")

        if "ZSPIKE" in anomaly_name:
            return (
                f"Significant deviation in transition probability: "
                f"{anomaly_name.replace('_', ' ')}."
            )

        if "IMPLAUSIBLE" in anomaly_name:
            from_stage, to_stage = anomaly_name.replace("_IMPLAUSIBLE", "").split("_TO_")
            count = anomaly_obj.get("count", 0)
            return (
                f"Implausible stage transition in the expert scoring: "
                f"{from_stage} → {to_stage} "
                f"({count} time{'s' if count != 1 else ''})."
            )

        if "RARE" in anomaly_name:
            return (
                f"Rare stage transition observed: "
                f"{anomaly_name.replace('_', ' ')}."
            )

        return f"Transition anomaly detected: {anomaly_name}."

    # ---------------------------------------------------------
    # SUMMARY LOGIC
    # ---------------------------------------------------------

    def _generate_summary(
        self,
        patterns: List[Dict[str, Any]],
        anomalies: List[Dict[str, Any]],
    ) -> str:

        if not patterns and not anomalies:
            return "No rule-based patterns or transition anomalies were detected."

        summary_parts = []

        if patterns:
            summary_parts.append(
                f"{len(patterns)} physiological pattern(s) detected"
            )

        if anomalies:
            summary_parts.append(
                f"{len(anomalies)} transition anomaly(ies) detected"
            )

        return " | ".join(summary_parts) + "."

    # ---------------------------------------------------------
    # CONFIDENCE AGGREGATION
    # ---------------------------------------------------------

    def _aggregate_confidence(
        self,
        patterns: List[Dict[str, Any]],
    ) -> float:

        if not patterns:
            return 0.5

        confidences = [p["confidence"] for p in patterns]
        return round(float(np.mean(confidences)), 3)
