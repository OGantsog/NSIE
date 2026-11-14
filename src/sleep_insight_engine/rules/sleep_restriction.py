"""
Sleep Restriction Pattern Detection
Sprint 4 — Insight Engine

Clinical idea:
Elevated homeostatic pressure (sleep restriction / recovery sleep)
is characterized by:

1. Short sleep onset latency (SOL)
2. N3 dominance in early night (cycle compression)
3. Reduced or delayed REM expression

The rule requires (2) together with at least one part of (3). SOL is
reported as a supporting metric only: without lights-off times it cannot
be measured from the hypnogram.

This module encodes interpretable, explainable rules.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


class SleepRestrictionRule:
    """
    Detects a sleep-restriction / recovery-sleep pattern.

    Parameters
    ----------
    n3_stage_label, rem_stage_label, wake_stage_label : int or str
        Stage labels (project convention: 3, 4, 0).
    early_fraction : float
        Leading fraction of the sleep period treated as "early night".
    early_n3_ratio_thresh : float
        Required: share of all N3 that falls in the early night.
    min_n3_pct : float
        Minimum N3 share of total sleep for the early-N3 check to apply.
    rem_reduction_thresh : float
        REM share of sleep this far below the population mean counts as reduced.
    rem_latency_thresh_min : float
        REM latency above this counts as delayed REM.
    epoch_duration_sec : int
        Epoch length in seconds.
    """

    def __init__(
        self,
        n3_stage_label=3,
        rem_stage_label=4,
        wake_stage_label=0,
        early_fraction: float = 1/3,
        early_n3_ratio_thresh: float = 0.8,
        min_n3_pct: float = 0.05,
        rem_reduction_thresh: float = 0.05,
        rem_latency_thresh_min: float = 120.0,
        epoch_duration_sec: int = 30,
    ):
        self.n3_stage_label = n3_stage_label
        self.rem_stage_label = rem_stage_label
        self.wake_stage_label = wake_stage_label
        self.early_fraction = early_fraction
        self.early_n3_ratio_thresh = early_n3_ratio_thresh
        self.min_n3_pct = min_n3_pct
        self.rem_reduction_thresh = rem_reduction_thresh
        self.rem_latency_thresh_min = rem_latency_thresh_min
        self.epoch_duration_sec = epoch_duration_sec

    # ---------------------------------------------------------
    # PUBLIC API
    # ---------------------------------------------------------

    def evaluate(
        self,
        features_df: pd.DataFrame,
        hypnogram_smooth: pd.Series,
        cycles_df: Optional[pd.DataFrame] = None,
        trans_matrix: Optional[pd.DataFrame] = None,
        population_baseline: Optional[Dict[str, float]] = None,
    ) -> Optional[Dict[str, Any]]:

        hypnogram = np.asarray(hypnogram_smooth)
        sleep_idx = np.flatnonzero(hypnogram != self.wake_stage_label)
        if len(sleep_idx) == 0:
            return None

        sleep_period = hypnogram[sleep_idx[0]: sleep_idx[-1] + 1]
        sleep_epochs = len(sleep_idx)

        # =====================================================
        # 1️⃣ N3 concentrated in the early night (required)
        # =====================================================
        n3_mask = sleep_period == self.n3_stage_label
        n3_total = int(n3_mask.sum())
        n3_pct = n3_total / sleep_epochs

        early_end = int(len(sleep_period) * self.early_fraction)
        early_ratio = (
            float(n3_mask[:early_end].sum() / n3_total) if n3_total else None
        )

        front_loaded = (
            early_ratio is not None
            and n3_pct >= self.min_n3_pct
            and early_ratio > self.early_n3_ratio_thresh
        )
        if not front_loaded:
            return None

        evidence = [
            f"N3 concentrated in the first third of the sleep period "
            f"({early_ratio:.0%} of all N3)"
        ]
        evidence_keys = ["front_loaded_n3"]
        confidence_components = [
            min(
                (early_ratio - self.early_n3_ratio_thresh)
                / (1 - self.early_n3_ratio_thresh),
                1.0,
            )
        ]

        # =====================================================
        # 2️⃣ Reduced REM vs population (one REM signal required)
        # =====================================================
        rem_total_pct = float(np.sum(hypnogram == self.rem_stage_label) / sleep_epochs)
        rem_reduction = None

        pop_rem_mean = (population_baseline or {}).get("rem_pct_mean")
        if pop_rem_mean is not None:
            rem_reduction = pop_rem_mean - rem_total_pct

            if rem_reduction > self.rem_reduction_thresh:
                evidence.append(f"Reduced REM share ({rem_total_pct:.0%} of sleep)")
                evidence_keys.append("reduced_rem")
                confidence_components.append(min(rem_reduction / 0.10, 1.0))

        # =====================================================
        # 3️⃣ Delayed REM latency
        # =====================================================
        rem_latency_minutes = self._compute_rem_latency(hypnogram)

        if (
            rem_latency_minutes is not None
            and rem_latency_minutes > self.rem_latency_thresh_min
        ):
            evidence.append(f"Delayed REM latency ({rem_latency_minutes:.1f} min)")
            evidence_keys.append("delayed_rem")
            confidence_components.append(
                min(
                    (rem_latency_minutes - self.rem_latency_thresh_min)
                    / self.rem_latency_thresh_min,
                    1.0,
                )
            )

        # =====================================================
        # FINAL DECISION
        # =====================================================
        if len(evidence_keys) < 2:
            return None  # front-loaded N3 without any REM signal

        confidence = float(np.mean(confidence_components))

        deep_sleep_continuity = None
        if features_df is not None and "deep_sleep_continuity" in features_df.columns:
            deep_sleep_continuity = float(features_df["deep_sleep_continuity"].iloc[0])

        return {
            "pattern": "SLEEP_RESTRICTION",
            "confidence": round(confidence, 3),
            "evidence": evidence,
            "evidence_keys": evidence_keys,
            "supporting_metrics": {
                "sleep_onset_latency_min": self._compute_sleep_onset_latency(hypnogram),
                "early_n3_ratio": early_ratio,
                "n3_total_pct": float(n3_pct),
                "rem_total_pct": rem_total_pct,
                "rem_reduction_vs_pop": rem_reduction,
                "rem_latency_min": rem_latency_minutes,
                "deep_sleep_continuity": deep_sleep_continuity,
            },
            "clinical_interpretation": (
                "Deep sleep concentrated early in the night together with "
                "reduced or delayed REM is consistent with elevated "
                "homeostatic sleep pressure, as seen after sleep restriction "
                "or in recovery sleep."
            ),
        }

    # ---------------------------------------------------------
    # HELPERS
    # ---------------------------------------------------------

    def _compute_sleep_onset_latency(
        self, hypnogram
    ) -> Optional[float]:

        for i, stage in enumerate(hypnogram):
            if stage != self.wake_stage_label:
                return (i * self.epoch_duration_sec) / 60.0
        return None

    def _compute_rem_latency(
        self, hypnogram
    ) -> Optional[float]:

        sleep_started = False
        sleep_start_idx = None

        for i, stage in enumerate(hypnogram):
            if not sleep_started and stage != self.wake_stage_label:
                sleep_started = True
                sleep_start_idx = i

            if sleep_started and stage == self.rem_stage_label:
                latency_epochs = i - sleep_start_idx
                return (latency_epochs * self.epoch_duration_sec) / 60.0

        return None
