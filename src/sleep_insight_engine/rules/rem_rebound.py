"""
REM Rebound Detection Rule
Sprint 4 — Insight Engine

Clinical idea:
REM rebound is characterized by a larger-than-usual share of REM sleep
together with a short REM latency (REM appearing soon after sleep onset).

More REM late in the night than early, and REM growing across cycles, are
reported as supporting metrics only: normal sleep shows both.

This module operates on:
- smoothed hypnogram (Sprint 2)
- cycle boundaries (Sprint 2)
- population baselines (rem_pct_mean / rem_pct_std, fractions of sleep)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


class REMReboundRule:
    """
    Detects REM rebound pattern using interpretable rules.

    Parameters
    ----------
    rem_stage_label : int or str
        Label used for REM in hypnogram_smooth (project convention: 4).
    wake_stage_label : int or str
        Label used for Wake in hypnogram_smooth (project convention: 0).
    late_fraction : float
        Fraction of the sleep period considered "late night"
        (supporting metric only).
    min_rem_z : float
        Required: REM share of sleep at least this many population SDs
        above the population mean.
    max_rem_latency_min : float
        Required: REM latency (sleep onset to first REM) below this.
    epoch_duration_sec : int
        Epoch length in seconds.
    """

    def __init__(
        self,
        rem_stage_label=4,
        wake_stage_label=0,
        late_fraction: float = 1/3,
        min_rem_z: float = 1.0,
        max_rem_latency_min: float = 60.0,
        epoch_duration_sec: int = 30,
    ):
        self.rem_stage_label = rem_stage_label
        self.wake_stage_label = wake_stage_label
        self.late_fraction = late_fraction
        self.min_rem_z = min_rem_z
        self.max_rem_latency_min = max_rem_latency_min
        self.epoch_duration_sec = epoch_duration_sec

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def evaluate(
        self,
        features_df: pd.DataFrame,
        hypnogram_smooth: pd.Series,
        cycles_df: Optional[pd.DataFrame] = None,
        trans_matrix: Optional[pd.DataFrame] = None,
        population_baseline: Optional[Dict[str, float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Evaluate REM rebound rule.

        Returns
        -------
        dict or None
            Pattern dictionary if REM rebound detected.
        """

        hypnogram_smooth = pd.Series(np.asarray(hypnogram_smooth))
        rem_mask = hypnogram_smooth == self.rem_stage_label

        if rem_mask.sum() == 0:
            return None  # No REM present

        population_baseline = population_baseline or {}
        pop_mean = population_baseline.get("rem_pct_mean")
        pop_std = population_baseline.get("rem_pct_std")
        if pop_mean is None or pop_std is None:
            return None  # Required comparison is not possible

        # Sleep period: first to last non-wake epoch
        sleep_idx = np.flatnonzero(hypnogram_smooth != self.wake_stage_label)
        sleep_start, sleep_end = sleep_idx[0], sleep_idx[-1] + 1
        sleep_rem = rem_mask.iloc[sleep_start:sleep_end]

        # REM as a fraction of total sleep (matches population baselines)
        rem_total = rem_mask.sum() / len(sleep_idx)
        z_score = (rem_total - pop_mean) / (pop_std + 1e-6)

        first_rem = int(np.argmax(rem_mask.to_numpy()))
        rem_latency = (first_rem - sleep_start) * self.epoch_duration_sec / 60.0

        # -----------------------------------------------------
        # Supporting metrics (normal sleep shows these too)
        # -----------------------------------------------------
        late_start = int(len(sleep_rem) * (1 - self.late_fraction))
        rem_late = sleep_rem.iloc[late_start:].mean()
        rem_early = sleep_rem.iloc[:late_start].mean()
        rem_cycle_trend = self._cycle_trend(rem_mask, cycles_df)

        # -----------------------------------------------------
        # Required evidence
        # -----------------------------------------------------
        if z_score < self.min_rem_z or rem_latency >= self.max_rem_latency_min:
            return None

        evidence = [
            f"REM {rem_total:.0%} of sleep, above the population mean "
            f"(z={z_score:.2f})",
            f"Short REM latency ({rem_latency:.1f} min)",
        ]
        confidence_components = [
            min(z_score / 3.0, 1.0),
            min(
                (self.max_rem_latency_min - rem_latency) / self.max_rem_latency_min,
                1.0,
            ),
        ]
        confidence = float(np.mean(confidence_components))

        return {
            "pattern": "REM_REBOUND",
            "confidence": round(confidence, 3),
            "evidence": evidence,
            "evidence_keys": ["elevated_rem", "short_rem_latency"],
            "supporting_metrics": {
                "rem_total_pct": float(rem_total),
                "rem_z_score": float(z_score),
                "rem_latency_min": float(rem_latency),
                "rem_late_pct": float(rem_late),
                "rem_early_pct": float(rem_early),
                "rem_cycle_trend": rem_cycle_trend,
            },
            "clinical_interpretation": (
                "A larger-than-usual share of REM combined with REM appearing "
                "soon after sleep onset resembles the REM rebound pattern "
                "described after REM deprivation or recovery sleep."
            ),
        }

    # ---------------------------------------------------------
    # Helper: slope of REM proportion across cycles
    # ---------------------------------------------------------
    def _cycle_trend(self, rem_mask, cycles_df) -> Optional[float]:
        if cycles_df is None or "cycle_id" not in cycles_df.columns:
            return None

        cycle_rem = []
        for _, cycle in cycles_df.sort_values("cycle_id").iterrows():
            start = int(cycle["start_epoch"])
            end = int(cycle["end_epoch"]) + 1  # end_epoch is inclusive
            cycle_rem.append(rem_mask.iloc[start:end].mean())

        if len(cycle_rem) < 2:
            return None
        return float(np.polyfit(np.arange(len(cycle_rem)), cycle_rem, 1)[0])
