"""
Transition Anomaly Detection
Sprint 4 — Insight Engine

Detects unexpected neurophysiological behavior
based on stage transitions:

- z-score spikes of transition probabilities vs a population baseline
  (only when one is supplied)
- implausible epoch-to-epoch transitions (default W -> N3, N3 -> REM),
  counted in the expert-scored hypnogram. HMM smoothing forbids these
  transitions by construction, so counting them on smoothed stages would
  never find any.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Sequence, Tuple

STAGE_NAMES = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}
DEFAULT_IMPLAUSIBLE = ((0, 3), (3, 4))  # W -> N3, N3 -> REM


class TransitionAnomalyDetector:

    def __init__(
        self,
        z_thresh: float = 3.0,
        implausible_transitions: Sequence[Tuple[int, int]] = DEFAULT_IMPLAUSIBLE,
    ):
        self.z_thresh = z_thresh
        self.implausible_transitions = [tuple(t) for t in implausible_transitions]

        # Populated by detect() when a population baseline is supplied:
        # "<from>_TO_<to>" -> z-score
        self.z_scores: Dict[str, float] = {}

    # ---------------------------------------------------------
    # PUBLIC API
    # ---------------------------------------------------------

    def detect(
        self,
        trans_matrix: pd.DataFrame,
        population_trans_mean: Optional[pd.DataFrame] = None,
        population_trans_std: Optional[pd.DataFrame] = None,
        transition_counts: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        Parameters
        ----------
        trans_matrix : array-like
            Normalized transition matrix (used for z-score anomalies).
        population_trans_mean, population_trans_std : array-like, optional
            Population baseline; z-score anomalies are skipped without it.
        transition_counts : array-like, optional
            Raw transition counts (normalize=False) from the expert-scored
            hypnogram; implausible transitions are skipped without it.
        """

        anomalies = []
        self.z_scores = {}

        if population_trans_mean is not None and population_trans_std is not None:
            anomalies.extend(
                self._zscore_anomalies(
                    trans_matrix,
                    population_trans_mean,
                    population_trans_std,
                )
            )

        if transition_counts is not None:
            anomalies.extend(self._implausible_transition_anomalies(transition_counts))

        return anomalies

    # ---------------------------------------------------------
    # Z-SCORE ANOMALIES
    # ---------------------------------------------------------

    def _zscore_anomalies(
        self,
        trans: pd.DataFrame,
        pop_mean: pd.DataFrame,
        pop_std: pd.DataFrame,
    ) -> List[Dict[str, Any]]:

        anomalies = []

        trans_df = pd.DataFrame(trans)
        pop_mean = pd.DataFrame(pop_mean)
        pop_std = pd.DataFrame(pop_std)
        for from_stage in trans_df.index:
            for to_stage in trans_df.columns:

                value = trans_df.loc[from_stage, to_stage]
                mean = pop_mean.loc[from_stage, to_stage]
                std = pop_std.loc[from_stage, to_stage] + 1e-6

                z = (value - mean) / std
                self.z_scores[f"{from_stage}_TO_{to_stage}"] = float(z)

                if abs(z) > self.z_thresh:
                    anomalies.append(
                        {
                            "anomaly": f"{from_stage}_TO_{to_stage}_ZSPIKE",
                            "z_score": float(round(z, 2)),
                            "transition_value": float(value),
                            "population_mean": float(mean),
                            "clinical_interpretation": (
                                "Transition probability deviates significantly "
                                "from population baseline."
                            ),
                        }
                    )

        return anomalies

    # ---------------------------------------------------------
    # IMPLAUSIBLE TRANSITIONS (counted in expert scoring)
    # ---------------------------------------------------------

    def _implausible_transition_anomalies(
        self,
        counts: np.ndarray,
    ) -> List[Dict[str, Any]]:

        anomalies = []
        counts = np.asarray(counts)
        for from_stage, to_stage in self.implausible_transitions:
            if max(from_stage, to_stage) >= counts.shape[0]:
                continue
            n = int(counts[from_stage, to_stage])
            if n == 0:
                continue

            row_total = counts[from_stage].sum()
            from_name = STAGE_NAMES.get(from_stage, str(from_stage))
            to_name = STAGE_NAMES.get(to_stage, str(to_stage))
            anomalies.append(
                {
                    "anomaly": f"{from_name}_TO_{to_name}_IMPLAUSIBLE",
                    "from_stage": int(from_stage),
                    "to_stage": int(to_stage),
                    "count": n,
                    "transition_value": float(n / row_total) if row_total else None,
                    "clinical_interpretation": (
                        "This stage transition is physiologically unusual "
                        "epoch-to-epoch; it may reflect scoring choices or "
                        "brief, unscored intermediate stages."
                    ),
                }
            )

        return anomalies
