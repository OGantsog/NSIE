"""
Insight Engine
Sprint 4 — Insight Engine

Coordinates rule evaluation and anomaly detection.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.analysis.transitions import transition_matrix
from .anomaly_detection import DEFAULT_IMPLAUSIBLE
from .rules.rem_rebound import REMReboundRule
from .rules.fragmented_n3 import FragmentedN3Rule
from .rules.sleep_restriction import SleepRestrictionRule
from .anomaly_detection import TransitionAnomalyDetector


class InsightEngine:

    def __init__(
        self,
        features_df: pd.DataFrame,
        hypnogram_smooth: pd.Series,
        trans_matrix: pd.DataFrame,
        cycles_df: Optional[pd.DataFrame] = None,
        population_baseline: Optional[Dict[str, Any]] = None,
        raw_hypnogram: Optional[np.ndarray] = None,
        rule_params: Optional[Dict[str, Dict[str, Any]]] = None,
        implausible_transitions: Sequence[Tuple[int, int]] = DEFAULT_IMPLAUSIBLE,
    ):
        """
        raw_hypnogram : expert-scored stages (before smoothing), used to
            count implausible transitions. Without it, that check is skipped.
        rule_params : {rule class name: constructor kwargs}, e.g.
            src.config.RULE_PARAMS. Rules use their own defaults otherwise.
        """
        self.features_df = features_df
        self.hypnogram_smooth = hypnogram_smooth
        self.trans_matrix = trans_matrix
        self.cycles_df = cycles_df
        self.population_baseline = population_baseline or {}
        self.raw_hypnogram = raw_hypnogram

        rule_params = rule_params or {}
        self.rules = [
            rule_cls(**rule_params.get(rule_cls.__name__, {}))
            for rule_cls in (REMReboundRule, FragmentedN3Rule, SleepRestrictionRule)
        ]

        self.anomaly_detector = TransitionAnomalyDetector(
            implausible_transitions=implausible_transitions
        )

        # Populated by run(): rule class name -> pattern dict or None
        self.rule_outputs: Dict[str, Optional[Dict[str, Any]]] = {}

    # ---------------------------------------------------------
    # RUN ENGINE
    # ---------------------------------------------------------

    def run(self) -> Dict[str, Any]:

        detected_patterns: List[Dict[str, Any]] = []
        self.rule_outputs = {}

        # ------------------------------
        # 1️⃣ Rule-based pattern detection
        # ------------------------------
        for rule in self.rules:
            result = rule.evaluate(
                features_df=self.features_df,
                hypnogram_smooth=self.hypnogram_smooth,
                cycles_df=self.cycles_df,
                trans_matrix=self.trans_matrix,
                population_baseline=self.population_baseline,
            )
            self.rule_outputs[type(rule).__name__] = result

            if result is not None:
                detected_patterns.append(result)

        # ------------------------------
        # 2️⃣ Transition anomalies
        # ------------------------------
        anomalies = self.anomaly_detector.detect(
            trans_matrix=self.trans_matrix,
            population_trans_mean=self.population_baseline.get(
                "transition_mean"
            ),
            population_trans_std=self.population_baseline.get(
                "transition_std"
            ),
            transition_counts=(
                transition_matrix(self.raw_hypnogram, normalize=False)
                if self.raw_hypnogram is not None
                else None
            ),
        )

        # ------------------------------
        # 3️⃣ Final structured output
        # ------------------------------
        return {
            "patterns_detected": detected_patterns,
            "transition_anomalies": anomalies,
            "num_patterns": len(detected_patterns),
            "num_anomalies": len(anomalies),
        }
