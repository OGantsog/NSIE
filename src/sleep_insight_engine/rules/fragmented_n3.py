"""
Fragmented N3 Detection Rule
Sprint 4 — Insight Engine

Clinical idea:
Deep sleep (N3) is present but unstable or frequently interrupted.

This rule evaluates:
- N3 total duration (must be present)
- N3 episode count and mean duration (evidence)

The whole-night fragmentation index and the N3 exit rate
(N3 -> N2 or N3 -> Wake) are reported as supporting metrics: the first is
not N3-specific and the second is roughly 1 / mean N3 episode length.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional


class FragmentedN3Rule:
    """
    Detects fragmented deep sleep (N3).

    Parameters
    ----------
    n3_stage_label : str or int
        Label used for N3 in hypnogram_smooth (project convention: 3).
    n2_stage_label, wake_stage_label : str or int
        Labels for N2 and Wake, used to read N3 exit transitions.
    min_n3_pct : float
        Minimum N3 share of total sleep required to evaluate fragmentation.
    short_episode_threshold : float
        Mean N3 episode length (epochs) below this value
        considered unstable.
    """

    def __init__(
        self,
        n3_stage_label=3,
        n2_stage_label=2,
        wake_stage_label=0,
        min_n3_pct: float = 0.10,
        short_episode_threshold: float = 4,
    ):
        self.n3_stage_label = n3_stage_label
        self.n2_stage_label = n2_stage_label
        self.wake_stage_label = wake_stage_label
        self.min_n3_pct = min_n3_pct
        self.short_episode_threshold = short_episode_threshold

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
        Evaluate fragmented N3 rule.

        Returns
        -------
        dict or None
        """

        hypnogram_smooth = np.asarray(hypnogram_smooth)
        n3_mask = hypnogram_smooth == self.n3_stage_label
        # N3 as a fraction of total sleep, not of the whole recording
        sleep_epochs = np.sum(hypnogram_smooth != self.wake_stage_label)
        n3_total_pct = n3_mask.sum() / sleep_epochs if sleep_epochs else 0.0

        if n3_total_pct < self.min_n3_pct:
            return None  # Not enough N3 to evaluate fragmentation

        # -----------------------------------------------------
        # Evidence: N3 episode instability
        # -----------------------------------------------------
        n3_episodes = self._extract_stage_episodes(hypnogram_smooth)
        episode_lengths = [end - start for start, end in n3_episodes]
        mean_episode_len = float(np.mean(episode_lengths))

        if mean_episode_len >= self.short_episode_threshold:
            return None

        evidence = [
            f"Short mean N3 episode length ({mean_episode_len:.1f} epochs "
            f"across {len(n3_episodes)} episodes)"
        ]
        confidence = min(
            (self.short_episode_threshold - mean_episode_len)
            / self.short_episode_threshold,
            1.0,
        )

        # -----------------------------------------------------
        # Supporting metrics
        # -----------------------------------------------------
        frag_index = None
        if features_df is not None and "fragmentation_index" in features_df.columns:
            frag_index = float(features_df["fragmentation_index"].iloc[0])

        return {
            "pattern": "FRAGMENTED_N3",
            "confidence": round(float(confidence), 3),
            "evidence": evidence,
            "evidence_keys": ["short_n3_episodes"],
            "supporting_metrics": {
                "n3_total_pct": float(n3_total_pct),
                "n3_episode_count": len(n3_episodes),
                "mean_n3_episode_length": mean_episode_len,
                "n3_exit_rate": self._exit_rate(trans_matrix),
                "fragmentation_index": frag_index,
            },
            "clinical_interpretation": (
                "Deep sleep (N3) made up a normal share of sleep but occurred "
                "in short episodes, i.e. it was frequently interrupted."
            ),
        }

    # ---------------------------------------------------------
    # Helper: N3 -> N2 plus N3 -> Wake transition probability
    # ---------------------------------------------------------
    def _exit_rate(self, trans_matrix) -> Optional[float]:
        if trans_matrix is None:
            return None
        try:
            if isinstance(trans_matrix, pd.DataFrame):
                n3_to_wake = trans_matrix.loc[self.n3_stage_label, self.wake_stage_label]
                n3_to_n2 = trans_matrix.loc[self.n3_stage_label, self.n2_stage_label]
            else:
                T = np.asarray(trans_matrix)
                n3_to_wake = T[self.n3_stage_label, self.wake_stage_label]
                n3_to_n2 = T[self.n3_stage_label, self.n2_stage_label]
        except (KeyError, IndexError):
            return None
        return float(n3_to_wake + n3_to_n2)

    # ---------------------------------------------------------
    # Helper: Extract contiguous N3 episodes
    # ---------------------------------------------------------
    def _extract_stage_episodes(
        self, hypnogram
    ):
        """
        Returns list of (start_idx, end_idx) for contiguous N3 segments.
        """
        episodes = []
        in_episode = False
        start = None

        for i, stage in enumerate(hypnogram):
            if stage == self.n3_stage_label and not in_episode:
                in_episode = True
                start = i
            elif stage != self.n3_stage_label and in_episode:
                episodes.append((start, i))
                in_episode = False

        if in_episode:
            episodes.append((start, len(hypnogram)))

        return episodes
