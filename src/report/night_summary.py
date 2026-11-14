"""
Night Summary Report

This module aggregates all Sprint 3 sleep quality features into a single
interpretable per-night summary. It acts as the interface layer between
raw sleep staging outputs and downstream analytics, dashboards, or reports.

Sprint 3 scope:
- Single-night summaries
- No population normalization
- Transparent, inspectable metrics
"""

from typing import Dict, Any
import numpy as np

from src.sleep_metrics.fragmentation import fragmentation_index
from src.analysis.transitions import transition_matrix
from src.sleep_metrics.deep_sleep import deep_sleep_continuity
from src.sleep_metrics.rem import rem_latency, rem_density


def night_summary(
    stages: np.ndarray,
    epoch_len_sec: int = 30,
    lights_off_epoch: int = 0,
) -> Dict[str, Any]:
    """
    Generate a complete single-night sleep quality summary.

    Parameters
    ----------
    stages : np.ndarray
        1D array of sleep stage labels per epoch
    epoch_len_sec : int, default=30
        Epoch duration in seconds
    lights_off_epoch : int, default=0
        Index corresponding to lights-off / start of sleep opportunity

    Returns
    -------
    summary : dict
        Nested dictionary containing sleep quality metrics
    """

    stages = np.asarray(stages).astype(int)

    # ------------------------------
    # Core metrics
    # ------------------------------
    fragmentation = fragmentation_index(stages)
    transitions = transition_matrix(stages)
    deep_sleep = deep_sleep_continuity(stages, epoch_len_sec)
    rem_lat = rem_latency(stages, epoch_len_sec)
    rem_den = rem_density(stages)

    # ------------------------------
    # Assemble report
    # ------------------------------
    summary = {
        "sleep_architecture": {
            "total_epochs": int(len(stages)),
            "epoch_length_sec": epoch_len_sec,
        },
        "fragmentation": fragmentation,
        "stage_transitions": {
            "matrix": transitions.tolist(),
        },
        "deep_sleep": deep_sleep,
        "rem": {
            "rem_latency_minutes": rem_lat,
            "rem_density": rem_den,
        },
    }

    return summary
