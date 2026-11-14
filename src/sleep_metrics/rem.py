"""
REM sleep metrics.

This module defines simple, transparent REM-related metrics suitable for
single-night sleep quality analysis (Sprint 3).

Metrics implemented:
- REM latency: time from sleep onset to first REM epoch
- REM density (simple): proportion of REM epochs within REM periods

All metrics are hypnogram-based and intentionally conservative.
"""

from typing import Dict
import numpy as np

# Default stage encoding (must match upstream conventions)
WAKE = 0
REM = 4


def rem_latency(
    stages: np.ndarray,
    epoch_len_sec: int = 30,
) -> float:
    """
    Compute REM latency for a single night.

    REM latency is defined as the elapsed time between sleep onset
    (first non-wake epoch) and the first REM epoch.

    Parameters
    ----------
    stages : np.ndarray
        1D array of sleep stage labels per epoch
    epoch_len_sec : int, default=30
        Length of each epoch in seconds

    Returns
    -------
    latency_minutes : float
        REM latency in minutes. Returns np.nan if REM is not observed.
    """

    stages = np.asarray(stages).astype(int)

    if stages.ndim != 1:
        raise ValueError("stages must be a 1D array")

    # Identify sleep onset
    sleep_mask = stages != WAKE
    if not np.any(sleep_mask):
        return np.nan

    sleep_onset_idx = int(np.argmax(sleep_mask))

    # Identify first REM epoch after sleep onset
    rem_indices = np.where(stages[sleep_onset_idx:] == REM)[0]

    if len(rem_indices) == 0:
        return np.nan

    first_rem_idx = sleep_onset_idx + rem_indices[0]

    latency_sec = (first_rem_idx - sleep_onset_idx) * epoch_len_sec
    latency_minutes = latency_sec / 60.0

    return float(latency_minutes)


def rem_density(
    stages: np.ndarray,
) -> Dict[str, float]:
    """
    Compute a simple REM density proxy for a single night.

    REM density here is defined as the proportion of REM epochs relative
    to total sleep epochs, along with basic REM consolidation metrics.

    This is intentionally simple and explainable, not a surrogate for
    eye-movement-based REM density used in clinical PSG.

    Parameters
    ----------
    stages : np.ndarray
        1D array of sleep stage labels per epoch

    Returns
    -------
    metrics : dict
        Dictionary containing:
        - rem_fraction : fraction of sleep epochs spent in REM
        - rem_bout_count : number of REM bouts
        - mean_rem_bout_length_epochs : mean REM bout length (epochs)
    """

    stages = np.asarray(stages).astype(int)

    if stages.ndim != 1:
        raise ValueError("stages must be a 1D array")

    sleep_mask = stages != WAKE
    sleep_epochs = int(np.sum(sleep_mask))

    if sleep_epochs == 0:
        return {
            "rem_fraction": np.nan,
            "rem_bout_count": 0,
            "mean_rem_bout_length_epochs": np.nan,
        }

    # REM fraction
    rem_epochs = int(np.sum(stages == REM))
    rem_fraction = rem_epochs / sleep_epochs

    # REM bouts
    rem_bout_lengths = []
    current_bout = 0

    for s in stages:
        if s == REM:
            current_bout += 1
        else:
            if current_bout > 0:
                rem_bout_lengths.append(current_bout)
                current_bout = 0

    # Catch final bout
    if current_bout > 0:
        rem_bout_lengths.append(current_bout)

    rem_bout_count = len(rem_bout_lengths)
    mean_bout_length = (
        float(np.mean(rem_bout_lengths)) if rem_bout_lengths else np.nan
    )

    return {
        "rem_fraction": float(rem_fraction),
        "rem_bout_count": int(rem_bout_count),
        "mean_rem_bout_length_epochs": mean_bout_length,
    }
