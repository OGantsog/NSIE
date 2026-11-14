"""
Deep sleep (N3) continuity metrics.

This module defines interpretable deep sleep quality metrics focused on
continuity and consolidation of N3 sleep. These metrics move beyond total
N3 duration and aim to quantify restorative sleep quality.

Sprint 3 scope:
- Single-night, hypnogram-based metrics
- Transparent definitions
"""

from typing import Dict
import numpy as np

# Default stage encoding (must match upstream conventions)
WAKE = 0
N3 = 3


def deep_sleep_continuity(
    stages: np.ndarray,
    epoch_len_sec: int = 30,
) -> Dict[str, float]:
    """
    Compute deep sleep (N3) continuity metrics for a single night.

    Parameters
    ----------
    stages : np.ndarray
        1D array of sleep stage labels per epoch
        (e.g., Wake=0, N1=1, N2=2, N3=3, REM=4)
    epoch_len_sec : int, default=30
        Length of each epoch in seconds

    Returns
    -------
    metrics : dict
        Dictionary containing:
        - total_n3_minutes
        - n3_fraction_of_sleep
        - longest_n3_bout_minutes
        - mean_n3_bout_minutes
        - n3_bout_count
    """

    stages = np.asarray(stages).astype(int)

    if stages.ndim != 1:
        raise ValueError("stages must be a 1D array")

    sleep_mask = stages != WAKE
    sleep_epochs = int(np.sum(sleep_mask))

    if sleep_epochs == 0:
        raise ValueError("No sleep epochs detected")

    # --------------------------------------------------
    # Total N3 duration
    # --------------------------------------------------
    n3_epochs = int(np.sum(stages == N3))
    total_n3_minutes = n3_epochs * epoch_len_sec / 60.0

    n3_fraction_of_sleep = n3_epochs / sleep_epochs

    # --------------------------------------------------
    # N3 bout analysis
    # --------------------------------------------------
    n3_bout_lengths = []
    current_bout = 0

    for s in stages:
        if s == N3:
            current_bout += 1
        else:
            if current_bout > 0:
                n3_bout_lengths.append(current_bout)
                current_bout = 0

    # Catch final bout
    if current_bout > 0:
        n3_bout_lengths.append(current_bout)

    if n3_bout_lengths:
        longest_n3_bout_minutes = (
            max(n3_bout_lengths) * epoch_len_sec / 60.0
        )
        mean_n3_bout_minutes = (
            float(np.mean(n3_bout_lengths)) * epoch_len_sec / 60.0
        )
        n3_bout_count = int(len(n3_bout_lengths))
    else:
        longest_n3_bout_minutes = 0.0
        mean_n3_bout_minutes = 0.0
        n3_bout_count = 0

    return {
        "total_n3_minutes": float(total_n3_minutes),
        "n3_fraction_of_sleep": float(n3_fraction_of_sleep),
        "longest_n3_bout_minutes": float(longest_n3_bout_minutes),
        "mean_n3_bout_minutes": float(mean_n3_bout_minutes),
        "n3_bout_count": n3_bout_count,
    }
