"""
Sleep fragmentation metrics.

This module defines a transparent, hypnogram-based sleep fragmentation index
suitable for single-night sleep quality analysis (Sprint 3).

Fragmentation captures how often sleep is interrupted or unstable, combining:
1) Awakenings per hour
2) Stage transition rate per hour
3) Wake After Sleep Onset (WASO)

All metrics are derived solely from sleep stage sequences and make no
clinical diagnostic claims.
"""

from typing import Dict
import numpy as np

# Default stage encoding (can be adapted upstream)
WAKE = 0


def fragmentation_index(
    stages: np.ndarray,
    epoch_len_sec: int = 30,
    w_awakenings: float = 0.4,
    w_switches: float = 0.4,
    w_waso: float = 0.2,
) -> Dict[str, float]:
    """
    Compute a composite sleep fragmentation index for a single night.

    Parameters
    ----------
    stages : np.ndarray
        1D array of sleep stage labels per epoch
        (e.g., Wake=0, N1=1, N2=2, N3=3, REM=4)
    epoch_len_sec : int, default=30
        Length of each epoch in seconds
    w_awakenings : float
        Weight for awakenings per hour
    w_switches : float
        Weight for stage switch rate per hour
    w_waso : float
        Weight for WASO (hours)

    Returns
    -------
    metrics : dict
        Dictionary containing:
        - fragmentation_index
        - awakenings_per_hour
        - awakenings (count of sleep -> wake transitions)
        - stage_switches_per_hour
        - waso_minutes
        - total_sleep_time_hours
    """

    stages = np.asarray(stages).astype(int)

    if stages.ndim != 1:
        raise ValueError("stages must be a 1D array")

    # Identify sleep epochs
    sleep_mask = stages != WAKE
    sleep_epochs = int(np.sum(sleep_mask))

    if sleep_epochs == 0:
        raise ValueError("No sleep epochs detected")

    total_sleep_time_hours = sleep_epochs * epoch_len_sec / 3600.0

    # --------------------------------------------------
    # 1. Awakenings (sleep -> wake transitions)
    # --------------------------------------------------
    awakenings = 0
    for i in range(1, len(stages)):
        if stages[i] == WAKE and stages[i - 1] != WAKE:
            awakenings += 1

    awakenings_per_hour = awakenings / total_sleep_time_hours

    # --------------------------------------------------
    # 2. Stage transition rate (excluding W -> W)
    # --------------------------------------------------
    switches = 0
    for i in range(1, len(stages)):
        if stages[i] != stages[i - 1]:
            if not (stages[i] == WAKE and stages[i - 1] == WAKE):
                switches += 1

    stage_switches_per_hour = switches / total_sleep_time_hours

    # --------------------------------------------------
    # 3. Wake After Sleep Onset (WASO)
    # --------------------------------------------------
    # Sleep period: first sleep epoch to final awakening
    sleep_idx = np.flatnonzero(sleep_mask)
    first_sleep_idx, last_sleep_idx = int(sleep_idx[0]), int(sleep_idx[-1])

    waso_epochs = int(np.sum(stages[first_sleep_idx:last_sleep_idx + 1] == WAKE))
    waso_minutes = waso_epochs * epoch_len_sec / 60.0
    waso_hours = waso_minutes / 60.0

    # --------------------------------------------------
    # Composite fragmentation index
    # --------------------------------------------------
    fragmentation = (
        w_awakenings * awakenings_per_hour
        + w_switches * stage_switches_per_hour
        + w_waso * waso_hours
    )

    return {
        "fragmentation_index": float(fragmentation),
        "awakenings_per_hour": float(awakenings_per_hour),
        "awakenings": int(awakenings),
        "stage_switches_per_hour": float(stage_switches_per_hour),
        "waso_minutes": float(waso_minutes),
        "total_sleep_time_hours": float(total_sleep_time_hours),
    }
