"""
stages : 1D array-like
    Sleep stage labels per epoch (e.g. 30s epochs).
    Convention:
    0 = Wake
    1 = N1
    2 = N2
    3 = N3
    4 = REM
"""
import numpy as np

EPOCH_SEC = 30  # document once

def total_sleep_time(stages):
    """Total sleep time in minutes (excluding wake)."""
    stages = np.asarray(stages)
    sleep_epochs = np.sum(stages != 0)
    return sleep_epochs * EPOCH_SEC / 60


def waso(stages):
    """Wake After Sleep Onset (minutes), up to the final awakening."""
    stages = np.asarray(stages)

    # Find first and last sleep epochs
    sleep_idx = np.where(stages != 0)[0]
    if len(sleep_idx) == 0:
        return 0.0

    first_sleep, last_sleep = sleep_idx[0], sleep_idx[-1]
    waso_epochs = np.sum(stages[first_sleep:last_sleep + 1] == 0)
    return waso_epochs * EPOCH_SEC / 60


def sleep_efficiency(stages):
    """Sleep efficiency = TST / time in bed."""
    stages = np.asarray(stages)
    tst = np.sum(stages != 0)
    tib = len(stages)
    return tst / tib

