import numpy as np

EPOCH_SEC = 30

STAGE_MAPPING = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,  # map to N3
    "Sleep stage R": 4,
}

def annotations_to_stages(annotations, total_duration_sec):
    """
    Convert MNE Annotations to epoch-wise sleep stages.

    Parameters
    ----------
    annotations : mne.Annotations
        Sleep stage annotations.
    total_duration_sec : float
        Total recording duration in seconds.

    Returns
    -------
    stages : np.ndarray of int, shape (n_epochs,)
        Sleep stage per 30s epoch.
        0=Wake, 1=N1, 2=N2, 3=N3, 4=REM
    """

    n_epochs = int(np.floor(total_duration_sec / EPOCH_SEC))
    stages = np.zeros(n_epochs, dtype=int)  # default Wake

    for onset, duration, desc in zip(
        annotations.onset,
        annotations.duration,
        annotations.description,
    ):
        if desc not in STAGE_MAPPING:
            continue

        stage = STAGE_MAPPING[desc]

        start_epoch = int(onset // EPOCH_SEC)
        end_epoch = int((onset + duration) // EPOCH_SEC)

        stages[start_epoch:end_epoch] = stage

    return stages


SLEEP_STAGES = (1, 2, 3, 4)  # N1, N2, N3, REM


def sleep_period_bounds(stages, pad_epochs=60):
    """
    Epoch window around the scored sleep period.

    Sleep-EDF recordings run ~20+ hours with long wake stretches before
    and after the night. Following the MNE Sleep-EDF tutorial convention,
    the analysis window spans from `pad_epochs` before the first sleep
    epoch to `pad_epochs` after the last one (60 epochs = 30 min).

    Parameters
    ----------
    stages : array-like of int
        Epoch-wise stage labels (0=W, 1=N1, 2=N2, 3=N3, 4=REM; other
        values such as -1 for unscored are not counted as sleep).
    pad_epochs : int
        Epochs of padding kept on each side of the sleep period.

    Returns
    -------
    (start, end) : tuple of int
        Half-open epoch window [start, end), or None if no sleep is scored.
    """
    stages = np.asarray(stages)
    sleep_idx = np.flatnonzero(np.isin(stages, SLEEP_STAGES))
    if len(sleep_idx) == 0:
        return None

    start = max(0, int(sleep_idx[0]) - pad_epochs)
    end = min(len(stages), int(sleep_idx[-1]) + 1 + pad_epochs)
    return start, end
