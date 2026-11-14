import numpy as np

def detect_sleep_cycles(
    stages,
    epoch_length=30,
    min_rem_minutes=5,
    allowed_wake_epochs=2,
):
    """
    Detect sleep cycles from hypnogram stages.

    A sleep cycle is defined as a NREM period followed by a REM episode.

    Parameters
    ----------
    stages : array-like of str
        Sleep stages per epoch (e.g. ["W", "N1", "N2", "REM", ...]).
        Expected labels: {"W", "N1", "N2", "N3", "REM"}.
    epoch_length : int, optional
        Epoch duration in seconds (default = 30).
    min_rem_minutes : int, optional
        Minimum REM duration (in minutes) to count as a valid cycle.
    allowed_wake_epochs : int, optional
        Number of wake epochs allowed inside a cycle without breaking it.

    Returns
    -------
    cycles : list of dict
        Each dict contains:
        - cycle_id
        - start_epoch
        - end_epoch
        - rem_start_epoch
        - rem_end_epoch
        - duration_minutes
    """

    stages = np.asarray(stages)

    rem_min_epochs = int((min_rem_minutes * 60) / epoch_length)

    cycles = []
    cycle_id = 1

    in_nrem = False
    nrem_start = None
    wake_counter = 0

    i = 0
    while i < len(stages):
        stage = stages[i]

        # -------------------------
        # Start NREM block
        # -------------------------
        if stage in {1, 2, 3} and not in_nrem:
            in_nrem = True
            nrem_start = i
            wake_counter = 0

        # -------------------------
        # Wake handling inside sleep
        # -------------------------
        if in_nrem and stage == 0:
            wake_counter += 1
            if wake_counter > allowed_wake_epochs:
                in_nrem = False
                nrem_start = None
            i += 1
            continue

        # -------------------------
        # REM detection
        # -------------------------
        if in_nrem and stage == 4:
            rem_start = i

            # count continuous REM
            j = i
            while j < len(stages) and stages[j] == 4:
                j += 1

            rem_length = j - rem_start

            if rem_length >= rem_min_epochs:
                start_epoch = nrem_start
                end_epoch = j - 1

                cycles.append(
                    {
                        "cycle_id": cycle_id,
                        "start_epoch": start_epoch,
                        "end_epoch": end_epoch,
                        "rem_start_epoch": rem_start,
                        "rem_end_epoch": j - 1,
                        "duration_minutes": (end_epoch - start_epoch + 1)
                        * epoch_length
                        / 60,
                    }
                )

                cycle_id += 1

            # reset after REM
            in_nrem = False
            nrem_start = None
            i = j
            continue

        i += 1

    return cycles