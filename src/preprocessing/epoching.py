'''
Functionality
Convert continuous EEG → fixed-length epochs (30s)
Align epochs with hypnogram stages
Output:
X: epochs (n_epochs × n_channels × n_times)
y: stage labels (int or str)
'''
import numpy as np

SLEEP_STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,# Includes N3 & N4 if present
    "Sleep stage R": 4,
    "Sleep stage ?": -1
}
# -------------------------------------------------------------
# 4. Convert annotations → 30s labels
# -------------------------------------------------------------
def extract_stage_labels(raw, epoch_sec=30):
    """
    Returns sleep stage labels at 30-second resolution,
    matched to your epoch windows.
    """
    sfreq = raw.info["sfreq"]
    total_sec = int(raw.n_times / sfreq)
    n_epochs = total_sec // epoch_sec
    labels = np.full(n_epochs, -1)

    for ann in raw.annotations:
        desc = ann['description']
        if desc not in SLEEP_STAGE_MAP:
            continue
        stage_id = SLEEP_STAGE_MAP[desc]
        start = int(ann['onset'])
        end = int(ann['onset'] + ann['duration'])

        start_idx = start // epoch_sec
        end_idx = end // epoch_sec
        labels[start_idx:end_idx] = stage_id
    return labels


# -------------------------------------------------------------
# 5. Epoching (30-second windows)
# -------------------------------------------------------------
def epoch_signal(raw, target_channel=["EEG Fpz-Cz"], epoch_sec=30):
    """Extracts epochs for the selected channels."""
    fs = int(raw.info["sfreq"])
    samples_per_epoch = epoch_sec * fs

    # Read the selected channels without modifying the caller's Raw object
    data = raw.get_data(picks=target_channel)[0]  # first channel

    # Number of full epochs
    n_epochs = len(data) // samples_per_epoch
    data = data[: n_epochs * samples_per_epoch]

    X = data.reshape(n_epochs, samples_per_epoch)
    return X