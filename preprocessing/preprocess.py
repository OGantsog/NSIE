"""
Preprocessing module for Sleep-EDF dataset (PhysioNet).
Author: <your name>

Dependencies:
    pip install wfdb mne numpy pandas scipy
"""

import os
import numpy as np
import pandas as pd
import mne
from scipy.signal import butter, filtfilt
from src.io.load_edf import load_psg_edf, load_hypnogram_edf

# -------------------------------------------------------------
# 1. Sleep stage mapping
# -------------------------------------------------------------

SLEEP_STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,# Includes N3 & N4 if present
    "Sleep stage R": 4,
    "Sleep stage ?": -1
}

# PhysioNet annotation integers → simplified labels
HYP_MAPPING = {
    0: "W",
    1: "N1",
    2: "N2",
    3: "N3",
    4: "R",
}

# -------------------------------------------------------------
# 2. Band-pass filter
# -------------------------------------------------------------
def bandpass_filter(data, low=0.3, high=35, fs=100):
    """Butterworth band-pass filter."""
    b, a = butter(4, [low/(fs/2), high/(fs/2)], btype="band")
    return filtfilt(b, a, data)


# -------------------------------------------------------------
# 3. Load EDF (PSG + Hypnogram)
# -------------------------------------------------------------
def load_sleep_edf(psg_path, hyp_path):
    """Loads EEG from PSG and annotations from Hypnogram."""
    raw, sfreq = load_psg_edf(psg_path)
    ann = load_hypnogram_edf(hyp_path)
    raw.set_annotations(ann)
    return raw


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

        start_idx = start // 30
        end_idx = end // 30
        labels[start_idx:end_idx+1] = stage_id
    return labels


# -------------------------------------------------------------
# 5. Epoching (30-second windows)
# -------------------------------------------------------------
def epoch_signal(raw, target_channels=["EEG Fpz-Cz"], epoch_sec=30):
    """Extracts epochs for the selected channels."""
    fs = int(raw.info["sfreq"])
    samples_per_epoch = epoch_sec * fs

    # Pick channels
    raw.pick_channels(target_channels)
    data = raw.get_data()[0]  # first channel

    # Number of full epochs
    n_epochs = len(data) // samples_per_epoch
    data = data[: n_epochs * samples_per_epoch]

    X = data.reshape(n_epochs, samples_per_epoch)
    return X


# -------------------------------------------------------------
# 6. Preprocessing pipeline
# -------------------------------------------------------------
def preprocess_record(psg_path, hyp_path,
                      channel="EEG Fpz-Cz",
                      epoch_sec=30,
                      filter=True):

    """
    Returns X, y arrays:
        X = (n_epochs, samples_per_epoch)
        y = (n_epochs,)
    """

    raw = load_sleep_edf(psg_path, hyp_path)

    # Step 1: extract labels
    y = extract_stage_labels(raw)

    # Step 2: epoching
    X = epoch_signal(raw, target_channels=[channel], epoch_sec=epoch_sec)

    # Step 3: apply filtering
    if filter:
        fs = int(raw.info["sfreq"])
        for i in range(len(X)):
            X[i] = bandpass_filter(X[i], fs=fs)

    # Step 4: remove invalid labels
    valid_mask = y != -1
    X = X[valid_mask]
    y = y[valid_mask]

    return X, y


# -------------------------------------------------------------
# 7. Batch preprocessing (multiple subjects)
# -------------------------------------------------------------
def preprocess_all(subject_paths, channel="EEG Fpz-Cz"):
    """
    subject_paths = list of tuples: [(psg_path, hyp_path), ...]
    Returns:
        X_all, y_all
    """
    X_all, y_all = [], []

    for i, (psg, hyp) in enumerate(subject_paths):
        print(f"Processing {i+1}/{len(subject_paths)} → {os.path.basename(psg)}")
        X, y = preprocess_record(psg, hyp, channel=channel)
        X_all.append(X)
        y_all.append(y)

    return np.vstack(X_all), np.hstack(y_all)