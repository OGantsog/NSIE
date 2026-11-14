"""
artifact_removal.py
Lightweight artifact removal module for Sleep-EDF preprocessing.

Includes:
- Band-pass filtering
- Notch filtering
- Epoch-level artifact detection (amplitude + z-score)
- Combined cleaner class
"""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

# -----------------------------
# Filtering utilities
# -----------------------------

def bandpass_filter(signal, low=0.3, high=35, fs=100):
    """
    Apply a 4th-order Butterworth band-pass filter.
    """
    b, a = butter(4, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b, a, signal)

def notch_filter(signal, fs=100, freq=50, Q=30):
    """
    Apply a notch filter (50 or 60 Hz depending on region).
    """
    b, a = iirnotch(freq/(fs/2), Q)
    return filtfilt(b, a, signal)

# -----------------------------
# Epoch-level artifact detection
# -----------------------------

def detect_bad_epochs_amplitude(epoch_signal, threshold=400e-6):
    """
    Detect epochs with excessive amplitude.
    threshold: amplitude in volts (400 µV default).
    epoch_signal: shape (n_epochs, epoch_len)
    Returns boolean mask: True = bad
    """
    return np.max(np.abs(epoch_signal), axis=1) > threshold

def detect_bad_epochs_zscore(epoch_signal, z_thresh=5):
    """
    Detect noisy epochs using z-scored STD.
    Returns boolean mask: True = bad
    """
    epoch_std = np.std(epoch_signal, axis=1)
    z = (epoch_std - epoch_std.mean()) / epoch_std.std()
    return z > z_thresh

# -----------------------------
# Combined Artifact Remover Class
# -----------------------------

class ArtifactRemover:
    def __init__(self, fs=100, amp_thresh=400e-6, z_thresh=5, notch_freq=50):
        self.fs = fs
        self.amp_thresh = amp_thresh
        self.z_thresh = z_thresh
        self.notch_freq = notch_freq

    def clean_signal(self, signal):
        """
        Clean raw continuous EEG before epoching.
        """
        signal = bandpass_filter(signal, fs=self.fs)
        signal = notch_filter(signal, fs=self.fs, freq=self.notch_freq)
        return signal

    def clean_epochs(self, epoch_signal, labels):
        """
        Clean epoch-level data.
        Returns:
            cleaned_epochs, cleaned_labels, bad_mask
        """
        bad_amp = detect_bad_epochs_amplitude(epoch_signal, self.amp_thresh)
        bad_z = detect_bad_epochs_zscore(epoch_signal, self.z_thresh)

        bad_mask = bad_amp | bad_z

        return epoch_signal[~bad_mask], labels[~bad_mask], bad_mask

# -----------------------------
# End of module
# -----------------------------
