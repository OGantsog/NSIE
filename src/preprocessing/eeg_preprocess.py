"""
EEG preprocessing utilities for Sleep-EDF data.

This module implements a transparent, reproducible EEG preprocessing
pipeline suitable for sleep analysis and NIW research evidence.

Pipeline:
1. Channel selection (EEG only)
2. Band-pass filtering
3. Notch filtering (line noise)
4. Resampling
5. Simple artifact rejection (amplitude threshold)

Author: <your name>
"""

from typing import List, Optional
import numpy as np
import mne


def select_eeg_channels(
    raw: mne.io.BaseRaw,
    exclude: Optional[List[str]] = None
) -> mne.io.BaseRaw:
    """
    Select EEG channels only.

    Parameters
    ----------
    raw : mne.io.BaseRaw - Raw MNE object.
    exclude : list of str, optional - Channel names to exclude.

    Returns
    -------
    raw_eeg : mne.io.BaseRaw -  Raw object with EEG channels only.
    """
    # Sleep-EDF EDFs type every channel (EOG, EMG, resp, temp, event marker)
    # as "eeg", so pick_types alone is not enough: select by channel name.
    exclude = set(exclude or []) | set(raw.info["bads"])
    picks = [
        ch for ch in raw.ch_names
        if ch.upper().startswith("EEG") and ch not in exclude
    ]
    if not picks:
        picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
    return raw.copy().pick(picks)


def bandpass_filter(
    raw: mne.io.BaseRaw,
    l_freq: float = 0.3,
    h_freq: float = 35.0
) -> mne.io.BaseRaw:
    """
    Apply band-pass filtering to EEG.

    Typical sleep EEG band: 0.3–35 Hz.

    Parameters
    ----------
    raw : mne.io.BaseRaw
    l_freq : float - Low cutoff frequency.
    h_freq : float - High cutoff frequency.

    Returns
    -------
    raw_filt : mne.io.BaseRaw
    """
    return raw.copy().filter(
        l_freq=l_freq,
        h_freq=h_freq,
        fir_design="firwin",
        verbose=False
    )


def notch_filter(
    raw: mne.io.BaseRaw,
    freqs: List[float] = [50.0, 60.0]
) -> mne.io.BaseRaw:
    """
    Remove power-line noise using notch filtering.

    Parameters
    ----------
    raw : mne.io.BaseRaw
    freqs : list of float -  Frequencies to notch filter.

    Returns
    -------
    raw_notched : mne.io.BaseRaw
    """
    nyquist = raw.info["sfreq"] / 2
    valid_freqs = [f for f in freqs if f < nyquist - 1.0]

    if not valid_freqs:
        return raw  # ← FIX

    return raw.copy().notch_filter(
        freqs=valid_freqs,
        fir_design="firwin",
        verbose=False
    )


def resample(
    raw: mne.io.BaseRaw,
    sfreq: float = 100.0
) -> mne.io.BaseRaw:
    """
    Resample EEG to target sampling frequency.

    100 Hz is sufficient for sleep spectral analysis
    while reducing computational load.

    Parameters
    ----------
    raw : mne.io.BaseRaw
    sfreq : float -  Target sampling frequency.

    Returns
    -------
    raw_rs : mne.io.BaseRaw
    """
    return raw.copy().resample(
        sfreq=sfreq,
        npad="auto",
        verbose=False
    )


#def reject_artifacts(
#    raw: mne.io.BaseRaw,
#    threshold_uv: float = 500.0
#) -> mne.io.BaseRaw:
    """
    Reject high-amplitude artifacts using a simple threshold.

    This is a conservative artifact rejection step to remove
    gross motion or electrode pop artifacts.

    Parameters
    ----------
    raw : mne.io.BaseRaw
    threshold_uv : float -  Peak-to-peak threshold in microvolts.

    Returns
    -------
    raw_clean : mne.io.BaseRaw
    """
#    data = raw.get_data()
#    threshold_v = threshold_uv * 1e-6

#    bad_mask = np.any(np.abs(data) > threshold_uv, axis=0)

#    if bad_mask.any():
#        data[:, bad_mask] = np.nan

#    raw_clean = raw.copy()
#    raw_clean._data = data

#    return raw_clean

def reject_artifacts(raw, threshold_uv=500.0):
    data = raw.get_data()  # MNE stores data in volts
    threshold_v = threshold_uv * 1e-6

    bad_mask = np.any(np.abs(data) > threshold_v, axis=0)

    raw_clean = raw.copy()
    raw_clean._data[:, bad_mask] = np.nan
    return raw_clean


def report(raw, label):
    data = raw.get_data() * 1e6  # V -> µV
    print(
        f"{label}: "
        f"nan_frac={np.isnan(data).mean():.6f}, "
        f"std={np.nanstd(data):.3f} µV, "
        f"min={np.nanmin(data):.3f} µV, "
        f"max={np.nanmax(data):.3f} µV"
    )

def preprocess_eeg(
    raw: mne.io.BaseRaw,
    l_freq: float = 0.3,
    h_freq: float = 35.0,
    notch_freqs: List[float] = [50.0],
    sfreq: float = 100.0,
    artifact_threshold_uv: float = 500.0
) -> mne.io.BaseRaw:
    """
    Full EEG preprocessing pipeline.

    Parameters
    ----------
    raw : mne.io.BaseRaw - Raw EEG recording.
    l_freq : float - Band-pass low cutoff.
    h_freq : float - Band-pass high cutoff.
    notch_freqs : list of float - Line noise frequencies.
    sfreq : float - Target sampling rate.
    artifact_threshold_uv : float - Artifact rejection threshold.

    Returns
    -------
    raw_preprocessed : mne.io.BaseRaw - Cleaned EEG ready for epoching.
    """
    raw_proc = select_eeg_channels(raw)
    #report(raw_proc, "after select eeg channels")
    raw_proc = bandpass_filter(raw_proc, l_freq, h_freq)
    #report(raw_proc, "after bandpass")

    if notch_freqs:
        raw_proc = notch_filter(raw_proc, notch_freqs)
    #report(raw_proc, "after notch_filter")
    raw_proc = resample(raw_proc, sfreq)
    #report(raw_proc, "after resample")
    raw_proc = reject_artifacts(raw_proc, artifact_threshold_uv)
    report(raw_proc, "after reject artifact")

    return raw_proc
