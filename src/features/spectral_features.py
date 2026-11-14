'''
At minimum
Welch PSD per epoch
Band power:
Delta (0.5–4)
Theta (4–8)
Alpha (8–12)
Sigma (12–15)
Beta (15–30)
Deliverable
Feature matrix per night
Clear docstring explaining neuroscience relevance
'''

import numpy as np
from scipy.signal import welch
from mne.time_frequency import psd_array_welch

EEG_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 15.0),
    "beta":  (15.0, 30.0),
}

def compute_band_power(psd, freqs, band):
    low, high = band
    idx = (freqs >= low) & (freqs <= high)
    return np.trapezoid(psd[idx], freqs[idx])

def compute_bandpower(
    epochs: np.ndarray,
    sfreq: float,
    fmin: float = 0.5,
    fmax: float = 30.0,
    n_fft: int | None = None
):
    bandpower = {band: np.zeros(len(epochs)) for band in EEG_BANDS}

    welch_kwargs = dict(
        sfreq=sfreq,
        fmin=fmin,
        fmax=fmax,
        average="mean",
        verbose=False,
    )
    if n_fft is not None:
        welch_kwargs["n_fft"] = n_fft

    for i, epoch in enumerate(epochs):

        # Epochs touched by artifact rejection contain NaNs; Welch would
        # return NaN anyway, so mark them explicitly.
        if not np.isfinite(epoch).all():
            for band in EEG_BANDS:
                bandpower[band][i] = np.nan
            continue

        psd, freqs = psd_array_welch(epoch, **welch_kwargs)

        if psd.ndim == 1:
            psd = psd[np.newaxis, :]

        for band_name, band_range in EEG_BANDS.items():
            band_vals = [
                compute_band_power(psd[ch], freqs, band_range)
                for ch in range(psd.shape[0])
            ]
            bandpower[band_name][i] = np.mean(band_vals)
    return bandpower


'''
    for i, epoch in enumerate(epochs):

        welch_kwargs = dict(
            sfreq=sfreq,
            fmin=fmin,
            fmax=fmax,
            average="mean"
        )

        if n_fft is not None:
            welch_kwargs["n_fft"] = n_fft

        psd, freqs = psd_array_welch(epoch, **welch_kwargs)
        # psd shape: (n_channels, n_freqs)

        if psd.ndim == 1:
            psd = psd[np.newaxis, :]

        for band_name, band_range in EEG_BANDS.items():
            band_vals = [
                compute_band_power(psd[ch], freqs, band_range)
                for ch in range(psd.shape[0])
            ]
            bandpower[band_name][i] = np.mean(band_vals)
    return bandpower
'''


def hjorth_parameters(signal):
    # First derivative
    diff1 = np.diff(signal)
    diff2 = np.diff(diff1)

    var0 = np.var(signal)
    var1 = np.var(diff1)
    var2 = np.var(diff2)

    activity = var0
    mobility = np.sqrt(var1 / var0) if var0 != 0 else 0
    complexity = np.sqrt((var2 / var1)) / mobility if var1 != 0 else 0

    return activity, mobility, complexity


def extract_features_from_epoch(epoch_signal, fs=100):
    # Time-domain features
    mean_val = np.mean(epoch_signal)
    std_val = np.std(epoch_signal)
    skew_val = np.mean((epoch_signal - mean_val)**3) / (std_val**3 + 1e-8)
    kurt_val = np.mean((epoch_signal - mean_val)**4) / (std_val**4 + 1e-8)
    zcr = ((epoch_signal[:-1] * epoch_signal[1:]) < 0).mean()

    # Hjorth parameters
    activity, mobility, complexity = hjorth_parameters(epoch_signal)

    # Frequency-domain features
    freqs, psd = welch(epoch_signal, fs=fs, nperseg=fs*2)

    band_powers = {b: compute_band_power(psd, freqs, EEG_BANDS[b]) for b in EEG_BANDS}
    total_power = np.trapezoid(psd, freqs)
    rel_powers = {f"{b}_rel": band_powers[b] / (total_power + 1e-8) for b in EEG_BANDS}

    # Spectral entropy
    psd_norm = psd / (np.sum(psd) + 1e-8)
    spectral_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-8))

    # Combine features
    features = {
        "mean": mean_val,
        "std": std_val,
        "skew": skew_val,
        "kurtosis": kurt_val,
        "zcr": zcr,
        "hjorth_activity": activity,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
        "total_power": total_power,
        "spectral_entropy": spectral_entropy,
    }

    # Add absolute and relative band powers
    features.update(band_powers)
    features.update(rel_powers)

    return features


def extract_features_all_epochs(epoch_signals, fs=100):
    """
    epoch_signals: shape (n_epochs, n_samples)
    returns: list of feature dicts
    """
    all_features = []
    for epoch in epoch_signals:
        feats = extract_features_from_epoch(epoch, fs)
        all_features.append(feats)

    return all_features