import numpy as np
from scipy.signal import welch

# EEG frequency bands for Sleep EDF
BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "sigma": (12, 15),
    "beta": (15, 30),
}

def compute_band_power(psd, freqs, band):
    low, high = band
    idx = np.logical_and(freqs >= low, freqs <= high)
    return np.trapz(psd[idx], freqs[idx])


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

    band_powers = {b: compute_band_power(psd, freqs, BANDS[b]) for b in BANDS.keys()}
    total_power = np.trapz(psd, freqs)
    rel_powers = {f"{b}_rel": band_powers[b] / (total_power + 1e-8) for b in BANDS.keys()}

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