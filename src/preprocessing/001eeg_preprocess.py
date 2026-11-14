
"""
Must include
Band-pass filtering (e.g. 0.3–35 Hz)
Notch filter (50/60 Hz)
Channel selection (EEG only)
Resampling (e.g. 100 Hz)
Optional artifact rejection (simple amplitude threshold is OK)

# -------------------------------------------------------------
# 2. Band-pass filter
# -------------------------------------------------------------
def bandpass_filter(data, low=0.3, high=35, fs=100):
    b, a = butter(4, [low/(fs/2), high/(fs/2)], btype="band")
    return filtfilt(b, a, data)


EEG Preprocessing Pipeline
Handles signal cleaning, filtering, and artifact rejection for EEG data.
"""

import numpy as np
from scipy import signal
from typing import List, Optional, Tuple, Union
import warnings


class EEGPreprocessor:
    """
    A comprehensive EEG preprocessing pipeline that includes:
    - Band-pass filtering
    - Notch filtering
    - Channel selection
    - Resampling
    - Artifact rejection
    """
    
    def __init__(
        self,
        sampling_rate: float,
        lowcut: float = 0.3,
        highcut: float = 35.0,
        notch_freq: Union[float, List[float]] = 50.0,
        target_sampling_rate: Optional[float] = 100.0,
        eeg_channels: Optional[List[str]] = None,
        artifact_threshold: Optional[float] = 100.0,
        filter_order: int = 5
    ):
        """
        Initialize the EEG preprocessor.
        
        Parameters
        ----------
        sampling_rate : float
            Original sampling rate of the EEG data in Hz
        lowcut : float, optional
            Low cutoff frequency for band-pass filter in Hz (default: 0.3)
        highcut : float, optional
            High cutoff frequency for band-pass filter in Hz (default: 35.0)
        notch_freq : float or list of float, optional
            Notch filter frequency/frequencies in Hz (default: 50.0)
            Use 60.0 for US, 50.0 for Europe
        target_sampling_rate : float, optional
            Target sampling rate for resampling in Hz (default: 100.0)
            Set to None to skip resampling
        eeg_channels : list of str, optional
            List of EEG channel names to keep (default: None keeps all)
        artifact_threshold : float, optional
            Amplitude threshold in microvolts for artifact rejection (default: 100.0)
            Set to None to skip artifact rejection
        filter_order : int, optional
            Order of the Butterworth filters (default: 5)
        """
        self.sampling_rate = sampling_rate
        self.lowcut = lowcut
        self.highcut = highcut
        self.notch_freq = notch_freq if isinstance(notch_freq, list) else [notch_freq]
        self.target_sampling_rate = target_sampling_rate
        self.eeg_channels = eeg_channels
        self.artifact_threshold = artifact_threshold
        self.filter_order = filter_order
        
        # Validate parameters
        self._validate_parameters()
        
    def _validate_parameters(self):
        """Validate preprocessing parameters."""
        if self.lowcut >= self.highcut:
            raise ValueError("lowcut must be less than highcut")
        
        if self.highcut >= self.sampling_rate / 2:
            raise ValueError(
                f"highcut ({self.highcut} Hz) must be less than Nyquist frequency "
                f"({self.sampling_rate / 2} Hz)"
            )
        
        if self.target_sampling_rate and self.target_sampling_rate > self.sampling_rate:
            warnings.warn(
                f"Target sampling rate ({self.target_sampling_rate} Hz) is higher than "
                f"original ({self.sampling_rate} Hz). This will upsample the data."
            )
    
    def bandpass_filter(self, data: np.ndarray) -> np.ndarray:
        """
        Apply band-pass filter to EEG data.
        
        Parameters
        ----------
        data : np.ndarray - EEG data array of shape (n_channels, n_samples) or (n_samples,)
        
        Returns
        -------
        np.ndarray - Filtered EEG data
        """
        nyquist = 0.5 * self.sampling_rate
        low = self.lowcut / nyquist
        high = self.highcut / nyquist
        
        # Design Butterworth band-pass filter
        sos = signal.butter(
            self.filter_order, 
            [low, high], 
            btype='band', 
            output='sos'
        )
        
        # Apply filter
        if data.ndim == 1:
            filtered = signal.sosfiltfilt(sos, data)
        else:
            filtered = np.array([signal.sosfiltfilt(sos, ch) for ch in data])
        
        return filtered
    
    def notch_filter(self, data: np.ndarray) -> np.ndarray:
        """
        Apply notch filter(s) to remove power line noise.
        
        Parameters
        ----------
        data : np.ndarray
            EEG data array of shape (n_channels, n_samples) or (n_samples,)
        
        Returns
        -------
        np.ndarray
            Notch-filtered EEG data
        """
        filtered = data.copy()
        
        for freq in self.notch_freq:
            # Design notch filter (Q factor of 30 gives ~2 Hz bandwidth)
            b, a = signal.iirnotch(freq, Q=30, fs=self.sampling_rate)
            
            # Apply filter
            if filtered.ndim == 1:
                filtered = signal.filtfilt(b, a, filtered)
            else:
                filtered = np.array([signal.filtfilt(b, a, ch) for ch in filtered])
        
        return filtered
    
    def select_channels(
        self, 
        data: np.ndarray, 
        channel_names: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Select only EEG channels from the data.
        
        Parameters
        ----------
        data : np.ndarray - EEG data array of shape (n_channels, n_samples)
        channel_names : list of str - List of all channel names in the data
        
        Returns
        -------
        tuple - (selected_data, selected_channel_names)
        """
        if self.eeg_channels is None:
            return data, channel_names
        
        # Find indices of desired channels
        indices = []
        selected_names = []
        
        for ch in self.eeg_channels:
            if ch in channel_names:
                indices.append(channel_names.index(ch))
                selected_names.append(ch)
            else:
                warnings.warn(f"Channel {ch} not found in data")
        
        if not indices:
            raise ValueError("No matching channels found")
        
        selected_data = data[indices, :]
        
        return selected_data, selected_names
    
    def resample(self, data: np.ndarray) -> np.ndarray:
        """
        Resample EEG data to target sampling rate.
        
        Parameters
        ----------
        data : np.ndarray
            EEG data array of shape (n_channels, n_samples) or (n_samples,)
        
        Returns
        -------
        np.ndarray
            Resampled EEG data
        """
        if self.target_sampling_rate is None:
            return data
        
        n_samples = data.shape[-1]
        n_samples_new = int(n_samples * self.target_sampling_rate / self.sampling_rate)
        
        if data.ndim == 1:
            resampled = signal.resample(data, n_samples_new)
        else:
            resampled = np.array([
                signal.resample(ch, n_samples_new) for ch in data
            ])
        
        return resampled
    
    def reject_artifacts(
        self, 
        data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reject epochs/segments with artifacts based on amplitude threshold.
        
        Parameters
        ----------
        data : np.ndarray
            EEG data array of shape (n_channels, n_samples)
        
        Returns
        -------
        tuple
            (clean_data, artifact_mask) where artifact_mask is boolean array
            indicating artifact-free samples (True = clean, False = artifact)
        """
        if self.artifact_threshold is None:
            return data, np.ones(data.shape[-1], dtype=bool)
        
        # Check if any channel exceeds threshold
        if data.ndim == 1:
            artifact_mask = np.abs(data) <= self.artifact_threshold
        else:
            artifact_mask = np.all(
                np.abs(data) <= self.artifact_threshold, 
                axis=0
            )
        
        return data, artifact_mask
    
    def preprocess(
        self,
        data: np.ndarray,
        channel_names: Optional[List[str]] = None
    ) -> dict:
        """
        Run the complete preprocessing pipeline.
        
        Parameters
        ----------
        data : np.ndarray
            Raw EEG data array of shape (n_channels, n_samples) or (n_samples,)
        channel_names : list of str, optional
            List of channel names (required if selecting specific channels)
        
        Returns
        -------
        dict
            Dictionary containing:
            - 'data': preprocessed EEG data
            - 'channel_names': list of channel names (if provided)
            - 'artifact_mask': boolean mask of clean samples
            - 'sampling_rate': final sampling rate
            - 'n_rejected_samples': number of rejected samples
        """
        print("Starting EEG preprocessing pipeline...")
        
        # Step 1: Channel selection
        if channel_names is not None and self.eeg_channels is not None:
            print(f"Selecting {len(self.eeg_channels)} EEG channels...")
            data, channel_names = self.select_channels(data, channel_names)
        
        # Step 2: Band-pass filtering
        print(f"Applying band-pass filter ({self.lowcut}-{self.highcut} Hz)...")
        data = self.bandpass_filter(data)
        
        # Step 3: Notch filtering
        print(f"Applying notch filter at {self.notch_freq} Hz...")
        data = self.notch_filter(data)
        
        # Step 4: Artifact rejection (before resampling)
        print("Detecting artifacts...")
        data, artifact_mask = self.reject_artifacts(data)
        n_rejected = np.sum(~artifact_mask)
        rejection_pct = (n_rejected / len(artifact_mask)) * 100
        print(f"Rejected {n_rejected} samples ({rejection_pct:.2f}%)")
        
        # Step 5: Resampling
        current_rate = self.sampling_rate
        if self.target_sampling_rate is not None:
            print(f"Resampling from {self.sampling_rate} Hz to {self.target_sampling_rate} Hz...")
            data = self.resample(data)
            
            # Resample artifact mask as well
            artifact_mask_resampled = signal.resample(
                artifact_mask.astype(float), 
                int(len(artifact_mask) * self.target_sampling_rate / self.sampling_rate)
            ) > 0.5
            artifact_mask = artifact_mask_resampled
            current_rate = self.target_sampling_rate
        
        print("Preprocessing complete!")
        
        return {
            'data': data,
            'channel_names': channel_names,
            'artifact_mask': artifact_mask,
            'sampling_rate': current_rate,
            'n_rejected_samples': n_rejected
        }


# Utility function for quick preprocessing
def preprocess_eeg(
    data: np.ndarray,
    sampling_rate: float,
    channel_names: Optional[List[str]] = None,
    **kwargs
) -> dict:
    """
    Convenience function for quick EEG preprocessing.
    
    Parameters
    ----------
    data : np.ndarray - Raw EEG data
    sampling_rate : float - Original sampling rate in Hz
    channel_names : list of str, optional - Channel names
    **kwargs : dict - Additional parameters for EEGPreprocessor
    
    Returns
    -------
    dict
        Preprocessed data and metadata
    """
    preprocessor = EEGPreprocessor(sampling_rate, **kwargs)
    return preprocessor.preprocess(data, channel_names)

'''
# Example usage
if __name__ == "__main__":
    # Generate synthetic EEG data for demonstration
    n_channels = 32
    n_samples = 10000
    fs = 250  # Hz
    
    # Simulate EEG with some noise
    t = np.arange(n_samples) / fs
    synthetic_eeg = np.random.randn(n_channels, n_samples) * 10
    
    # Add 50 Hz line noise
    synthetic_eeg += 20 * np.sin(2 * np.pi * 50 * t)
    
    # Add some artifacts
    synthetic_eeg[:, 1000:1100] += 150
    
    # Create channel names
    channels = [f"EEG{i+1}" for i in range(n_channels)]
    
    # Preprocess
    preprocessor = EEGPreprocessor(
        sampling_rate=fs,
        lowcut=0.3,
        highcut=35.0,
        notch_freq=50.0,
        target_sampling_rate=100.0,
        artifact_threshold=100.0
    )
    
    result = preprocessor.preprocess(synthetic_eeg, channels)
    
    print(f"\nResults:")
    print(f"Output shape: {result['data'].shape}")
    print(f"Final sampling rate: {result['sampling_rate']} Hz")
    print(f"Artifacts rejected: {result['n_rejected_samples']} samples")

--------
'''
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
'''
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
    raw : mne.io.BaseRaw
        Raw MNE object.
    exclude : list of str, optional
        Channel names to exclude.

    Returns
    -------
    raw_eeg : mne.io.BaseRaw
        Raw object with EEG channels only.
    """
    picks = mne.pick_types(
        raw.info,
        eeg=True,
        eog=False,
        emg=False,
        ecg=False,
        stim=False,
        exclude=exclude
    )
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
    l_freq : float
        Low cutoff frequency.
    h_freq : float
        High cutoff frequency.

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
    freqs : list of float
        Frequencies to notch filter.

    Returns
    -------
    raw_notched : mne.io.BaseRaw
    """
    return raw.copy().notch_filter(
        freqs=freqs,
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
    sfreq : float
        Target sampling frequency.

    Returns
    -------
    raw_rs : mne.io.BaseRaw
    """
    return raw.copy().resample(
        sfreq=sfreq,
        npad="auto",
        verbose=False
    )


def reject_artifacts(
    raw: mne.io.BaseRaw,
    threshold_uv: float = 500.0
) -> mne.io.BaseRaw:
    """
    Reject high-amplitude artifacts using a simple threshold.

    This is a conservative artifact rejection step to remove
    gross motion or electrode pop artifacts.

    Parameters
    ----------
    raw : mne.io.BaseRaw
    threshold_uv : float
        Peak-to-peak threshold in microvolts.

    Returns
    -------
    raw_clean : mne.io.BaseRaw
    """
    data = raw.get_data()
    threshold_v = threshold_uv * 1e-6

    bad_mask = np.any(np.abs(data) > threshold_v, axis=0)

    if bad_mask.any():
        data[:, bad_mask] = np.nan

    raw_clean = raw.copy()
    raw_clean._data = data

    return raw_clean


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
    raw : mne.io.BaseRaw
        Raw EEG recording.
    l_freq : float
        Band-pass low cutoff.
    h_freq : float
        Band-pass high cutoff.
    notch_freqs : list of float
        Line noise frequencies.
    sfreq : float
        Target sampling rate.
    artifact_threshold_uv : float
        Artifact rejection threshold.

    Returns
    -------
    raw_preprocessed : mne.io.BaseRaw
        Cleaned EEG ready for epoching.
    """
    raw_proc = select_eeg_channels(raw)
    raw_proc = bandpass_filter(raw_proc, l_freq, h_freq)
    raw_proc = notch_filter(raw_proc, notch_freqs)
    raw_proc = resample(raw_proc, sfreq)
    raw_proc = reject_artifacts(raw_proc, artifact_threshold_uv)

    return raw_proc
    '''
