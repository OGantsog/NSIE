"""
EEG Preprocessing Pipeline
Handles signal cleaning, filtering, and artifact rejection for EEG data.
Supports both MNE Raw objects (including RawEDF) and NumPy arrays.
"""

import numpy as np
from scipy import signal
from typing import List, Optional, Tuple, Union
import warnings
import mne
MNE_AVAILABLE = True

class EEGPreprocessor:
    """
    A comprehensive EEG preprocessing pipeline that includes:
    - Band-pass filtering
    - Notch filtering
    - Channel selection
    - Resampling
    - Artifact rejection
    
    Supports both MNE Raw objects and NumPy arrays.
    """
    
    def __init__(
        self,
        sampling_rate: Optional[float] = None,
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
        sampling_rate : float, optional
            Original sampling rate of the EEG data in Hz.
            Not needed if using MNE Raw objects (auto-detected).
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
        
    def _validate_parameters(self, fs: float):
        """Validate preprocessing parameters."""
        if self.lowcut >= self.highcut:
            raise ValueError("lowcut must be less than highcut")
        
        if self.highcut >= fs / 2:
            raise ValueError(
                f"highcut ({self.highcut} Hz) must be less than Nyquist frequency "
                f"({fs / 2} Hz)"
            )
        
        if self.target_sampling_rate and self.target_sampling_rate > fs:
            warnings.warn(
                f"Target sampling rate ({self.target_sampling_rate} Hz) is higher than "
                f"original ({fs} Hz). This will upsample the data."
            )
    
    def preprocess_mne(
        self,
        raw: 'mne.io.BaseRaw',
        copy: bool = True
    ) -> 'mne.io.BaseRaw':
        """
        Preprocess MNE Raw object (including RawEDF).
        
        Parameters
        ----------
        raw : mne.io.BaseRaw
            MNE Raw object (e.g., from mne.io.read_raw_edf)
        copy : bool, optional
            Whether to copy the data before processing (default: True)
        
        Returns
        -------
        mne.io.BaseRaw
            Preprocessed MNE Raw object
        """
        
        # Copy data if requested
        if copy:
            raw = raw.copy()
        
        # Get sampling rate
        fs = raw.info['sfreq']
        self._validate_parameters(fs)
        
        print("Starting EEG preprocessing pipeline (MNE)...")
        print(f"Original sampling rate: {fs} Hz")
        print(f"Channels: {len(raw.ch_names)}")
        
        # Step 1: Select EEG channels only
        if self.eeg_channels is not None:
            print(f"Selecting {len(self.eeg_channels)} EEG channels...")
            try:
                raw.pick_channels(self.eeg_channels)
            except ValueError as e:
                available = raw.ch_names
                print(f"Warning: Some channels not found. Available: {available}")
                # Pick only available channels
                valid_channels = [ch for ch in self.eeg_channels if ch in available]
                raw.pick_channels(valid_channels)
        else:
            # Pick only EEG channels (exclude EOG, EMG, etc.)
            try:
                raw.pick_types(eeg=True, exclude='bads')
            except:
                print("Warning: Could not auto-detect EEG channels, keeping all channels")
        
        print(f"Selected channels: {raw.ch_names}")
        
        # Step 2: Apply band-pass filter
        print(f"Applying band-pass filter ({self.lowcut}-{self.highcut} Hz)...")
        raw.filter(
            l_freq=self.lowcut,
            h_freq=self.highcut,
            method='iir',
            iir_params={'order': self.filter_order, 'ftype': 'butter'},
            verbose=False
        )
        
        # Step 3: Apply notch filter
        print(f"Applying notch filter at {self.notch_freq} Hz...")
        for freq in self.notch_freq:
            raw.notch_filter(
                freqs=freq,
                method='iir',
                verbose=False
            )
        
        # Step 4: Artifact detection and annotation
        if self.artifact_threshold is not None:
            print("Detecting artifacts...")
            data = raw.get_data() * 1e6  # Convert to microvolts
            
            # Find epochs exceeding threshold
            artifact_mask = np.any(np.abs(data) > self.artifact_threshold, axis=0)
            
            # Create annotations for artifacts
            if np.any(artifact_mask):
                onset_samples = np.where(np.diff(artifact_mask.astype(int)) == 1)[0]
                offset_samples = np.where(np.diff(artifact_mask.astype(int)) == -1)[0]
                
                # Handle edge cases
                if artifact_mask[0]:
                    onset_samples = np.insert(onset_samples, 0, 0)
                if artifact_mask[-1]:
                    offset_samples = np.append(offset_samples, len(artifact_mask) - 1)
                
                onsets = onset_samples / fs
                durations = (offset_samples - onset_samples) / fs
                
                artifact_annot = mne.Annotations(
                    onset=onsets,
                    duration=durations,
                    description=['BAD_artifact'] * len(onsets)
                )
                raw.set_annotations(raw.annotations + artifact_annot)
                
                n_rejected = np.sum(artifact_mask)
                rejection_pct = (n_rejected / len(artifact_mask)) * 100
                print(f"Marked {len(onsets)} artifact segments ({rejection_pct:.2f}% of data)")
        
        # Step 5: Resample
        if self.target_sampling_rate is not None and self.target_sampling_rate != fs:
            print(f"Resampling from {fs} Hz to {self.target_sampling_rate} Hz...")
            raw.resample(sfreq=self.target_sampling_rate, verbose=False)
        
        print("Preprocessing complete!")
        print(f"Final sampling rate: {raw.info['sfreq']} Hz")
        print(f"Final channels: {len(raw.ch_names)}")
        
        return raw
    
    def preprocess_numpy(
        self,
        data: np.ndarray,
        channel_names: Optional[List[str]] = None
    ) -> dict:
        """
        Preprocess NumPy array data.
        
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
        if self.sampling_rate is None:
            raise ValueError("sampling_rate must be provided for NumPy arrays")
        
        self._validate_parameters(self.sampling_rate)
        
        print("Starting EEG preprocessing pipeline (NumPy)...")
        
        # Step 1: Channel selection
        if channel_names is not None and self.eeg_channels is not None:
            print(f"Selecting {len(self.eeg_channels)} EEG channels...")
            data, channel_names = self._select_channels(data, channel_names)
        
        # Step 2: Band-pass filtering
        print(f"Applying band-pass filter ({self.lowcut}-{self.highcut} Hz)...")
        data = self._bandpass_filter(data, self.sampling_rate)
        
        # Step 3: Notch filtering
        print(f"Applying notch filter at {self.notch_freq} Hz...")
        data = self._notch_filter(data, self.sampling_rate)
        
        # Step 4: Artifact rejection
        print("Detecting artifacts...")
        data, artifact_mask = self._reject_artifacts(data)
        n_rejected = np.sum(~artifact_mask)
        rejection_pct = (n_rejected / len(artifact_mask)) * 100
        print(f"Rejected {n_rejected} samples ({rejection_pct:.2f}%)")
        
        # Step 5: Resampling
        current_rate = self.sampling_rate
        if self.target_sampling_rate is not None:
            print(f"Resampling from {self.sampling_rate} Hz to {self.target_sampling_rate} Hz...")
            data = self._resample(data, self.sampling_rate, self.target_sampling_rate)
            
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
    
    def _bandpass_filter(self, data: np.ndarray, fs: float) -> np.ndarray:
        """Apply band-pass filter to EEG data."""
        nyquist = 0.5 * fs
        low = self.lowcut / nyquist
        high = self.highcut / nyquist
        
        sos = signal.butter(self.filter_order, [low, high], btype='band', output='sos')
        
        if data.ndim == 1:
            filtered = signal.sosfiltfilt(sos, data)
        else:
            filtered = np.array([signal.sosfiltfilt(sos, ch) for ch in data])
        
        return filtered
    
    def _notch_filter(self, data: np.ndarray, fs: float) -> np.ndarray:
        """Apply notch filter(s) to remove power line noise."""
        filtered = data.copy()
        
        for freq in self.notch_freq:
            b, a = signal.iirnotch(freq, Q=30, fs=fs)
            
            if filtered.ndim == 1:
                filtered = signal.filtfilt(b, a, filtered)
            else:
                filtered = np.array([signal.filtfilt(b, a, ch) for ch in filtered])
        
        return filtered
    
    def _select_channels(
        self, 
        data: np.ndarray, 
        channel_names: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        """Select only EEG channels from the data."""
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
    
    def _resample(self, data: np.ndarray, fs: float, target_fs: float) -> np.ndarray:
        """Resample EEG data to target sampling rate."""
        n_samples = data.shape[-1]
        n_samples_new = int(n_samples * target_fs / fs)
        
        if data.ndim == 1:
            resampled = signal.resample(data, n_samples_new)
        else:
            resampled = np.array([signal.resample(ch, n_samples_new) for ch in data])
        
        return resampled
    
    def _reject_artifacts(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Reject epochs/segments with artifacts based on amplitude threshold."""
        if self.artifact_threshold is None:
            return data, np.ones(data.shape[-1], dtype=bool)
        
        if data.ndim == 1:
            artifact_mask = np.abs(data) <= self.artifact_threshold
        else:
            artifact_mask = np.all(np.abs(data) <= self.artifact_threshold, axis=0)
        
        return data, artifact_mask
    
    def preprocess(
        self,
        data: Union['mne.io.BaseRaw', np.ndarray],
        channel_names: Optional[List[str]] = None,
        copy: bool = True
    ) -> Union['mne.io.BaseRaw', dict]:
        """
        Preprocess EEG data (auto-detects MNE Raw or NumPy array).
        
        Parameters
        ----------
        data : mne.io.BaseRaw or np.ndarray
            Raw EEG data
        channel_names : list of str, optional
            Channel names (only for NumPy arrays)
        copy : bool, optional
            Whether to copy MNE Raw objects (default: True)
        
        Returns
        -------
        mne.io.BaseRaw or dict
            Preprocessed data
        """
        if isinstance(data, mne.io.BaseRaw):
            return self.preprocess_mne(data, copy=copy)
        elif isinstance(data, np.ndarray):
            return self.preprocess_numpy(data, channel_names)
        else:
            raise TypeError("Data must be either MNE Raw object or NumPy array")


# Utility functions
def load_and_preprocess_edf(
    edf_path: str,
    **kwargs
) -> 'mne.io.BaseRaw':
    """
    Load and preprocess an EDF file.
    
    Parameters
    ----------
    edf_path : str - Path to the EDF file
    **kwargs : dict - Parameters for EEGPreprocessor
    
    Returns
    -------
    mne.io.BaseRaw - Preprocessed MNE Raw object
    """
    
    # Load EDF file
    print(f"Loading EDF file: {edf_path}")
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    
    # Preprocess
    preprocessor = EEGPreprocessor(**kwargs)
    return preprocessor.preprocess_mne(raw)



def preprocess_eeg(
    data: Union['mne.io.BaseRaw', np.ndarray],
    sampling_rate: Optional[float] = None,
    channel_names: Optional[List[str]] = None,
    **kwargs
) -> Union['mne.io.BaseRaw', dict]:
    """
    Convenience function for quick EEG preprocessing.
    
    Parameters
    ----------
    data : mne.io.BaseRaw or np.ndarray - Raw EEG data
    sampling_rate : float, optional - Sampling rate (only needed for NumPy arrays)
    channel_names : list of str, optional -  Channel names (only for NumPy arrays)
    **kwargs : dict -  Additional parameters for EEGPreprocessor
    
    Returns
    -------
    mne.io.BaseRaw or dict - Preprocessed data
    """

    preprocessor = EEGPreprocessor(sampling_rate=sampling_rate, **kwargs)
    return preprocessor.preprocess(data, channel_names=channel_names)
