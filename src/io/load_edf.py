# src/io/load_edf.py

import warnings

import mne

# Sleep-EDF headers mix filter settings across channels and the hypnogram
# usually runs past the end of the PSG. MNE warns about both; they are benign.
_BENIGN_EDF_WARNINGS = (
    "Channels contain different",
    "Highpass cutoff frequency",
    "expanding outside the data range",
)


def _read_raw_edf(psg_path, preload=True):
    with warnings.catch_warnings():
        for msg in _BENIGN_EDF_WARNINGS:
            warnings.filterwarnings("ignore", message=f".*{msg}.*")
        return mne.io.read_raw_edf(psg_path, preload=preload, verbose=False)


def load_edf(psg_path, hyp_path, channels=None, preload=True):
    """
    Load a PSG recording and attach its hypnogram annotations.

    preload=False reads only the EDF header (duration, sampling rate,
    channels), which is all that hypnogram-based analysis needs.
    """
    raw = _read_raw_edf(psg_path, preload=preload)
    if channels is not None:
        raw.pick(channels)
    annot = mne.read_annotations(hyp_path)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*expanding outside the data range.*")
        raw.set_annotations(annot)
    return raw

def load_psg_edf(psg_path, channels=None):
    """
    Load PSG EDF file and return MNE Raw object.

    Parameters
    ----------
    psg_path : str
        Path to PSG EDF file
    channels : list or None
        Optional list of channels to select

    Returns
    -------
    raw : mne.io.Raw
        Loaded raw PSG data
    """
    raw = _read_raw_edf(psg_path)

    if channels is not None:
        raw.pick(channels)

    return raw

def load_hypnogram_edf(hyp_path):
    """
    Load Sleep-EDF hypnogram EDF and return MNE Annotations.
    """

    annot = mne.read_annotations(hyp_path)
    return annot