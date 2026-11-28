"""
Raw PSG signal windows for display (notebooks/01_raw_data_exploration.ipynb).

Reads only the requested slice of an EDF, unfiltered, so the UI can show
the raw traces next to the hypnogram. Long windows are reduced with
min/max decimation, which keeps amplitude peaks and artifacts visible.
"""

import math
import warnings
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.io.load_edf import _read_raw_edf

# Channels shown by default, in display order (Sleep Cassette names)
DEFAULT_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal", "EMG submental"]

MAX_WINDOW_SEC = 30 * 60
MAX_POINTS = 6000  # per channel, after decimation


class SignalWindowError(ValueError):
    """Bad channel names or a window outside the recording."""


# MNE warns that lazily read mixed-rate EDFs get edge artifacts at record
# boundaries of the 1 Hz channels. We display those channels as is.
_MIXED_RATE_WARNING = ".*mixed sampling frequencies.*"


@lru_cache(maxsize=8)
def _open(psg_path: str):
    """Header only; samples are read per window."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_MIXED_RATE_WARNING)
        return _read_raw_edf(psg_path, preload=False)


def _native_rates(raw) -> Dict[str, float]:
    extras = raw._raw_extras[0]
    record_sec = float(np.atleast_1d(extras["record_length"])[0])
    return {
        name: float(n) / record_sec
        for name, n in zip(raw.ch_names, extras["n_samps"])
    }


def list_channels(psg_path: str) -> List[Dict]:
    """
    Voltage channels of a PSG (unit µV in the EDF header), with their
    native sampling rate. Channels without a physical voltage unit
    (respiration, temperature, event marker) are left out.
    """
    raw = _open(str(psg_path))
    rates = _native_rates(raw)
    units = getattr(raw, "_orig_units", {}) or {}
    return [
        {"name": ch, "unit": "µV", "sfreq": rates.get(ch, raw.info["sfreq"])}
        for ch in raw.ch_names
        if units.get(ch) in ("µV", "uV")
    ]


def read_signal_window(
    psg_path: str,
    start_sec: float,
    duration_sec: float,
    channels: Optional[Sequence[str]] = None,
    max_points: int = MAX_POINTS,
) -> Dict:
    """
    Raw samples (µV) of the given channels between start_sec and
    start_sec + duration_sec, measured from the start of the recording.
    """
    raw = _open(str(psg_path))
    sfreq = raw.info["sfreq"]
    total_sec = raw.n_times / sfreq
    available = list_channels(psg_path)
    names = [c["name"] for c in available]

    if channels is None or len(channels) == 0:
        channels = [c for c in DEFAULT_CHANNELS if c in names] or names[:1]
    unknown = [c for c in channels if c not in names]
    if unknown:
        raise SignalWindowError(f"Unknown channel(s): {', '.join(unknown)}. Available: {', '.join(names)}.")
    if not 0 < duration_sec <= MAX_WINDOW_SEC:
        raise SignalWindowError(f"duration_sec must be between 0 and {MAX_WINDOW_SEC}.")
    if not 0 <= start_sec < total_sec:
        raise SignalWindowError(f"start_sec must be within the recording (0 to {total_sec:.0f} s).")

    start = int(start_sec * sfreq)
    stop = min(int((start_sec + duration_sec) * sfreq), raw.n_times)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_MIXED_RATE_WARNING)
        data = raw.get_data(picks=list(channels), start=start, stop=stop) * 1e6  # V -> µV
    times = start_sec + np.arange(stop - start) / sfreq

    rates = {c["name"]: c["sfreq"] for c in available}
    out = []
    for name, values in zip(channels, data):
        t, v, decimated = _minmax_decimate(times, values, max_points)
        out.append({
            "name": name,
            "unit": "µV",
            "native_sfreq": rates[name],
            "decimated": decimated,
            "times": np.round(t, 3).tolist(),
            "values": np.round(v, 2).tolist(),
        })

    return {
        "start_sec": start_sec,
        "duration_sec": (stop - start) / sfreq,
        "recording_sec": total_sec,
        "sfreq": sfreq,
        "channels": out,
        "available_channels": available,
    }


def _minmax_decimate(times, values, max_points):
    """Keep the min and max of each bucket so spikes survive downsampling."""
    n = len(values)
    if n <= max_points:
        return times, values, False
    bucket = math.ceil(n / (max_points // 2))
    n_buckets = n // bucket
    v = values[: n_buckets * bucket].reshape(n_buckets, bucket)
    t = times[: n_buckets * bucket].reshape(n_buckets, bucket)
    rows = np.arange(n_buckets)
    i_min, i_max = v.argmin(1), v.argmax(1)
    first = np.minimum(i_min, i_max)
    second = np.maximum(i_min, i_max)
    t_out = np.column_stack([t[rows, first], t[rows, second]]).ravel()
    v_out = np.column_stack([v[rows, first], v[rows, second]]).ravel()
    return t_out, v_out, True
