"""
Catalog of preloaded Sleep-EDF recordings.

Sleep Cassette file names follow SC4<ss><n><xx>-PSG.edf and
SC4<ss><n><xx>-Hypnogram.edf, where <ss> is the subject (00-19) and <n>
the night (1 or 2). A recording is identified by its first six
characters, e.g. "SC4002" = subject 00, night 2.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional

from src.config import DATA_DIR

_NAME_RE = re.compile(r"^(SC4(\d{2})(\d))[A-Z0-9]{2}-(PSG|Hypnogram)\.edf$")


class RecordingNotFoundError(LookupError):
    """Unknown recording ID, or a recording without a hypnogram."""


def list_recordings(data_dir: Optional[Path] = None) -> List[Dict]:
    """
    Scan the data folder and pair PSG files with their hypnograms.

    Returns
    -------
    list of dict, sorted by recording ID, each with:
        recording_id, subject, night, psg_path, hypnogram_path, available
    Recordings missing a PSG or hypnogram are kept with available=False
    so the UI can say why they cannot be selected.
    """
    data_dir = Path(data_dir or DATA_DIR)
    if not data_dir.is_dir():
        return []

    found: Dict[str, Dict] = {}
    for path in sorted(data_dir.iterdir()):
        m = _NAME_RE.match(path.name)
        if not m:
            continue
        rec_id, subject, night, kind = m.groups()
        rec = found.setdefault(rec_id, {
            "recording_id": rec_id,
            "subject": subject,
            "night": int(night),
            "psg_path": None,
            "hypnogram_path": None,
        })
        key = "psg_path" if kind == "PSG" else "hypnogram_path"
        rec[key] = str(path)

    recordings = []
    for rec in found.values():
        rec["available"] = bool(rec["psg_path"] and rec["hypnogram_path"])
        recordings.append(rec)
    return sorted(recordings, key=lambda r: r["recording_id"])


def get_recording(recording_id: str, data_dir: Optional[Path] = None) -> Dict:
    """Look up one available recording, or raise RecordingNotFoundError."""
    for rec in list_recordings(data_dir):
        if rec["recording_id"] == recording_id:
            if not rec["available"]:
                missing = "hypnogram" if rec["psg_path"] else "PSG"
                raise RecordingNotFoundError(
                    f"Recording {recording_id} has no {missing} file in the dataset."
                )
            return rec
    raise RecordingNotFoundError(f"Recording {recording_id} is not in the dataset.")
