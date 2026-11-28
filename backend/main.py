"""
NSIE FastAPI backend.

Run from the project root:
    uvicorn backend.main:app --port 8000
"""

import sys
import tempfile
from pathlib import Path

from typing import List, Optional

from fastapi import Body, FastAPI, HTTPException, Query

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.schemas import Analysis, RecordingInfo, RecordingList  # noqa: E402
from src.catalog import RecordingNotFoundError, list_recordings  # noqa: E402
from src.pipeline import AnalysisError, run_analysis  # noqa: E402
from src.signals import SignalWindowError, list_channels, read_signal_window  # noqa: E402
from src.staging import (  # noqa: E402
    StagingInputError,
    StagingUnavailableError,
    model_info,
    predict_recording,
)

MAX_UPLOAD_MB = 500

app = FastAPI(
    title="NeuroSleep Insight Engine API",
    description="Exploratory Sleep-EDF analysis. Not a diagnostic tool.",
    version="0.1.0",
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recordings", response_model=RecordingList)
def recordings():
    """All Sleep-EDF recordings found in the data folder, with availability."""
    return RecordingList(recordings=[
        RecordingInfo(
            recording_id=r["recording_id"],
            subject=r["subject"],
            night=r["night"],
            available=r["available"],
            psg_file=Path(r["psg_path"]).name if r["psg_path"] else None,
            hypnogram_file=Path(r["hypnogram_path"]).name if r["hypnogram_path"] else None,
        )
        for r in list_recordings()
    ])


@app.get("/recordings/{recording_id}/analysis", response_model=Analysis)
def analysis(recording_id: str, refresh: bool = False):
    """Run (or load cached) analysis for one recording."""
    try:
        return run_analysis(recording_id, refresh=refresh)
    except RecordingNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AnalysisError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:  # unreadable EDF, etc.
        raise HTTPException(
            status_code=500,
            detail=f"Analysis of {recording_id} failed: {type(e).__name__}: {e}",
        )


@app.get("/recordings/{recording_id}/channels")
def channels(recording_id: str):
    """Voltage channels of a recording's PSG and their native sampling rates."""
    return {"channels": list_channels(_psg_path(recording_id))}


@app.get("/recordings/{recording_id}/signal")
def signal(
    recording_id: str,
    start_sec: float = Query(..., ge=0, description="Window start, seconds from recording start"),
    duration_sec: float = Query(30, gt=0, description="Window length in seconds (max 30 min)"),
    channels: Optional[List[str]] = Query(None, description="Channel names; default EEG, EOG, EMG"),
):
    """Unfiltered raw samples (µV) for a time window, min/max-decimated if long."""
    try:
        return read_signal_window(_psg_path(recording_id), start_sec, duration_sec, channels)
    except SignalWindowError as e:
        raise HTTPException(status_code=422, detail=str(e))


def _psg_path(recording_id):
    rec = next((r for r in list_recordings() if r["recording_id"] == recording_id), None)
    if rec is None or not rec["psg_path"]:
        raise HTTPException(status_code=404, detail=f"No PSG file for {recording_id} in the dataset.")
    return rec["psg_path"]


# ---------------------------------------------------------------------------
# Automatic sleep staging (recordings without an expert hypnogram)
# ---------------------------------------------------------------------------

def _staging_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except StagingUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except StagingInputError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/staging/model")
def staging_model():
    """The sleep-staging model in use and its cross-validation scores."""
    return _staging_call(model_info)


@app.post("/staging/predict")
def staging_predict_upload(
    edf: bytes = Body(..., media_type="application/octet-stream", description="Raw PSG .edf file"),
    filename: str = Query("upload.edf", description="Original file name, for display"),
):
    """Predict sleep stages for an uploaded PSG EDF (no hypnogram needed)."""
    if len(edf) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File larger than {MAX_UPLOAD_MB} MB.")
    if not edf.startswith(b"0       "):  # EDF header: version field "0" padded to 8 bytes
        raise HTTPException(status_code=422, detail=f"{filename} does not look like an EDF file.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.edf"
        path.write_bytes(edf)
        return _staging_call(predict_recording, path, source_name=Path(filename).name)


@app.get("/recordings/{recording_id}/predicted-stages")
def staging_predict_dataset(recording_id: str):
    """
    Predict sleep stages for a PSG in the data folder. If it has an expert
    hypnogram, the prediction is also scored against it.
    """
    psg_path = _psg_path(recording_id)
    rec = next(r for r in list_recordings() if r["recording_id"] == recording_id)
    return _staging_call(predict_recording, psg_path, rec["hypnogram_path"],
                         source_name=Path(psg_path).name)
