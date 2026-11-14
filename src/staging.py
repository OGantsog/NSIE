"""
Automatic sleep staging for PSG recordings without an expert hypnogram.

Wraps the trained model from the separate sleepstage-model project
(SLEEPSTAGE_DIR / models / STAGING_MODEL). The model predicts one stage per
30 s epoch over the whole recording; this module then finds the predicted
sleep period, computes basic sleep metrics on it with NSIE's own metric
functions, and, when an expert hypnogram exists, scores the prediction
against it.

Predicted stages are NOT HMM-smoothed: in the model's cross-validation the
HMM removed most real awakenings without improving accuracy
(sleepstage-model docs/experiments/04_xgboost_153.md).
"""

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from src.config import (
    EPOCH_SEC,
    SLEEPSTAGE_DIR,
    STAGES,
    STAGING_MODEL,
)
from src.io.hypnogram import sleep_period_bounds
from src.sleep_metrics.basic_metrics import sleep_efficiency, total_sleep_time, waso
from src.sleep_metrics.stage_stats import stage_percentages

PAD_EPOCHS = 60  # 30 min around the predicted sleep period, as in the analysis pipeline
LOW_CONFIDENCE = 0.6

DISCLAIMER = (
    "Exploratory research and portfolio tool. Stages are predicted by a machine-learning model "
    "trained on healthy adults from one public dataset; they are not a clinical sleep scoring "
    "and not a medical diagnosis."
)


class StagingUnavailableError(RuntimeError):
    """The sleepstage-model project or its trained model is not installed."""


class StagingInputError(ValueError):
    """The uploaded file cannot be staged (not an EDF, missing channels, ...)."""


@lru_cache(maxsize=1)
def load_model():
    """(model, model card) — loaded once per process."""
    model_dir = Path(SLEEPSTAGE_DIR) / "models" / STAGING_MODEL
    if not (model_dir / "model_card.json").exists():
        raise StagingUnavailableError(
            f"Sleep-staging model not found at {model_dir}. Set NSIE_SLEEPSTAGE_DIR to the "
            "sleepstage-model project folder (and NSIE_STAGING_MODEL to the model name)."
        )
    if str(SLEEPSTAGE_DIR) not in sys.path:
        sys.path.insert(0, str(SLEEPSTAGE_DIR))
    try:
        from sleepstage.model import SleepStager
    except ImportError as e:
        raise StagingUnavailableError(f"Cannot import sleepstage-model code: {e}") from e
    card = json.loads((model_dir / "model_card.json").read_text())
    return SleepStager.load(model_dir), card


def model_info() -> Dict[str, Any]:
    _, card = load_model()
    cv = card.get("cross_validation", {}).get("classifier", {})
    return {
        "name": card.get("name", STAGING_MODEL),
        "description": card.get("model"),
        "channels": card["channels"],
        "sfreq": card["sfreq"],
        "trained_on": card.get("trained_on"),
        "training_nights": len(card.get("training_data", {}).get("nights", [])),
        "training_subjects": card.get("training_data", {}).get("n_subjects"),
        "cv_scheme": card.get("cross_validation", {}).get("scheme"),
        "cv_accuracy": cv.get("accuracy"),
        "cv_kappa": cv.get("kappa"),
        "cv_macro_f1": cv.get("macro_f1"),
    }


def predict_recording(psg_path, hypnogram_path=None, source_name=None) -> Dict[str, Any]:
    """
    Stage a PSG file. If `hypnogram_path` is given, the expert stages are
    returned alongside and the prediction is scored against them.
    """
    model, _ = load_model()
    try:
        out = model.predict_edf(str(psg_path))
    except ValueError as e:  # e.g. "... is missing channels [...]"
        msg = str(e).replace(Path(psg_path).name, source_name or Path(psg_path).name)
        raise StagingInputError(msg) from e
    except Exception as e:  # unreadable / not an EDF
        raise StagingInputError(f"Could not read the file as a PSG EDF recording ({type(e).__name__}: {e})") from e

    pred = np.asarray(out["stages"], dtype=int)
    proba = np.asarray(out["probabilities"], dtype=float)
    n = len(pred)

    bounds = sleep_period_bounds(pred, pad_epochs=PAD_EPOCHS)
    if bounds is None:
        start, end = 0, n
    else:
        start, end = bounds

    expert = None
    if hypnogram_path:
        expert = _expert_stages(psg_path, hypnogram_path, n)

    rec_start = out["recording_start"]
    window_start = None
    if rec_start:
        from datetime import datetime, timedelta
        window_start = (datetime.fromisoformat(rec_start) + timedelta(seconds=start * EPOCH_SEC)).isoformat()

    win = pred[start:end]
    conf = proba.max(1)
    result = {
        "disclaimer": DISCLAIMER,
        "model": model_info(),
        "stages": {str(k): v for k, v in STAGES.items()},
        "recording": {
            "source": source_name or Path(psg_path).name,
            "recording_start": rec_start,
            "recording_hours": n * EPOCH_SEC / 3600,
            "n_epochs_total": n,
            "has_expert_hypnogram": expert is not None,
            "in_training_data": _in_training_data(source_name or Path(psg_path).name),
        },
        "analysis_window": {
            "basis": "predicted sleep period" if bounds else "whole recording (no sleep predicted)",
            "start_epoch": int(start),
            "end_epoch": int(end),
            "n_epochs": int(end - start),
            "pad_minutes": PAD_EPOCHS * EPOCH_SEC / 60,
            "start_time": window_start,
        },
        "hypnogram": {
            "epoch_sec": EPOCH_SEC,
            "predicted": win.tolist(),
            "confidence": np.round(conf[start:end], 3).tolist(),
            "probabilities": np.round(proba[start:end], 3).tolist(),
            "expert": expert[start:end].tolist() if expert is not None else None,
            "predicted_full": pred.tolist(),
            "expert_full": expert.tolist() if expert is not None else None,
        },
        "summary": _summary(win, conf[start:end], bounds is not None),
        "comparison": _compare(win, expert[start:end]) if expert is not None else None,
    }
    return _jsonable(result)


# ---------------------------------------------------------------------------

def _in_training_data(file_name):
    """
    True if the file looks like a Sleep-EDF night the model was trained on
    (matched on the first 6 characters, e.g. "SC4001"). Agreement with the
    expert on such a night is optimistic.
    """
    _, card = load_model()
    trained = set(card.get("training_data", {}).get("nights", []))
    return Path(file_name).name[:6] in trained


def _expert_stages(psg_path, hypnogram_path, n_epochs):
    """Expert labels per epoch (-1 = unscored), aligned to the model's epochs."""
    import mne

    from src.preprocessing.epoching import SLEEP_STAGE_MAP

    labels = np.full(n_epochs, -1, dtype=int)
    annot = mne.read_annotations(str(hypnogram_path))
    for onset, duration, desc in zip(annot.onset, annot.duration, annot.description):
        stage = SLEEP_STAGE_MAP.get(desc)
        if stage is None:
            continue
        a, b = int(onset // EPOCH_SEC), int((onset + duration) // EPOCH_SEC)
        labels[a:min(b, n_epochs)] = stage
    return labels


def _summary(win, conf, has_sleep):
    tst = total_sleep_time(win)
    awakenings = int(np.sum((win[:-1] > 0) & (win[1:] == 0)))
    return {
        "time_in_window_min": len(win) * EPOCH_SEC / 60,
        "total_sleep_time_min": tst,
        "sleep_efficiency": sleep_efficiency(win) if has_sleep else None,
        "waso_min": waso(win) if has_sleep else None,
        "awakenings": awakenings,
        "stage_minutes": {str(k): float(np.sum(win == k) * EPOCH_SEC / 60) for k in range(5)},
        "stage_distribution": {str(k): v for k, v in stage_percentages(win).items()},
        "mean_confidence": float(conf.mean()) if len(conf) else None,
        "low_confidence_share": float(np.mean(conf < LOW_CONFIDENCE)) if len(conf) else None,
        "low_confidence_threshold": LOW_CONFIDENCE,
    }


def _compare(pred, expert):
    """Accuracy, Cohen's kappa and confusion on the expert-scored epochs."""
    m = expert >= 0
    p, e = pred[m], expert[m]
    if len(e) == 0:
        return None
    cm = np.zeros((5, 5), dtype=int)
    np.add.at(cm, (e, p), 1)
    po = np.trace(cm) / cm.sum()
    pe = (cm.sum(0) * cm.sum(1)).sum() / cm.sum() ** 2
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {
        "n_scored_epochs": int(len(e)),
        "accuracy": float(po),
        "kappa": float(kappa),
        "confusion": cm.tolist(),
        "expert_minutes": {str(k): float(np.sum(e == k) * EPOCH_SEC / 60) for k in range(5)},
    }


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj
