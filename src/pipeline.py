"""
NSIE analysis pipeline.

Chains the existing notebook analysis steps for one preloaded Sleep-EDF
recording and returns a JSON-serializable result:

    hypnogram EDF -> epoch labels (extract_stage_labels)
                  -> analysis window around the sleep period
                  -> HMM smoothing (smooth_hypnogram)
                  -> metrics, transitions, cycles (src/sleep_metrics, src/analysis)
                  -> rule-based insights (src/sleep_insight_engine)

Stages come from the expert-scored hypnogram; no automatic staging model
is involved. Band power is intentionally not part of the output.
"""

import hashlib
import json
import math
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.analysis.sleep_cycles import detect_sleep_cycles
from src.analysis.transitions import transition_stability_metrics
from src.catalog import get_recording
from src.config import (
    ANALYSIS_CONFIG,
    DISCLAIMER,
    OUTPUT_DIR,
    PATTERN_CAVEATS,
    PIPELINE_VERSION,
    STAGES,
)
from src.io.hypnogram import sleep_period_bounds
from src.io.load_edf import load_edf
from src.postprocessing.hypnogram_smoothing import (
    calculate_smoothing_metrics,
    smooth_hypnogram,
)
from src.preprocessing.epoching import extract_stage_labels
from src.report.night_summary import night_summary
from src.sleep_insight_engine.engine import InsightEngine
from src.sleep_insight_engine.insight_generator import InsightGenerator
from src.sleep_metrics.basic_metrics import sleep_efficiency, total_sleep_time, waso
from src.sleep_metrics.stage_stats import stage_percentages

N_STAGES = 5  # W, N1, N2, N3, REM


class AnalysisError(RuntimeError):
    """The recording could not be analyzed (e.g. no scored sleep)."""


# ---------------------------------------------------------
# Public API
# ---------------------------------------------------------

def run_analysis(
    recording_id: str,
    use_cache: bool = True,
    refresh: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Analyze a preloaded recording, reusing a cached result when available.

    Raises
    ------
    RecordingNotFoundError
        Unknown recording, or one without a hypnogram.
    AnalysisError
        The recording has no analyzable sleep.
    """
    config = config or ANALYSIS_CONFIG
    recording = get_recording(recording_id)
    cache_path = _cache_path(recording_id, config)

    if use_cache and not refresh and cache_path.exists():
        return json.loads(cache_path.read_text())

    result = analyze_recording(recording, config)

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result))
    return result


def analyze_recording(recording: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Run the full pipeline for one catalog entry (no caching)."""
    epoch_sec = config["epoch_sec"]

    # Header only: hypnogram analysis does not need the signal samples
    raw = load_edf(recording["psg_path"], recording["hypnogram_path"], preload=False)
    labels_full = extract_stage_labels(raw, epoch_sec=epoch_sec)

    bounds = sleep_period_bounds(labels_full, pad_epochs=config["sleep_period_pad_epochs"])
    if bounds is None:
        raise AnalysisError(f"Recording {recording['recording_id']} has no scored sleep epochs.")
    start, end = bounds

    raw_stages = labels_full[start:end]
    smoothed = smooth_hypnogram(raw_stages, method=config["smoothing_method"])
    if not np.any(smoothed != 0):
        raise AnalysisError("No sleep epochs remain after smoothing.")

    summary = night_summary(smoothed, epoch_len_sec=epoch_sec)
    T = np.asarray(summary["stage_transitions"]["matrix"])
    cycles = detect_sleep_cycles(smoothed, epoch_length=epoch_sec)

    recording_start = raw.info["meas_date"]
    window_start = recording_start + timedelta(seconds=start * epoch_sec) if recording_start else None

    result = {
        "pipeline_version": PIPELINE_VERSION,
        "config": config,
        "disclaimer": DISCLAIMER,
        "stages": {str(k): v for k, v in STAGES.items()},
        "recording": {
            "recording_id": recording["recording_id"],
            "subject": recording["subject"],
            "night": recording["night"],
            "psg_file": Path(recording["psg_path"]).name,
            "hypnogram_file": Path(recording["hypnogram_path"]).name,
            "recording_start": recording_start.isoformat() if recording_start else None,
            "recording_hours": raw.n_times / raw.info["sfreq"] / 3600,
            "n_epochs_total": len(labels_full),
        },
        "analysis_window": {
            "start_epoch": start,
            "end_epoch": end,
            "n_epochs": end - start,
            "pad_minutes": config["sleep_period_pad_epochs"] * epoch_sec / 60,
            "start_time": window_start.isoformat() if window_start else None,
        },
        "overview": _overview(smoothed, summary, cycles, epoch_sec),
        "hypnogram": _hypnogram(raw_stages, smoothed, T, epoch_sec),
        "cycles": _cycles(smoothed, summary, cycles, epoch_sec),
        "report": _report(raw_stages, smoothed, summary, T, cycles, config),
    }
    return to_jsonable(result)


# ---------------------------------------------------------
# Page sections
# ---------------------------------------------------------

def _overview(smoothed, summary, cycles, epoch_sec):
    frag = summary["fragmentation"]
    tst = total_sleep_time(smoothed)
    tib = len(smoothed) * epoch_sec / 60
    se = sleep_efficiency(smoothed)
    waso_min = waso(smoothed)
    rem_pct = summary["rem"]["rem_density"]["rem_fraction"]
    n3_pct = summary["deep_sleep"]["n3_fraction_of_sleep"]

    metrics = {
        "total_sleep_time_min": tst,
        "time_in_window_min": tib,
        "sleep_efficiency": se,
        "waso_min": waso_min,
        "awakenings": frag["awakenings"],
        "rem_pct": rem_pct,
        "n3_pct": n3_pct,
        "sleep_latency_min": None,
    }
    unavailable = {
        "sleep_latency_min": (
            "Lights-off times are not part of the local Sleep-EDF data, so "
            "sleep latency cannot be measured."
        ),
    }
    text = (
        f"{tst / 60:.1f} h of sleep in a {tib / 60:.1f} h analysis window "
        f"(sleep efficiency {se:.0%}). {frag['awakenings']} awakenings and "
        f"{waso_min:.0f} min of wake after sleep onset. REM made up {rem_pct:.0%} "
        f"and N3 {n3_pct:.0%} of total sleep; {len(cycles)} NREM-REM cycles were detected."
    )
    return {
        "metrics": metrics,
        "unavailable": unavailable,
        "stage_distribution": {str(k): v for k, v in stage_percentages(smoothed).items()},
        "summary": text,
    }


def _hypnogram(raw_stages, smoothed, T, epoch_sec):
    T_full = np.zeros((N_STAGES, N_STAGES))
    T_full[: T.shape[0], : T.shape[1]] = T
    return {
        "epoch_sec": epoch_sec,
        "raw": raw_stages,
        "smoothed": smoothed,
        "smoothing_metrics": calculate_smoothing_metrics(raw_stages, smoothed),
        "transition_matrix": T_full,
        "transition_stability": transition_stability_metrics(T),
    }


def _cycles(smoothed, summary, cycles, epoch_sec):
    rows = []
    for c in cycles:
        segment = smoothed[c["start_epoch"]: c["end_epoch"] + 1]
        rows.append({
            **c,
            "rem_minutes": (c["rem_end_epoch"] - c["rem_start_epoch"] + 1) * epoch_sec / 60,
            "n3_minutes": int(np.sum(segment == 3)) * epoch_sec / 60,
        })
    return {
        "cycles": rows,
        "rem_latency_min": summary["rem"]["rem_latency_minutes"],
        "rem_density": summary["rem"]["rem_density"],
        "deep_sleep": summary["deep_sleep"],
    }


def _report(raw_stages, smoothed, summary, T, cycles, config):
    # Night-level features, as built in notebooks/03_sleep_quality_intelligence.ipynb
    features_df = pd.DataFrame([{
        **summary["fragmentation"],
        **summary["deep_sleep"],
        **summary["rem"]["rem_density"],
        "rem_latency_minutes": summary["rem"]["rem_latency_minutes"],
    }])
    cycles_df = pd.DataFrame(cycles) if cycles else None

    engine = InsightEngine(
        features_df=features_df,
        hypnogram_smooth=smoothed,
        trans_matrix=T,
        cycles_df=cycles_df,
        population_baseline=config["population_baseline"],
        raw_hypnogram=raw_stages,
        rule_params=config["rule_params"],
        implausible_transitions=config["implausible_transitions"],
    )
    results = engine.run()
    generated = InsightGenerator().generate(results)

    patterns = results["patterns_detected"]
    texts = generated["detailed_insights"]

    insights = []
    for pattern, text in zip(patterns, texts):
        notes = []
        metrics = dict(pattern["supporting_metrics"])
        if "sleep_onset_latency_min" in metrics:
            # Measured from the start of the analysis window, not lights-off
            metrics["sleep_onset_latency_min"] = None
            notes.append(
                "Sleep onset latency is not reported: it would be measured "
                "from the start of the analysis window, not from lights-off."
            )
        caveat = PATTERN_CAVEATS.get(pattern["pattern"])
        if caveat:
            notes.append(caveat)
        insights.append({
            "pattern": pattern["pattern"],
            "confidence": pattern["confidence"],
            "text": text,
            "evidence": pattern["evidence"],
            "supporting_metrics": metrics,
            "interpretation": pattern["clinical_interpretation"],
            "caveats": notes,
        })

    anomalies = [
        {**a, "text": text}
        for a, text in zip(results["transition_anomalies"], texts[len(patterns):])
    ]

    return {
        "summary": generated["summary"],
        "insights": insights,
        "transition_anomalies": anomalies,
        "high_confidence_patterns": generated["clinical_flags"],
        "confidence_overall": generated["confidence_overall"],
        "rules_evaluated": list(engine.rule_outputs),
    }


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def _cache_path(recording_id: str, config: Dict[str, Any]) -> Path:
    key = json.dumps({"version": PIPELINE_VERSION, "config": config}, sort_keys=True)
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return OUTPUT_DIR / f"{recording_id}_{digest}.json"


def to_jsonable(obj):
    """Convert NumPy/pandas values to plain Python; NaN/inf become None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj
