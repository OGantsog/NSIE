import json

import numpy as np
import pytest

from src.catalog import RecordingNotFoundError
from src.config import ANALYSIS_CONFIG
from src.io.hypnogram import sleep_period_bounds
from src.io.load_edf import load_edf
from src.pipeline import analyze_recording, run_analysis, to_jsonable
from src.postprocessing.hypnogram_smoothing import smooth_hypnogram
from src.preprocessing.epoching import extract_stage_labels
from src.sleep_metrics.basic_metrics import sleep_efficiency, total_sleep_time, waso
from src.sleep_metrics.rem import rem_density


def test_sleep_period_bounds():
    stages = np.array([0] * 100 + [2, 3, 0, 4] + [0] * 100 + [-1] * 5)
    assert sleep_period_bounds(stages, pad_epochs=10) == (90, 114)
    assert sleep_period_bounds(stages, pad_epochs=500) == (0, len(stages))
    assert sleep_period_bounds(np.zeros(10, dtype=int)) is None


def test_to_jsonable():
    out = to_jsonable({1: np.int64(2), "a": np.array([1.5, np.nan]), "b": (np.bool_(True),)})
    assert out == {"1": 2, "a": [1.5, None], "b": [True]}


@pytest.fixture(scope="module")
def result(reference_recording):
    return analyze_recording(reference_recording, ANALYSIS_CONFIG)


def test_result_is_strict_json(result):
    json.dumps(result, allow_nan=False)
    assert set(result) >= {"recording", "analysis_window", "overview", "hypnogram", "cycles", "report"}


def test_metrics_match_existing_functions(reference_recording, result):
    """The pipeline must report exactly what the src functions compute."""
    raw = load_edf(reference_recording["psg_path"], reference_recording["hypnogram_path"], preload=False)
    labels = extract_stage_labels(raw)
    start, end = sleep_period_bounds(labels, ANALYSIS_CONFIG["sleep_period_pad_epochs"])
    smoothed = smooth_hypnogram(labels[start:end], method=ANALYSIS_CONFIG["smoothing_method"])

    m = result["overview"]["metrics"]
    assert m["total_sleep_time_min"] == pytest.approx(total_sleep_time(smoothed))
    assert m["sleep_efficiency"] == pytest.approx(sleep_efficiency(smoothed))
    assert m["waso_min"] == pytest.approx(waso(smoothed))
    assert m["rem_pct"] == pytest.approx(rem_density(smoothed)["rem_fraction"])
    assert result["hypnogram"]["smoothed"] == smoothed.tolist()
    assert result["analysis_window"]["start_epoch"] == start
    assert result["analysis_window"]["end_epoch"] == end


def test_section_shapes(result):
    hyp = result["hypnogram"]
    assert len(hyp["raw"]) == len(hyp["smoothed"]) == result["analysis_window"]["n_epochs"]
    assert np.array(hyp["transition_matrix"]).shape == (5, 5)

    assert result["overview"]["metrics"]["sleep_latency_min"] is None
    assert "sleep_latency_min" in result["overview"]["unavailable"]

    for c in result["cycles"]["cycles"]:
        assert c["start_epoch"] <= c["rem_start_epoch"] <= c["rem_end_epoch"] == c["end_epoch"]
        assert 0 <= c["n3_minutes"] <= c["duration_minutes"]

    for insight in result["report"]["insights"]:
        assert {"pattern", "confidence", "evidence", "supporting_metrics", "caveats"} <= set(insight)


def test_run_analysis_caches(reference_recording):
    first = run_analysis(reference_recording["recording_id"])
    second = run_analysis(reference_recording["recording_id"])
    assert first == second


def test_unknown_recording():
    with pytest.raises(RecordingNotFoundError):
        run_analysis("SC4999")
