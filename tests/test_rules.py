import inspect

import numpy as np
import pandas as pd
import pytest

from src.analysis.sleep_cycles import detect_sleep_cycles
from src.analysis.transitions import transition_matrix
from src.config import ANALYSIS_CONFIG, POPULATION_BASELINE, RULE_PARAMS
from src.pipeline import analyze_recording
from src.sleep_insight_engine.anomaly_detection import TransitionAnomalyDetector
from src.sleep_insight_engine.engine import InsightEngine
from src.sleep_insight_engine.insight_generator import InsightGenerator
from src.sleep_insight_engine.rules.fragmented_n3 import FragmentedN3Rule
from src.sleep_insight_engine.rules.rem_rebound import REMReboundRule
from src.sleep_insight_engine.rules.sleep_restriction import SleepRestrictionRule

W, N1, N2, N3, REM = 0, 1, 2, 3, 4


def _night():
    """
    Synthetic healthy night (30 s epochs): REM ~23% of sleep with a 72 min
    latency, N3 ~20% in long bouts split across the first two cycles.
    """
    blocks = [
        (W, 20),
        (N1, 4), (N2, 60), (N3, 60), (N2, 20), (REM, 20),   # cycle 1
        (N2, 60), (N3, 50), (N2, 20), (REM, 30),            # cycle 2
        (N2, 80), (REM, 40),                                # cycle 3
        (N2, 80), (REM, 40),                                # cycle 4
        (W, 20),
    ]
    return np.concatenate([np.full(n, s) for s, n in blocks])


def _patterns(hypno):
    engine = InsightEngine(
        features_df=pd.DataFrame(),
        hypnogram_smooth=hypno,
        trans_matrix=transition_matrix(hypno),
        cycles_df=pd.DataFrame(detect_sleep_cycles(hypno)),
        population_baseline=POPULATION_BASELINE,
        rule_params=RULE_PARAMS,
    )
    return sorted(p["pattern"] for p in engine.run()["patterns_detected"])


def _sleep_bounds(hypno):
    idx = np.flatnonzero(hypno != W)
    return idx[0], idx[-1] + 1


@pytest.mark.parametrize("rule_cls", [REMReboundRule, FragmentedN3Rule, SleepRestrictionRule])
def test_constructor_defaults_match_config(rule_cls):
    params = inspect.signature(rule_cls).parameters
    for name, value in RULE_PARAMS[rule_cls.__name__].items():
        assert params[name].default == value, f"{rule_cls.__name__}.{name}"


def test_normal_night_fires_nothing():
    assert _patterns(_night()) == []


def test_rem_rebound_needs_elevated_rem_and_short_latency():
    hypno = _night()
    onset, offset = _sleep_bounds(hypno)

    # Short latency alone is not enough
    short_latency = hypno.copy()
    short_latency[onset + 40: onset + 60] = REM
    assert "REM_REBOUND" not in _patterns(short_latency)

    # Elevated REM share alone is not enough
    more_rem = hypno.copy()
    late = np.arange(offset - (offset - onset) // 3, offset)
    more_rem[late[more_rem[late] == N2]] = REM
    assert "REM_REBOUND" not in _patterns(more_rem)

    both = more_rem.copy()
    both[onset + 40: onset + 60] = REM
    assert _patterns(both) == ["REM_REBOUND"]


def test_fragmented_n3_needs_short_episodes():
    hypno = _night()
    n3_idx = np.flatnonzero(hypno == N3)
    hypno[n3_idx[::3]] = N2  # bouts of 2 epochs, N3 still >10% of sleep
    assert _patterns(hypno) == ["FRAGMENTED_N3"]


def test_fragmented_n3_ignores_scarce_n3():
    hypno = _night()
    n3_idx = np.flatnonzero(hypno == N3)
    hypno[n3_idx[::2]] = N2  # short bouts, but N3 drops below 10% of sleep
    hypno[n3_idx[1::4]] = N2
    assert "FRAGMENTED_N3" not in _patterns(hypno)


def test_sleep_restriction_needs_front_loaded_n3_and_rem_signal():
    hypno = _night()
    onset, offset = _sleep_bounds(hypno)
    later = np.arange(onset + (offset - onset) // 3, offset)

    front_loaded = hypno.copy()
    front_loaded[later[front_loaded[later] == N3]] = N2
    assert "SLEEP_RESTRICTION" not in _patterns(front_loaded)

    delayed = front_loaded.copy()
    early = np.arange(onset, onset + 300)  # first 150 min
    delayed[early[delayed[early] == REM]] = N2
    assert _patterns(delayed) == ["SLEEP_RESTRICTION"]


def test_implausible_transitions_counted_on_raw_scores():
    raw = np.array([W, W, N3, N3, N2, N3, REM, REM, -1, N3, REM])
    counts = transition_matrix(raw, normalize=False)
    anomalies = TransitionAnomalyDetector().detect(
        trans_matrix=transition_matrix(raw), transition_counts=counts
    )
    found = {a["anomaly"]: a["count"] for a in anomalies}
    # -1 (unscored) epochs break the sequence: N3 -> -1 -> N3 is not counted
    assert found == {"W_TO_N3_IMPLAUSIBLE": 1, "N3_TO_REM_IMPLAUSIBLE": 2}


def test_engine_without_raw_scores_skips_implausible_check():
    hypno = np.array([W, N3, REM])
    engine = InsightEngine(pd.DataFrame(), hypno, transition_matrix(hypno))
    assert engine.run()["transition_anomalies"] == []


def test_sleep_restriction_text_lists_only_fired_evidence():
    text = InsightGenerator()._pattern_to_text({
        "pattern": "SLEEP_RESTRICTION",
        "confidence": 0.5,
        "evidence": [],
        "evidence_keys": ["front_loaded_n3", "delayed_rem"],
    })
    assert "delayed" in text
    assert "reduced" not in text
    assert "onset was rapid" not in text


def test_reference_night_fires_no_rules(reference_recording):
    """SC4002 fired no rule in the 2026-11-13 calibration run."""
    report = analyze_recording(reference_recording, ANALYSIS_CONFIG)["report"]
    assert report["insights"] == []
    assert report["transition_anomalies"] == []
