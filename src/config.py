"""
Shared configuration for the NSIE analysis pipeline.

Everything that affects analysis results lives in ANALYSIS_CONFIG so the
result cache can be keyed on it.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Folder scanned for preloaded Sleep-EDF recordings
DATA_DIR = Path(os.environ.get("NSIE_DATA_DIR", PROJECT_ROOT / "data" / "raw_sleep_edf"))

# Cached pipeline results (one JSON per recording + config)
OUTPUT_DIR = Path(os.environ.get("NSIE_OUTPUT_DIR", PROJECT_ROOT / "outputs"))

# Automatic sleep staging for recordings without a hypnogram. The model and
# its code live in the separate sleepstage-model project.
SLEEPSTAGE_DIR = Path(os.environ.get("NSIE_SLEEPSTAGE_DIR", PROJECT_ROOT.parent / "sleepstage-model"))
STAGING_MODEL = os.environ.get("NSIE_STAGING_MODEL", "sleepstager-v2")

# Bump when pipeline output changes so stale cache files are not reused
PIPELINE_VERSION = "2"

EPOCH_SEC = 30

# Stage encoding used across src/ (see src/io/hypnogram.py)
STAGES = {
    -1: {"label": "Unscored", "color": "#BDBDBD"},
    0: {"label": "W", "color": "#FFD700"},
    1: {"label": "N1", "color": "#87CEFA"},
    2: {"label": "N2", "color": "#4682B4"},
    3: {"label": "N3", "color": "#00008B"},
    4: {"label": "REM", "color": "#FF69B4"},
}

# Population baselines used by the insight rules (fractions of total sleep).
# Taken from notebooks/04_insight_engine_validation.ipynb.
POPULATION_BASELINE = {
    "rem_pct_mean": 0.22, "rem_pct_std": 0.05,
    "n3_pct_mean": 0.18, "n3_pct_std": 0.04,
    "sleep_efficiency_mean": 0.90, "sleep_efficiency_std": 0.05,
}

# Insight-rule thresholds, passed to each rule's constructor by InsightEngine.
# Calibrated on 2026-11-13 against the 37 Sleep Cassette nights: each rule
# fires on 2-3 nights. These are exploratory, not clinically validated.
RULE_PARAMS = {
    "REMReboundRule": {
        # REM share of sleep at least this many SDs above the baseline...
        "min_rem_z": 1.0,
        # ...and first REM sooner than this after sleep onset
        "max_rem_latency_min": 60.0,
    },
    "FragmentedN3Rule": {
        # N3 must be at least this fraction of total sleep to be "present"
        "min_n3_pct": 0.10,
        # Mean N3 episode shorter than this (epochs) counts as fragmented
        "short_episode_threshold": 4,
    },
    "SleepRestrictionRule": {
        # Required: this share of N3 falls in the first third of the sleep period
        "early_n3_ratio_thresh": 0.8,
        "min_n3_pct": 0.05,
        # Plus at least one: REM below baseline mean minus this...
        "rem_reduction_thresh": 0.05,
        # ...or first REM later than this after sleep onset
        "rem_latency_thresh_min": 120.0,
    },
}

# Stage transitions that should not occur epoch-to-epoch in expert scoring.
# Checked on the raw scores: the HMM smoothing forbids them by construction.
IMPLAUSIBLE_TRANSITIONS = [(0, 3), (3, 4)]  # W -> N3, N3 -> REM

ANALYSIS_CONFIG = {
    "epoch_sec": EPOCH_SEC,
    # Same smoothing as notebooks/03_sleep_quality_intelligence.ipynb
    "smoothing_method": "hmm",
    # Analysis window: 30 min of padding around the scored sleep period
    "sleep_period_pad_epochs": 60,
    "population_baseline": POPULATION_BASELINE,
    "rule_params": RULE_PARAMS,
    "implausible_transitions": IMPLAUSIBLE_TRANSITIONS,
}

# Shown next to rule outputs whose thresholds are known to be uncalibrated
PATTERN_CAVEATS = {}

DISCLAIMER = (
    "Exploratory research and portfolio tool. Results are derived from "
    "expert-scored Sleep-EDF hypnograms with simple rules that are not "
    "clinically validated, and are not medical diagnoses or recommendations."
)
