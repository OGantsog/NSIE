import streamlit as st

from frontend.selection import render_sidebar

st.title("About / Methodology")

render_sidebar()

st.markdown("""
### Purpose
An exploratory portfolio project that turns the project's sleep-analysis
notebooks into a reusable pipeline and an interactive app. It is **not a
diagnostic medical device**, and nothing here is a diagnosis or treatment
recommendation.

### Dataset
- **Sleep-EDF Expanded, Sleep Cassette study** (PhysioNet): overnight PSG of
  healthy adults, two nights per subject.
- Recordings are named `SC4<subject><night>`; the app lists every pair of
  PSG and hypnogram files found in `data/raw_sleep_edf/`. A PSG without a
  hypnogram cannot be selected.
- Sleep stages are **expert manual scores** (Rechtschaffen & Kales) in 30 s
  epochs. Stages 3 and 4 are merged into N3. "Movement time" and "?" epochs
  are treated as unscored.

### Predict Stages (automatic staging)
For a PSG **without** a hypnogram, the Predict Stages page uses a model
trained in the companion project `sleepstage-model`. The model is XGBoost on
spectral and time-domain EEG/EOG features with neighbouring-epoch context,
trained on all 153 Sleep Cassette nights from 78 subjects. In subject-wise
cross-validation it reaches accuracy ≈ 83% and Cohen's κ ≈ 0.77 against expert scoring.
N1 is the least reliable stage.

### Pipeline
`Streamlit UI → FastAPI → src/pipeline.py → Sleep-EDF hypnogram → JSON results`

1. **Labels**: hypnogram annotations → per-epoch stages
   (`src/preprocessing/epoching.py`). Only the PSG header is read; the EEG
   signal is not needed for these analyses.
2. **Analysis window**: Sleep-EDF recordings last ~20+ h. The window runs
   from 30 min before the first scored sleep epoch to 30 min after the last
   (the MNE Sleep-EDF tutorial convention). Sleep efficiency uses this window
   as time in bed.
3. **Smoothing**: Viterbi decoding of a 5-state HMM with a default
   physiological transition matrix (`src/postprocessing/hypnogram_smoothing.py`).
4. **Metrics**: total sleep time, WASO, efficiency, stage percentages,
   fragmentation, REM and N3 continuity (`src/sleep_metrics/`).
5. **Transitions and cycles**: transition matrix (`src/analysis/transitions.py`)
   and rule-based NREM-REM cycle detection (`src/analysis/sleep_cycles.py`).
6. **Insights**: three rules (`src/sleep_insight_engine/rules/`) with
   thresholds in `src/config.py`, compared against fixed population baselines:
   - **REM rebound**: REM at least 1 SD above the baseline share of sleep
     (≥ 27%) *and* REM latency under 60 min.
   - **Fragmented N3**: N3 at least 10% of sleep *and* a mean N3 episode
     shorter than 4 epochs (2 min).
   - **Sleep restriction**: more than 80% of N3 in the first third of the
     sleep period *and* reduced REM (< 17% of sleep) or REM latency over 120 min.
   - **Transition anomalies**: W → N3 and N3 → REM transitions counted in the
     expert-scored hypnogram.

Results are cached per recording and configuration in `outputs/`.

### Not included
- **Automatic sleep staging**: stages are the experts' scores, not model output.
- **EEG band power**: computed in the research notebooks only.
- **EDF upload**: planned for a later version.

### Known limitations
- **Sleep latency** is not reported: lights-off times are not in the local data.
- The insight-rule thresholds were **chosen by looking at these 37 nights**
  (each rule fires on 2-3 of them). They follow conventional values but are
  not clinically validated.
- Sleep onset latency, a key sign of sleep restriction, cannot be used
  without lights-off times, so that rule relies on N3 and REM timing only.
- Cycle boundaries come from a simple heuristic and are not clinically validated.
- The HMM smoothing can change expert-scored epochs; agreement is shown on
  the Hypnogram page.
- Population baselines are fixed literature-style values, not derived from
  this dataset.
""")
