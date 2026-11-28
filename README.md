# Sleep Architecture Analysis from Raw EEG (Sleep-EDF)

## NeuroSleep Insight Engine app (demo)

An interactive app on top of the notebook analysis. Pick a subject and night
from the preloaded Sleep-EDF recordings and browse Overview, Raw Signals, Hypnogram,
Sleep Cycles, Nightly Report and About pages. It is an exploratory portfolio
tool, not a diagnostic device.

```text
Streamlit (app.py, pages/, frontend/)
   → FastAPI (backend/main.py, backend/schemas.py)
   → src/pipeline.py  (reuses src/ analysis modules)
   → data/raw_sleep_edf/*.edf
   → outputs/<recording>_<config-hash>.json  (result cache)
```

### Setup

```bash
pip install -r requirements.txt
```

Recordings are read from `data/raw_sleep_edf/` (override with `NSIE_DATA_DIR`).
A recording is selectable when both its `-PSG.edf` and `-Hypnogram.edf`
files are present.

### Run

From the project root, start the backend:

```bash
uvicorn backend.main:app --port 8000
```

Then, in a second terminal, start the frontend:

```bash
streamlit run app.py
```

Open http://localhost:8501, choose a subject and night in the sidebar and
click **Load recording**. Set `NSIE_API_URL` if the backend is not on
`http://127.0.0.1:8000`.

API endpoints: `GET /recordings`, `GET /recordings/{id}/analysis?refresh=false`

### Predict Stages page (recordings without a hypnogram)

The **Predict Stages** page stages a PSG `.edf` file that has no expert
hypnogram, either uploaded or picked from the data folder, with the trained
model from the separate `sleepstage-model` project (`../sleepstage-model`,
override with `NSIE_SLEEPSTAGE_DIR`; model `sleepstager-v2`, override with
`NSIE_STAGING_MODEL`). The file needs the EEG Fpz-Cz, EEG Pz-Oz and
EOG horizontal channels.

The page shows the predicted hypnogram, the model's confidence per epoch,
basic sleep metrics, and a CSV download. When an expert hypnogram exists,
it also shows the agreement with the expert.

Endpoints: `GET /staging/model`, `POST /staging/predict?filename=...` (raw
EDF bytes as `application/octet-stream`), `GET /recordings/{id}/predicted-stages`.
(interactive docs at http://localhost:8000/docs).

### Tests

```bash
python -m pytest tests
```

The pipeline and API tests use recording `SC4002` and are skipped if it is
not in the data folder.

### Analysis choices

- Stages are the expert hypnogram scores, HMM-smoothed (as in
  `notebooks/03_sleep_quality_intelligence.ipynb`).
- Each night is analyzed from 30 min before the first sleep epoch to 30 min
  after the last; sleep efficiency uses this window as time in bed.
- Sleep latency is reported as unavailable (no lights-off times).
- Band-power analysis stays in the notebooks; EDF upload is planned.
- Settings live in `src/config.py`; changing them invalidates the cache.

This project analyzes overnight sleep recordings from the Sleep-EDF dataset,
transforming raw polysomnography (PSG) signals and expert annotations into
interpretable sleep architecture metrics.

## Motivation
Sleep architecture is a foundational concept in neuroscience and clinical sleep
medicine. This project aims to:
- Demonstrate end-to-end EEG analysis
- Bridge signal-level data and physiological interpretation
- Serve as a research-oriented portfolio for computational neuroscience

## Dataset
- Sleep-EDF Expanded (PhysioNet)
- EEG (Fpz-Cz, Pz-Oz), EOG, EMG
- 30-second expert-labeled sleep stages

## Sprint 1–2 Scope
- Raw data loading and schema definition
- Hypnogram visualization
- Signal-level EEG plots
- Core sleep metrics (TST, WASO, SE)
- Sleep stage distributions
- Initial sleep cycle detection

## Outputs
- Public EDA notebook (GitHub Pages)
- Reproducible Python modules
- Interpretable sleep architecture figures

## Future Work
- Artifact-aware cycle detection
- Inter-stage transition modeling
- CNN/transformer-based stage classification

## Sprint 2: Preprocessing, Smoothing, and Cycle Detection
- Signal filtering and segmentation
- Multiple stage smoothing methods
- Kalman and HMM-based temporal modeling
- Sleep cycle detection from smoothed stages
