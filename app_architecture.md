# NeuroSleep Insight Engine (NSIE): App Architecture Brief

## 1. Project Goal

Build a portfolio-ready Sleep-EDF analytics application that turns the project's existing sleep-analysis notebooks into a reusable pipeline and a simple interactive web app.

The application should present:
1. **Overview** — sleep metrics and a high-level nightly summary
2. **Hypnogram** — sleep-stage timeline and transition analysis
3. **Sleep Cycles** — cycle structure and continuity metrics
4. **Nightly Report** — rule-based insights with supporting evidence
5. **About / Methodology** — dataset, methods, architecture, and limitations

This is a research and portfolio tool, not a diagnostic medical device. Do not present results as medical diagnoses or treatment recommendations.

## 2. Current Notebook-to-Frontend Mapping

Use existing notebook work as the source of truth. Inspect the repository and notebooks before creating new implementations. Reuse existing functions and outputs wherever practical.

| Frontend page | Existing analysis source | Purpose |
|---|---|---|
| Overview | Sprint 2, Notebook 2 | Sleep metrics and nightly summary |
| Hypnogram | Sprint 2, Notebook 2 + Sprint 3, Notebook 3 (first notebook) | Sleep-stage timeline, smoothing, and transitions |
| Sleep Cycles | Sprint 3, Notebook 3 (second notebook) | Cycle segmentation, cycle-level metrics, and continuity |
| Nightly Report | Sprint 4, Notebook 4 | Rule-based insights and explanations |
| About / Methodology | Project documentation | Dataset, methods, pipeline, and limitations |

**Explicit exclusion:** Band-power visualizations from Sprint 3 are not part of the frontend. Keep them in the notebooks or technical documentation unless this requirement is explicitly changed.

## 3. User and Data-Loading Flow

### Phase 1 — Initial demo

Implement **patient/recording-night selection from dropdowns** using the available Sleep-EDF dataset.

Expected flow:
1. User selects a patient or subject.
2. User selects an available recording/night.
3. User loads the recording's analysis results.
4. The app displays the Overview, Hypnogram, Sleep Cycles, and Nightly Report pages for that selected recording.

Use only recording IDs that actually exist in the available dataset. Provide a clear message if a recording or required output is missing.

### Phase 2 — Future enhancement

After the core app and pipeline are stable, add **EDF file upload**. Uploaded files should use the same analysis pipeline as preloaded recordings; do not create a separate implementation of the analysis logic.

## 4. Proposed Technical Architecture

- **Frontend:** Streamlit
- **Backend API:** FastAPI
- **Analysis layer:** reusable Python modules extracted from notebook logic
- **Data:** Sleep-EDF PSG recordings and corresponding hypnogram annotations
- **Outputs:** structured metrics, stage sequences, cycle summaries, and generated insights

Conceptual request flow:

`Streamlit UI → FastAPI endpoints → reusable sleep-analysis pipeline → Sleep-EDF data / annotations → structured results → UI`

Keep the analysis logic independent of Streamlit and FastAPI so it can be tested and reused.

## 5. Proposed Folder Structure

Treat this as a target structure, not a mandate to rename every existing file. First inspect the repository, identify the current modules, and adapt this structure to what already exists.

```text
neurosleep-insight-engine/
├── app.py                     # Streamlit entry point
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Hypnogram.py
│   ├── 3_Sleep_Cycles.py
│   ├── 4_Nightly_Report.py
│   └── 5_About.py
├── backend/
│   ├── main.py                # FastAPI app and endpoints
│   └── schemas.py             # Request/response models
├── src/
│   ├── pipeline.py            # Orchestrates analysis
│   ├── preprocessing.py
│   ├── artifact_removal.py
│   ├── sleep_staging.py
│   ├── sleep_metrics.py
│   ├── sleep_cycles.py
│   └── insight_engine.py
├── sleep_edf_raw/             # Existing input data location, if applicable
├── outputs/                   # Generated/cached analysis results, if needed
├── notebooks/                 # Existing research notebooks
├── tests/
├── requirements.txt
└── README.md
```

Some module names above are illustrative. Before creating a module, check whether equivalent functionality already exists. Preserve current naming conventions and avoid duplicate implementations.

## 6. Frontend Requirements

### Overview
Primary question: “What does this night's sleep look like at a glance?”

Use the metrics already calculated by the existing notebooks. Candidate elements, where data is available:
- Total Sleep Time
- Sleep Efficiency
- Sleep Latency
- Wake After Sleep Onset (WASO)
- Number of awakenings
- REM percentage
- N3 percentage
- Sleep-stage distribution chart
- Compact timeline preview
- Brief summary of the night's metrics

Do not fabricate missing metrics. Confirm the definitions and units in the current analysis code.

### Hypnogram
- Full-night sleep-stage timeline
- Raw versus smoothed hypnogram display, if both sequences are available
- Transition matrix heatmap, if already calculated or straightforward to derive from the existing stage sequence
- Transition statistics where supported by the existing code

Clearly label stage names and axes. Keep stage labels and colors consistent across pages.

### Sleep Cycles
- Sleep-cycle segmentation visualization
- Cycle summary table, where supported:
  - Cycle ID
  - Duration
  - REM duration
  - N3 duration
- REM latency, deep-sleep continuity, or REM-density metrics only if the existing pipeline calculates them reliably

Do not imply that cycle boundaries or metrics are clinically validated unless there is evidence supporting that claim.

### Nightly Report
- Rule-based insight cards from Sprint 4
- Explanation for each insight
- Evidence/metrics that triggered each insight
- A concise nightly summary

Use only insight rules implemented in the project. Do not invent new rules or claim medical significance. Distinguish observations from clinical conclusions.

### About / Methodology
Briefly document:
- Project purpose
- Sleep-EDF dataset and annotation source
- Analysis pipeline
- Preprocessing and smoothing methods actually used
- Sleep-stage and cycle-analysis methods
- Insight-generation approach
- Known limitations and non-diagnostic intended use

## 7. API and Pipeline Expectations

Design the pipeline to accept a selected recording identifier and return structured results. Exact function names and response schemas should be chosen after inspecting the existing code.

Potential API capabilities:
- List available subjects/recordings
- Run or retrieve analysis for a selected recording
- Return overview metrics
- Return hypnogram/stage-sequence data
- Return sleep-cycle summaries
- Return nightly insights/report

Avoid rerunning expensive processing on every page navigation if results can safely be cached. Make cache keys specific to the recording and relevant processing configuration.

Keep API responses serializable (for example, dictionaries/lists with numbers, strings, and nulls rather than raw NumPy arrays or MNE objects).

## 8. Engineering Principles

- **Inspect before changing:** review the repository, notebook outputs, existing modules, and dependencies first.
- **Reuse existing work:** do not rewrite analysis methods simply to fit the proposed folder names.
- **Separate concerns:** UI, API, and analysis logic should remain distinct.
- **Incremental changes:** implement a small working end-to-end path before expanding all pages.
- **Reproducibility:** use the same input recording and processing settings to produce consistent results.
- **Validation:** handle missing files, missing annotations, unavailable metrics, and processing errors clearly.
- **Testing:** add focused tests for pipeline functions and API responses where practical.
- **No fabricated outputs:** display only values actually calculated or clearly mark unavailable values.
- **No medical claims:** present the application as an exploratory sleep-analysis portfolio project, not a diagnostic tool.
- **Avoid scope creep:** band-power visualizations are excluded from the frontend; EDF upload is deferred to Phase 2.

## 9. Suggested Implementation Sequence

1. Inspect the repository and map each notebook's relevant outputs/functions to the current code.
2. Identify the smallest reusable pipeline for one preloaded recording.
3. Define a structured result object/schema for metrics, hypnogram, cycles, and insights.
4. Build the patient/recording dropdown flow.
5. Implement the Overview page end to end.
6. Add Hypnogram, Sleep Cycles, and Nightly Report using the same selected recording.
7. Add loading/error states and tests.
8. Write setup/run instructions and document the architecture.
9. Only after the demo is stable, plan and implement EDF upload.

## 10. Definition of Done for the Initial Demo

- User can select an available patient/recording from dropdowns.
- The app shows results for that exact recording across all four analysis pages.
- Displayed metrics and insights come from the existing analysis pipeline.
- Missing or failed analysis is reported clearly rather than replaced with made-up data.
- Band-power visualizations are absent from the frontend.
- The app can be run locally using documented instructions.
- Core analysis logic can be tested without launching the Streamlit UI.
- The About page/README explains the dataset, methods, and limitations.
