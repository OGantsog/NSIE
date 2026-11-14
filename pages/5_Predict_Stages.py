"""
Predict sleep stages for a PSG recording that has no expert hypnogram.

Independent of the sidebar recording selector: the user uploads an EDF file
(or picks a PSG from the data folder) and the backend's sleep-staging model
predicts one stage per 30 s epoch.
"""

import io

import pandas as pd
import streamlit as st

from frontend.api import (
    BackendError,
    fetch_recordings,
    fetch_staging_model,
    predict_dataset_recording,
    predict_uploaded_edf,
)
from frontend.charts import (
    confidence_figure,
    confusion_figure,
    epoch_times,
    hypnogram_figure,
    overlay_figure,
    stage_minutes_figure,
)

RESULT = "nsie_staging_result"

st.title("Predict Sleep Stages")
st.write(
    "Stage a polysomnography recording **without** an expert hypnogram. A machine-learning "
    "model predicts one sleep stage per 30-second epoch from the EEG and EOG signals."
)

# --------------------------------------------------------------------- model
try:
    model = fetch_staging_model()
except BackendError as e:
    st.error(f"The sleep-staging model is unavailable: {e}")
    st.stop()

st.caption(
    f"Model **{model['name']}** ({model['description'].split(' (')[0]}), trained on "
    f"{model['training_nights']} Sleep-EDF nights from {model['training_subjects']} subjects. "
    f"Expected agreement with an expert on a new person: accuracy ≈ {model['cv_accuracy']:.0%}, "
    f"Cohen's κ ≈ {model['cv_kappa']:.2f} ({model['cv_scheme']}). "
    f"Requires channels {', '.join(model['channels'])}."
)

# --------------------------------------------------------------------- input
source = st.radio("Recording", ["Upload a PSG file (.edf)", "Use a PSG from the dataset"], horizontal=True)

if source.startswith("Upload"):
    uploaded = st.file_uploader(
        "PSG recording in EDF format (Sleep-EDF style *-PSG.edf). The hypnogram file is not needed.",
        type=["edf"],
    )
    if uploaded is not None and st.button("Predict stages", type="primary"):
        with st.spinner(f"Predicting sleep stages for {uploaded.name}..."):
            try:
                st.session_state[RESULT] = predict_uploaded_edf(uploaded.getvalue(), uploaded.name)
            except BackendError as e:
                st.session_state.pop(RESULT, None)
                st.error(f"Could not stage {uploaded.name}: {e}")
else:
    try:
        recs = [r for r in fetch_recordings() if r["psg_file"]]
    except BackendError as e:
        st.error(str(e))
        st.stop()
    labels = {
        r["recording_id"]: f"{r['recording_id']} · subject {r['subject']}, night {r['night']}"
        + ("" if r["hypnogram_file"] else " · no expert hypnogram")
        for r in recs
    }
    rec_id = st.selectbox("PSG file", list(labels), format_func=labels.get)
    st.caption("If the recording has an expert hypnogram, the prediction is compared with it below.")
    if st.button("Predict stages", type="primary"):
        with st.spinner(f"Predicting sleep stages for {rec_id}..."):
            try:
                st.session_state[RESULT] = predict_dataset_recording(rec_id)
            except BackendError as e:
                st.session_state.pop(RESULT, None)
                st.error(f"Could not stage {rec_id}: {e}")

res = st.session_state.get(RESULT)
if not res:
    st.info("Choose a recording and click **Predict stages**.")
    st.stop()

# ------------------------------------------------------------------- results
rec, win, hyp, summ, comp = res["recording"], res["analysis_window"], res["hypnogram"], res["summary"], res["comparison"]

st.divider()
st.subheader(f"Predicted hypnogram · {rec['source']}")
st.caption(
    f"Recording length {rec['recording_hours']:.1f} h. Analysis window: {win['basis']} "
    f"± {win['pad_minutes']:.0f} min ({win['n_epochs'] * hyp['epoch_sec'] / 3600:.1f} h). "
    f"{res['disclaimer']}"
)
if rec["in_training_data"]:
    st.warning(
        "This night is part of the model's training data, so the agreement with the expert "
        "shown below is optimistic. Use the expected agreement above for new recordings."
    )

c = st.columns(6)
c[0].metric("Time in window", f"{summ['time_in_window_min'] / 60:.1f} h")
c[1].metric("Total sleep time", f"{summ['total_sleep_time_min'] / 60:.1f} h")
c[2].metric("Sleep efficiency", "n/a" if summ["sleep_efficiency"] is None else f"{summ['sleep_efficiency']:.0%}")
c[3].metric("WASO", "n/a" if summ["waso_min"] is None else f"{summ['waso_min']:.0f} min")
c[4].metric("Awakenings", f"{summ['awakenings']}")
c[5].metric("Confidence", f"{summ['mean_confidence']:.0%}",
            help=f"{summ['low_confidence_share']:.0%} of epochs are below {summ['low_confidence_threshold']:.0%} confidence.")

whole = st.toggle("Show the whole recording", value=False,
                  help="By default only the predicted sleep period ± 30 min is shown.")
if whole:
    view = {"stages": res["stages"], "hypnogram": {"epoch_sec": hyp["epoch_sec"]},
            "analysis_window": {"start_time": rec["recording_start"]}}
    predicted, expert = hyp["predicted_full"], hyp["expert_full"]
else:
    view = res
    predicted, expert = hyp["predicted"], hyp["expert"]

if expert is not None and st.toggle("Overlay the expert hypnogram", value=False):
    st.plotly_chart(overlay_figure(view, [
        ("Expert (manual scoring)", expert, "#9E9E9E", 1),
        ("Predicted", predicted, "#1f77b4", 2),
    ]), use_container_width=True)
else:
    st.plotly_chart(hypnogram_figure(view, predicted, name="Predicted", height=360), use_container_width=True)

if not whole:
    st.markdown("**Model confidence** (probability of the predicted stage)")
    st.plotly_chart(confidence_figure(view, hyp["confidence"], summ["low_confidence_threshold"]),
                    use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Time per stage")
    st.plotly_chart(stage_minutes_figure(res, summ["stage_minutes"], comp["expert_minutes"] if comp else None),
                    use_container_width=True)
with right:
    if comp:
        st.subheader("Agreement with the expert")
        a, b = st.columns(2)
        a.metric("Epoch agreement", f"{comp['accuracy']:.1%}")
        b.metric("Cohen's κ", f"{comp['kappa']:.2f}")
        st.plotly_chart(confusion_figure(res, comp["confusion"], height=320), use_container_width=True)
        st.caption(f"{comp['n_scored_epochs']} expert-scored epochs in the window. Rows: expert stage; "
                   "columns: predicted stage; cells: share of the expert row.")
    else:
        st.subheader("Stage shares")
        dist = summ["stage_distribution"]
        st.dataframe(pd.DataFrame({
            "Stage": [res["stages"][k]["label"] for k in ("1", "2", "3", "4")],
            "% of total sleep": [f"{dist.get(k, 0) * 100:.1f}%" for k in ("1", "2", "3", "4")],
        }), hide_index=True, use_container_width=True)
        st.caption("No expert hypnogram is available for this recording, so the prediction cannot be scored.")

# ------------------------------------------------------------------ download
times = epoch_times(res, len(hyp["predicted"]))
table = pd.DataFrame({
    "epoch": range(win["start_epoch"], win["end_epoch"]),
    "time": [str(t) for t in times],
    "predicted_stage": [res["stages"][str(s)]["label"] for s in hyp["predicted"]],
    "confidence": hyp["confidence"],
    **{f"p_{res['stages'][str(k)]['label']}": [p[k] for p in hyp["probabilities"]] for k in range(5)},
})
if hyp["expert"] is not None:
    table["expert_stage"] = [res["stages"][str(s)]["label"] for s in hyp["expert"]]
buf = io.StringIO()
table.to_csv(buf, index=False)
st.download_button("Download predicted stages (CSV)", buf.getvalue(),
                   file_name=f"{rec['source'].rsplit('.', 1)[0]}_predicted_stages.csv", mime="text/csv")

st.caption(
    "Method: 74 spectral and time-domain features per epoch from EEG Fpz-Cz, EEG Pz-Oz and EOG, "
    "plus context from neighbouring epochs, classified with gradient-boosted trees "
    "(project sleepstage-model). Stages are not HMM-smoothed, because smoothing removed real "
    "awakenings without improving accuracy. N1 is the least reliable stage (F1 ≈ 0.50)."
)
