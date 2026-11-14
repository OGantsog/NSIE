import streamlit as st

from frontend.charts import hypnogram_figure, raw_vs_smoothed_figure, transition_heatmap
from frontend.selection import require_analysis

st.title("Hypnogram")

analysis = require_analysis()
hyp = analysis["hypnogram"]

st.subheader("Full-night sleep-stage timeline")
st.plotly_chart(hypnogram_figure(analysis, hyp["smoothed"], height=360), use_container_width=True)

st.subheader("Expert-scored vs HMM-smoothed")
st.plotly_chart(raw_vs_smoothed_figure(analysis), use_container_width=True)

sm = hyp["smoothing_metrics"]
c1, c2, c3 = st.columns(3)
c1.metric("Agreement with expert scoring", f"{sm['agreement_rate']:.1%}")
c2.metric("Epochs changed", f"{sm['n_epochs_changed']:.0f}")
c3.metric(
    "Stage transitions",
    f"{sm['smoothed_transitions']:.0f}",
    delta=f"{-sm['transition_reduction']:.0f} vs raw",
    delta_color="off",
)
st.caption(
    "Smoothing: Viterbi decoding of a 5-state HMM with a default physiological "
    "transition matrix (src/postprocessing/hypnogram_smoothing.py). Unscored "
    "epochs (e.g. movement time) are gaps in the raw trace."
)

left, right = st.columns([3, 2])
with left:
    st.subheader("Transition probabilities")
    st.plotly_chart(transition_heatmap(analysis), use_container_width=True)
with right:
    st.subheader("Transition statistics")
    stab = hyp["transition_stability"]
    labels = {
        "mean_self_transition_prob": "Mean self-transition probability",
        "wake_intrusion_prob": "Mean probability of sleep → wake",
        "rem_to_wake_prob": "REM → wake probability",
    }
    for key, label in labels.items():
        value = stab.get(key)
        st.metric(label, "n/a" if value is None else f"{value:.3f}")
    st.caption(
        "Row-normalized epoch-to-epoch transitions of the smoothed hypnogram "
        "(src/analysis/transitions.py). Higher self-transition means a more "
        "stable stage sequence."
    )
