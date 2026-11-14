import streamlit as st

from frontend.selection import require_analysis

st.title("Nightly Report")

analysis = require_analysis()
report = analysis["report"]

st.warning(
    "These are observations produced by simple, non-validated rules applied to "
    "the hypnogram. They are not clinical conclusions or diagnoses."
)

st.subheader("Summary")
st.write(report["summary"])
st.caption(
    "Rules evaluated: " + ", ".join(report["rules_evaluated"])
    + f" · mean rule confidence {report['confidence_overall']:.2f}"
)

st.subheader("Observations")
if not report["insights"]:
    st.write("No rule fired for this night.")

for insight in report["insights"]:
    with st.container(border=True):
        title = insight["pattern"].replace("_", " ").title()
        st.markdown(f"#### {title}")
        st.progress(insight["confidence"], text=f"Rule confidence {insight['confidence']:.2f}")
        st.write(insight["text"])

        st.markdown("**Evidence that triggered the rule**")
        st.markdown("\n".join(f"- {e}" for e in insight["evidence"]))

        with st.expander("Supporting metrics"):
            st.table({
                "Metric": list(insight["supporting_metrics"]),
                "Value": [
                    "n/a" if v is None else f"{v:.3f}"
                    for v in insight["supporting_metrics"].values()
                ],
            })

        st.markdown("**Rule's interpretation text**")
        st.caption(insight["interpretation"])

        for caveat in insight["caveats"]:
            st.info(caveat)

st.subheader("Transition anomalies")
if report["transition_anomalies"]:
    for a in report["transition_anomalies"]:
        st.markdown(f"- {a['text']}")
else:
    st.write("No implausible stage transitions in the expert scoring.")
st.caption(
    "Counts epoch-to-epoch W → N3 and N3 → REM transitions in the expert-scored "
    "hypnogram (before smoothing, which removes them by construction). "
    "See src/sleep_insight_engine/anomaly_detection.py."
)
