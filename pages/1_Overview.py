import streamlit as st

from frontend.charts import hypnogram_figure, stage_distribution_figure
from frontend.selection import require_analysis

st.title("Overview")

analysis = require_analysis()
ov = analysis["overview"]
m = ov["metrics"]
window = analysis["analysis_window"]


def fmt(key, value):
    if value is None:
        return "n/a"
    if key.endswith("_pct") or key == "sleep_efficiency":
        return f"{value:.0%}"
    if key == "total_sleep_time_min":
        return f"{value / 60:.1f} h"
    if key.endswith("_min"):
        return f"{value:.0f} min"
    return f"{value:.0f}"


cards = [
    ("Total Sleep Time", "total_sleep_time_min", "Non-wake epochs in the analysis window."),
    ("Sleep Efficiency", "sleep_efficiency", "Total sleep time / length of the analysis window."),
    ("Sleep Latency", "sleep_latency_min", None),
    ("WASO", "waso_min", "Wake between sleep onset and final awakening."),
    ("Awakenings", "awakenings", "Sleep → wake transitions."),
    ("REM", "rem_pct", "REM as a share of total sleep time."),
    ("N3", "n3_pct", "N3 as a share of total sleep time."),
]

for row in (cards[:4], cards[4:]):
    cols = st.columns(4)
    for col, (label, key, help_text) in zip(cols, row):
        col.metric(label, fmt(key, m.get(key)), help=help_text or ov["unavailable"].get(key))

labels = {key: label for label, key, _ in cards}
for key, reason in ov["unavailable"].items():
    st.caption(f"**{labels.get(key, key)}** n/a: {reason}")

st.subheader("Summary")
st.write(ov["summary"])

left, right = st.columns([1, 2])
with left:
    st.subheader("Stage distribution")
    st.plotly_chart(stage_distribution_figure(analysis), use_container_width=True)
with right:
    st.subheader("Timeline preview")
    st.plotly_chart(
        hypnogram_figure(analysis, analysis["hypnogram"]["smoothed"], height=300),
        use_container_width=True,
    )

st.caption(
    f"Analysis window: {window['n_epochs']} epochs ({window['n_epochs'] * 30 / 3600:.1f} h), "
    f"from {window['pad_minutes']:.0f} min before the first scored sleep epoch to "
    f"{window['pad_minutes']:.0f} min after the last, out of a "
    f"{analysis['recording']['recording_hours']:.1f} h recording. "
    "Stages are HMM-smoothed expert scores."
)
