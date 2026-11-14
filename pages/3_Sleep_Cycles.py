import pandas as pd
import streamlit as st

from frontend.charts import add_cycle_bands, hypnogram_figure
from frontend.selection import require_analysis

st.title("Sleep Cycles")

analysis = require_analysis()
cyc = analysis["cycles"]
cycles = cyc["cycles"]

st.info(
    "Cycles are detected by a simple rule (src/analysis/sleep_cycles.py): a NREM "
    "period followed by at least 5 min of continuous REM, allowing up to 2 wake "
    "epochs. Boundaries are exploratory and not clinically validated."
)

st.subheader("Cycle segmentation")
fig = hypnogram_figure(analysis, analysis["hypnogram"]["smoothed"], height=360)
st.plotly_chart(add_cycle_bands(fig, analysis, cycles), use_container_width=True)

st.subheader("Cycle summary")
if cycles:
    table = pd.DataFrame([
        {
            "Cycle": c["cycle_id"],
            "Duration (min)": c["duration_minutes"],
            "REM (min)": c["rem_minutes"],
            "N3 (min)": c["n3_minutes"],
        }
        for c in cycles
    ])
    st.dataframe(table, hide_index=True, use_container_width=True)
else:
    st.warning("No cycles met the detection criteria for this night.")

st.subheader("REM and deep-sleep metrics")
rem = cyc["rem_density"]
deep = cyc["deep_sleep"]


def show(value, fmt):
    return "n/a" if value is None else fmt.format(value)


c1, c2, c3 = st.columns(3)
c1.metric("REM latency", show(cyc["rem_latency_min"], "{:.0f} min"),
          help="From the first non-wake epoch to the first REM epoch.")
c2.metric("REM bouts", show(rem["rem_bout_count"], "{:.0f}"))
c3.metric("Mean REM bout", show(rem["mean_rem_bout_length_epochs"], "{:.1f} epochs"))

c1, c2, c3 = st.columns(3)
c1.metric("Longest N3 bout", show(deep["longest_n3_bout_minutes"], "{:.1f} min"))
c2.metric("Mean N3 bout", show(deep["mean_n3_bout_minutes"], "{:.1f} min"))
c3.metric("N3 bouts", show(deep["n3_bout_count"], "{:.0f}"))

st.caption(
    "REM 'density' here is a hypnogram proxy (REM fraction and bout structure, "
    "src/sleep_metrics/rem.py), not eye-movement density. Deep-sleep continuity "
    "comes from src/sleep_metrics/deep_sleep.py."
)
