"""
NeuroSleep Insight Engine (NSIE): Streamlit entry point.

Run from the project root (with the backend already running):
    streamlit run app.py

Pages are declared explicitly with st.navigation so the home page can be
titled "Start here" (Streamlit would otherwise name it after this file).
"""

import streamlit as st

from frontend.selection import render_sidebar


def start_here():
    st.title("NeuroSleep Insight Engine")
    st.write(
        "Explore single-night sleep architecture from the Sleep-EDF Expanded "
        "(Sleep Cassette) dataset: expert-scored hypnograms, sleep metrics, "
        "NREM-REM cycles and rule-based observations."
    )
    st.warning(
        "This is an exploratory research and portfolio project, not a diagnostic "
        "tool. Nothing shown here is a medical diagnosis or recommendation."
    )

    loaded = render_sidebar()

    st.subheader("How to use")
    st.markdown(
        "1. Pick a **subject** and **night** in the sidebar.\n"
        "2. Click **Load recording**.\n"
        "3. Open the pages in the sidebar navigation:\n"
        "   - **Overview**: the night at a glance\n"
        "   - **Raw Signals**: unfiltered EEG, EOG and EMG traces colored by stage\n"
        "   - **Hypnogram**: stage timeline, smoothing and transitions\n"
        "   - **Sleep Cycles**: NREM-REM cycle structure and continuity\n"
        "   - **Nightly Report**: rule-based observations with evidence\n"
        "   - **Predict Stages**: stage a PSG without a hypnogram using a trained model\n"
        "   - **About**: dataset, methods and limitations"
    )

    if loaded:
        st.success(f"Loaded recording **{loaded}**. Open a page from the sidebar.")
    else:
        st.info("No recording loaded yet.")


pages = [
    st.Page(start_here, title="Start here", default=True),
    st.Page("pages/1_Overview.py", title="Overview"),
    st.Page("pages/2_Raw_Signals.py", title="Raw Signals"),
    st.Page("pages/2_Hypnogram.py", title="Hypnogram"),
    st.Page("pages/3_Sleep_Cycles.py", title="Sleep Cycles"),
    st.Page("pages/4_Nightly_Report.py", title="Nightly Report"),
    st.Page("pages/5_Predict_Stages.py", title="Predict Stages"),
    st.Page("pages/6_About.py", title="About"),
]

page = st.navigation(pages)
st.set_page_config(
    page_title="NeuroSleep Insight Engine" if page.title == "Start here" else f"{page.title} · NSIE",
    page_icon="🌙",
    layout="wide",
)
page.run()
