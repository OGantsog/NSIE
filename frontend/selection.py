"""Subject / night selection shared by every page."""

import streamlit as st

from frontend.api import BackendError, fetch_analysis, fetch_recordings

# Plain session keys (not widget keys) so the choice survives page switches
SUBJECT = "nsie_subject"
NIGHT = "nsie_night"
LOADED = "nsie_loaded_recording"


def render_sidebar():
    """Draw the recording selector. Returns the loaded recording ID or None."""
    st.sidebar.header("Recording")

    try:
        recordings = fetch_recordings()
    except BackendError as e:
        st.sidebar.error(str(e))
        return None

    available = [r for r in recordings if r["available"]]
    if not available:
        st.sidebar.error("No Sleep-EDF recordings with hypnograms were found in the data folder.")
        return None

    subjects = sorted({r["subject"] for r in available})
    subject = st.sidebar.selectbox(
        "Subject",
        subjects,
        index=subjects.index(st.session_state.get(SUBJECT, subjects[0]))
        if st.session_state.get(SUBJECT) in subjects else 0,
    )
    st.session_state[SUBJECT] = subject

    nights = sorted(r["night"] for r in available if r["subject"] == subject)
    night = st.sidebar.selectbox(
        "Night",
        nights,
        index=nights.index(st.session_state[NIGHT]) if st.session_state.get(NIGHT) in nights else 0,
        format_func=lambda n: f"Night {n}",
    )
    st.session_state[NIGHT] = night

    selected = next(r for r in available if r["subject"] == subject and r["night"] == night)
    st.sidebar.caption(f"{selected['psg_file']}  \n{selected['hypnogram_file']}")

    if st.sidebar.button("Load recording", type="primary", use_container_width=True):
        st.session_state[LOADED] = selected["recording_id"]

    unavailable = [r for r in recordings if not r["available"]]
    if unavailable:
        st.sidebar.caption(
            "Not selectable (missing hypnogram or PSG): "
            + ", ".join(r["recording_id"] for r in unavailable)
        )

    loaded = st.session_state.get(LOADED)
    if loaded and loaded != selected["recording_id"]:
        st.sidebar.info(f"Showing {loaded}. Click **Load recording** to switch.")
    return loaded


def require_analysis():
    """Sidebar + loaded analysis for a page; stops the page if none is loaded."""
    recording_id = render_sidebar()
    if not recording_id:
        st.info("Choose a subject and night in the sidebar, then click **Load recording**.")
        st.stop()

    try:
        with st.spinner(f"Analyzing {recording_id}..."):
            analysis = fetch_analysis(recording_id)
    except BackendError as e:
        st.error(f"Analysis for {recording_id} is unavailable: {e}")
        st.stop()

    rec = analysis["recording"]
    st.caption(
        f"**{rec['recording_id']}** · subject {rec['subject']} · night {rec['night']} · "
        f"{analysis['disclaimer']}"
    )
    return analysis
