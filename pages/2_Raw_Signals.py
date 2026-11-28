import pandas as pd
import streamlit as st

from frontend.api import BackendError, fetch_channels, fetch_signal
from frontend.charts import raw_signal_figure, window_locator_figure
from frontend.selection import require_analysis

st.title("Raw Signals")

analysis = require_analysis()
recording_id = analysis["recording"]["recording_id"]
window = analysis["analysis_window"]
epoch_sec = analysis["hypnogram"]["epoch_sec"]
expert = analysis["hypnogram"]["raw"]

st.write(
    "Unfiltered PSG traces with the expert-scored stage of each 30-second epoch "
    "as the background color. Look for high-amplitude slow waves in N3, spindles "
    "and K-complexes in N2, fast eye movements with low muscle tone in REM, and "
    "alpha rhythm and movement artifacts in wake."
)

try:
    channels = fetch_channels(recording_id)
except BackendError as e:
    st.error(f"Raw signals for {recording_id} are unavailable: {e}")
    st.stop()

names = [c["name"] for c in channels]
rates = {c["name"]: c["sfreq"] for c in channels}
defaults = [n for n in ("EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal", "EMG submental") if n in names]

LENGTHS = {"30 s (one epoch)": 1, "2 min": 4, "5 min": 10, "10 min": 20}
POS = f"raw_signals_pos_{recording_id}"

c1, c2 = st.columns([3, 1])
picked = c1.multiselect("Channels", names, default=defaults or names[:1],
                        format_func=lambda n: f"{n} ({rates[n]:g} Hz)")
length_label = c2.selectbox("Window", list(LENGTHS), index=1)
n_win = LENGTHS[length_label]

if not picked:
    st.info("Pick at least one channel.")
    st.stop()

# Window position: epoch offset within the analysis window
last = max(window["n_epochs"] - n_win, 0)
if POS not in st.session_state:
    # Start where the expert scored the first N2 epoch, a recognizable sleep pattern
    st.session_state[POS] = next((i for i, s in enumerate(expert) if s == 2), 0)
st.session_state[POS] = min(st.session_state[POS], last)


def step(direction):
    st.session_state[POS] = min(max(st.session_state[POS] + direction * n_win, 0), last)


start_time = window["start_time"]


def label(i):
    if start_time is None:
        return f"epoch {window['start_epoch'] + i}"
    t = pd.to_datetime(start_time) + pd.Timedelta(seconds=i * epoch_sec)
    return f"{t:%H:%M:%S} · {analysis['stages'][str(expert[i])]['label']}"


b1, mid, b2 = st.columns([1, 10, 1], vertical_alignment="bottom")
b1.button("◀", on_click=step, args=(-1,), use_container_width=True, help="Previous window")
mid.select_slider("Position in the night", options=range(last + 1), key=POS, format_func=label)
b2.button("▶", on_click=step, args=(1,), use_container_width=True, help="Next window")

pos = st.session_state[POS]
st.plotly_chart(window_locator_figure(analysis, pos, n_win), use_container_width=True)

first_epoch = window["start_epoch"] + pos
try:
    with st.spinner("Reading EDF..."):
        signal = fetch_signal(recording_id, first_epoch * epoch_sec, n_win * epoch_sec, tuple(picked))
except BackendError as e:
    st.error(str(e))
    st.stop()

st.plotly_chart(raw_signal_figure(analysis, signal, expert[pos:pos + n_win], first_epoch),
                use_container_width=True)

notes = [
    "Signals are unfiltered, straight from the EDF, so drift and artifacts are left in on purpose.",
    "Background colors are the expert scores before HMM smoothing.",
]
if any(rates[n] < 10 for n in picked):
    notes.append(
        "Sleep-EDF stores the submental EMG as a 1 Hz amplitude envelope, so it "
        "tracks muscle tone, not the raw EMG waveform."
    )
if any(c["decimated"] for c in signal["channels"]):
    notes.append(
        "Long windows are min/max-decimated for display, so peaks are kept but "
        "fine detail is not. Choose a shorter window to see every sample."
    )
st.caption(" ".join(notes) + " Source: notebooks/01_raw_data_exploration.ipynb.")
