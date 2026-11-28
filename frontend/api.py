"""HTTP client for the NSIE backend. The UI never imports src/ directly."""

import os

import requests
import streamlit as st

API_URL = os.environ.get("NSIE_API_URL", "http://127.0.0.1:8000").rstrip("/")


class BackendError(RuntimeError):
    pass


def _get(path, timeout, **params):
    try:
        resp = requests.get(f"{API_URL}{path}", params=params, timeout=timeout)
    except requests.ConnectionError:
        raise BackendError(
            f"Cannot reach the backend at {API_URL}. Start it from the project "
            "root with: uvicorn backend.main:app --port 8000"
        )
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise BackendError(detail)
    return resp.json()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_recordings():
    return _get("/recordings", timeout=10)["recordings"]


@st.cache_data(show_spinner=False)
def fetch_analysis(recording_id):
    return _get(f"/recordings/{recording_id}/analysis", timeout=120)


def _post_bytes(path, data, timeout, **params):
    try:
        resp = requests.post(f"{API_URL}{path}", data=data, params=params, timeout=timeout,
                             headers={"Content-Type": "application/octet-stream"})
    except requests.ConnectionError:
        raise BackendError(
            f"Cannot reach the backend at {API_URL}. Start it from the project "
            "root with: uvicorn backend.main:app --port 8000"
        )
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise BackendError(detail)
    return resp.json()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_staging_model():
    return _get("/staging/model", timeout=60)


@st.cache_data(show_spinner=False, max_entries=20)
def predict_dataset_recording(recording_id):
    return _get(f"/recordings/{recording_id}/predicted-stages", timeout=300)


@st.cache_data(show_spinner=False, max_entries=5)
def predict_uploaded_edf(data: bytes, filename: str):
    return _post_bytes("/staging/predict", data, timeout=300, filename=filename)


@st.cache_data(show_spinner=False, max_entries=20)
def fetch_channels(recording_id):
    return _get(f"/recordings/{recording_id}/channels", timeout=30)["channels"]


@st.cache_data(show_spinner=False, max_entries=50)
def fetch_signal(recording_id, start_sec, duration_sec, channels):
    return _get(f"/recordings/{recording_id}/signal", timeout=60, start_sec=start_sec,
                duration_sec=duration_sec, channels=list(channels))
