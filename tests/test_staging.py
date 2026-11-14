from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from src.config import SLEEPSTAGE_DIR, STAGING_MODEL

client = TestClient(app)

pytestmark = pytest.mark.skipif(
    not (Path(SLEEPSTAGE_DIR) / "models" / STAGING_MODEL / "model_card.json").exists(),
    reason="sleepstage-model project / trained model not available",
)


def _check_prediction(body):
    win, hyp = body["analysis_window"], body["hypnogram"]
    assert len(hyp["predicted"]) == win["n_epochs"] == len(hyp["confidence"]) == len(hyp["probabilities"])
    assert len(hyp["predicted_full"]) == body["recording"]["n_epochs_total"]
    assert set(hyp["predicted"]) <= {0, 1, 2, 3, 4}
    assert all(0 <= c <= 1 for c in hyp["confidence"])
    assert win["basis"] == "predicted sleep period"
    assert 0 < body["summary"]["total_sleep_time_min"] < win["n_epochs"] * 0.5


def test_model_info():
    resp = client.get("/staging/model")
    assert resp.status_code == 200
    info = resp.json()
    assert info["channels"] == ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
    assert 0 < info["cv_kappa"] < 1


def test_predict_dataset_recording_with_expert(reference_recording):
    resp = client.get(f"/recordings/{reference_recording['recording_id']}/predicted-stages")
    assert resp.status_code == 200
    body = resp.json()
    _check_prediction(body)
    assert body["recording"]["has_expert_hypnogram"]
    assert len(body["hypnogram"]["expert"]) == body["analysis_window"]["n_epochs"]
    assert body["comparison"]["accuracy"] > 0.6


def test_predict_upload_without_hypnogram(reference_recording):
    data = Path(reference_recording["psg_path"]).read_bytes()
    resp = client.post("/staging/predict", params={"filename": "night.edf"}, content=data,
                       headers={"Content-Type": "application/octet-stream"})
    assert resp.status_code == 200
    body = resp.json()
    _check_prediction(body)
    assert body["recording"]["source"] == "night.edf"
    assert body["comparison"] is None and body["hypnogram"]["expert"] is None


def test_upload_rejects_non_edf():
    resp = client.post("/staging/predict", params={"filename": "notes.edf"}, content=b"not an edf",
                       headers={"Content-Type": "application/octet-stream"})
    assert resp.status_code == 422
    assert "does not look like an EDF" in resp.json()["detail"]


def test_upload_rejects_hypnogram_file(reference_recording):
    data = Path(reference_recording["hypnogram_path"]).read_bytes()
    resp = client.post("/staging/predict", params={"filename": "hyp.edf"}, content=data,
                       headers={"Content-Type": "application/octet-stream"})
    assert resp.status_code == 422
    assert "hyp.edf is missing channels" in resp.json()["detail"]


def test_unknown_recording_is_404():
    assert client.get("/recordings/SC4999/predicted-stages").status_code == 404
