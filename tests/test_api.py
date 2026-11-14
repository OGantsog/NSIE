from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_recordings_lists_dataset():
    resp = client.get("/recordings")
    assert resp.status_code == 200
    recs = resp.json()["recordings"]
    assert all({"recording_id", "subject", "night", "available"} <= set(r) for r in recs)


def test_analysis_response(reference_recording):
    resp = client.get(f"/recordings/{reference_recording['recording_id']}/analysis")
    assert resp.status_code == 200
    body = resp.json()
    assert body["recording"]["recording_id"] == reference_recording["recording_id"]
    assert body["overview"]["metrics"]["sleep_latency_min"] is None
    assert len(body["hypnogram"]["smoothed"]) == body["analysis_window"]["n_epochs"]


def test_unknown_recording_is_404():
    resp = client.get("/recordings/SC4999/analysis")
    assert resp.status_code == 404
    assert "not in the dataset" in resp.json()["detail"]
