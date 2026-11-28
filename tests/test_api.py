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


def test_channels_are_voltage_only(reference_recording):
    resp = client.get(f"/recordings/{reference_recording['recording_id']}/channels")
    assert resp.status_code == 200
    chans = {c["name"]: c for c in resp.json()["channels"]}
    assert chans["EEG Fpz-Cz"]["sfreq"] == 100
    assert chans["EMG submental"]["sfreq"] == 1
    assert "Temp rectal" not in chans


def test_signal_window_one_epoch(reference_recording):
    resp = client.get(f"/recordings/{reference_recording['recording_id']}/signal",
                      params={"start_sec": 30000, "duration_sec": 30, "channels": ["EEG Fpz-Cz"]})
    assert resp.status_code == 200
    ch = resp.json()["channels"][0]
    assert ch["name"] == "EEG Fpz-Cz" and not ch["decimated"]
    assert len(ch["values"]) == 3000
    assert ch["times"][0] == 30000
    assert max(abs(v) for v in ch["values"]) < 2000  # µV, not volts


def test_signal_long_window_is_decimated(reference_recording):
    resp = client.get(f"/recordings/{reference_recording['recording_id']}/signal",
                      params={"start_sec": 30000, "duration_sec": 600})
    body = resp.json()
    assert [c["name"] for c in body["channels"]][:2] == ["EEG Fpz-Cz", "EEG Pz-Oz"]
    assert all(c["decimated"] and len(c["values"]) <= 6000 for c in body["channels"])


def test_signal_rejects_bad_requests(reference_recording):
    url = f"/recordings/{reference_recording['recording_id']}/signal"
    assert client.get(url, params={"start_sec": 0, "channels": ["Nope"]}).status_code == 422
    assert client.get(url, params={"start_sec": 1e9}).status_code == 422
    assert client.get(url, params={"start_sec": 0, "duration_sec": 7200}).status_code == 422
    assert client.get("/recordings/SC4999/signal", params={"start_sec": 0}).status_code == 404
