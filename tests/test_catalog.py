import pytest

from src.catalog import RecordingNotFoundError, get_recording, list_recordings


def _touch(folder, *names):
    for name in names:
        (folder / name).write_bytes(b"")


def test_pairs_psg_with_hypnogram(tmp_path):
    _touch(
        tmp_path,
        "SC4001E0-PSG.edf", "SC4001EC-Hypnogram.edf",
        "SC4011E0-PSG.edf", "SC4011EH-Hypnogram.edf",
        "SC4141E0-PSG.edf",  # no hypnogram
        "notes.txt",
    )
    recs = {r["recording_id"]: r for r in list_recordings(tmp_path)}

    assert set(recs) == {"SC4001", "SC4011", "SC4141"}
    assert recs["SC4001"]["subject"] == "00"
    assert recs["SC4001"]["night"] == 1
    assert recs["SC4011"]["hypnogram_path"].endswith("SC4011EH-Hypnogram.edf")
    assert recs["SC4001"]["available"] and recs["SC4011"]["available"]
    assert not recs["SC4141"]["available"]


def test_get_recording_errors(tmp_path):
    _touch(tmp_path, "SC4141E0-PSG.edf")

    with pytest.raises(RecordingNotFoundError, match="no hypnogram"):
        get_recording("SC4141", tmp_path)
    with pytest.raises(RecordingNotFoundError, match="not in the dataset"):
        get_recording("SC4999", tmp_path)


def test_missing_data_dir_is_empty(tmp_path):
    assert list_recordings(tmp_path / "missing") == []
