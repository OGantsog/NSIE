import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.catalog import list_recordings  # noqa: E402

# Reference recording used in notebooks 01, 03 and 04
REFERENCE_ID = "SC4002"


@pytest.fixture(scope="session")
def reference_recording():
    recs = {r["recording_id"]: r for r in list_recordings()}
    rec = recs.get(REFERENCE_ID)
    if rec is None or not rec["available"]:
        pytest.skip(f"{REFERENCE_ID} is not in the local dataset")
    return rec


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Keep test runs from reading or writing the real outputs/ cache."""
    import src.pipeline

    monkeypatch.setattr(src.pipeline, "OUTPUT_DIR", tmp_path / "outputs")
