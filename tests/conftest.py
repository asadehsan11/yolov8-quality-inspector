"""Shared fixtures: no test needs the dataset, trained weights, a GPU or the network."""
import io

import pytest
from PIL import Image

from src import db, detector

SCRATCH = {"type": "scratches", "confidence": 0.91, "box": {"x1": 10, "y1": 20, "x2": 60, "y2": 180}}
PATCH = {"type": "patches", "confidence": 0.42, "box": {"x1": 90, "y1": 5, "x2": 199, "y2": 70}}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(detector, "MODEL_PATH", tmp_path / "best.pt")
    monkeypatch.setattr(detector, "_model", None)


@pytest.fixture
def fake_model(monkeypatch):
    """A detector that always sees a scratch (0.91) and a patch (0.42)."""

    def detect(image, confidence):
        return [d for d in (SCRATCH, PATCH) if d["confidence"] >= confidence]

    monkeypatch.setattr(detector, "detect", detect)
    monkeypatch.setattr(detector, "get_model", lambda: object())


@pytest.fixture
def steel():
    """A plain grey PNG, made here so that no dataset image is needed."""
    buffer = io.BytesIO()
    Image.new("L", (200, 200), 120).save(buffer, "PNG")
    return buffer.getvalue()
