"""The API validates its input and answers with clear errors."""
import sqlite3

import pytest
from fastapi.testclient import TestClient

from api import app
from src import db

client = TestClient(app)


def post(data, **form):
    return client.post("/inspect", files={"file": ("plate.png", data, "image/png")}, data=form)


def test_health_says_whether_the_model_is_there(fake_model):
    assert client.get("/health").json()["model_ready"] is True


def test_without_a_model_health_is_up_and_inspect_says_so(steel):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "model_missing"
    response = post(steel)
    assert response.status_code == 503
    assert "not been trained yet" in response.json()["detail"]


def test_inspect_returns_and_logs_the_result(fake_model, steel):
    body = post(steel, confidence=0.5).json()
    assert body["verdict"] == "FAIL"
    assert body["defect_counts"] == {"scratches": 1}
    assert body["defects"][0]["box"] == {"x1": 10, "y1": 20, "x2": 60, "y2": 180}
    conn = sqlite3.connect(db.DB_PATH)
    row = conn.execute("SELECT id, source, filename, verdict FROM inspections").fetchone()
    conn.close()
    assert row == (body["id"], "api", "plate.png", "FAIL")


@pytest.mark.parametrize("confidence", ["0", "1.5", "high", "nan"])
def test_bad_confidence_is_refused(fake_model, steel, confidence):
    assert post(steel, confidence=confidence).status_code == 422


def test_bad_files_are_refused(fake_model):
    assert client.post("/inspect").status_code == 422
    assert post(b"not an image").status_code == 415
    assert post(b"x" * (10 * 1024 * 1024 + 1)).status_code == 413
