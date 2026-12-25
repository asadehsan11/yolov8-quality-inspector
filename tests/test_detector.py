"""Model loading, and the choice between GPU and CPU."""
import pytest

from src import detector
from src.errors import ModelNotReadyError


def test_broken_weights_are_reported():
    detector.MODEL_PATH.write_bytes(b"not a model")
    with pytest.raises(ModelNotReadyError, match="could not be loaded"):
        detector.get_model()


def test_model_with_other_classes_is_refused(monkeypatch):
    class Other:
        names = {0: "person", 1: "car"}

    detector.MODEL_PATH.write_bytes(b"x")
    monkeypatch.setattr(detector, "YOLO", lambda *a, **k: Other())
    with pytest.raises(ModelNotReadyError, match="not trained on the NEU-DET classes"):
        detector.get_model()


@pytest.fixture
def devices(monkeypatch):
    used = []

    def predict(image, confidence, device):
        used.append(device)
        return []

    monkeypatch.setattr(detector, "get_model", lambda: object())
    monkeypatch.setattr(detector, "_predict", predict)
    return used


def test_cpu_is_used_locally(devices, monkeypatch):
    monkeypatch.setattr(detector, "ON_ZEROGPU", False)
    detector.detect(None, 0.5)
    assert devices == ["cpu"]


def test_zerogpu_uses_the_gpu_and_falls_back_to_the_cpu(devices, monkeypatch):
    monkeypatch.setattr(detector, "ON_ZEROGPU", True)
    detector.detect(None, 0.5)
    assert devices == ["cuda:0"]

    def no_quota(image, confidence):
        raise RuntimeError("GPU quota exceeded")

    monkeypatch.setattr(detector, "_predict_on_gpu", no_quota)
    detector.detect(None, 0.5)
    assert devices == ["cuda:0", "cpu"]
