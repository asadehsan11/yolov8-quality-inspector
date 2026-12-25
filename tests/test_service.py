"""Verdicts, upload checks and logging."""
import io

import pytest
from PIL import Image

from src import db, detector, service
from src.errors import ImageTooLargeError, InspectionError, InvalidImageError, ModelNotReadyError
from src.service import clean_filename, inspect_image


@pytest.mark.parametrize(
    "confidence, verdict, counts",
    [
        (0.25, "FAIL", {"patches": 1, "scratches": 1}),
        (0.5, "FAIL", {"scratches": 1}),
        (0.95, "PASS", {}),
    ],
)
def test_threshold_decides_the_verdict(fake_model, steel, confidence, verdict, counts):
    result, _ = inspect_image(steel, "plate.png", confidence)
    assert result.verdict == verdict
    assert result.defect_counts == counts


def test_every_inspection_is_logged(fake_model, steel):
    inspect_image(steel, "a.png", 0.5, visitor_id="visitor-a")
    inspect_image(steel, "b.png", 0.95, visitor_id="visitor-a")
    passed, failed = db.get_history("visitor-a")
    assert (failed["filename"], failed["verdict"], failed["top_confidence"]) == ("a.png", "FAIL", 0.91)
    assert failed["defects"][0]["type"] == "scratches"
    assert failed["threshold"] == 0.5
    assert failed["created_at"].endswith("+00:00")
    assert (passed["verdict"], passed["defects"], passed["top_confidence"]) == ("PASS", [], None)


def test_missing_model_is_reported_and_never_logged_as_a_pass(steel):
    with pytest.raises(ModelNotReadyError):
        inspect_image(steel, "plate.png", visitor_id="visitor-a")
    assert db.get_history("visitor-a") == []


def test_unexpected_failure_gives_a_safe_message(monkeypatch, steel):
    def broken(image, confidence):
        raise RuntimeError("secret path C:/x")

    monkeypatch.setattr(detector, "detect", broken)
    with pytest.raises(InspectionError) as caught:
        inspect_image(steel, "plate.png", visitor_id="visitor-a")
    assert "secret" not in str(caught.value)
    assert db.get_history("visitor-a") == []


def test_bad_uploads_are_refused(fake_model, steel, monkeypatch):
    with pytest.raises(InvalidImageError):
        inspect_image(b"not an image", "a.png")
    with pytest.raises(InvalidImageError):
        inspect_image(steel[:60], "cut-off.png")
    gif = io.BytesIO()
    Image.new("L", (9, 9)).save(gif, "GIF")
    with pytest.raises(InvalidImageError):
        inspect_image(gif.getvalue(), "a.gif")
    monkeypatch.setattr(service, "MAX_PIXELS", 100)
    with pytest.raises(ImageTooLargeError):
        inspect_image(steel, "a.png")
    monkeypatch.setattr(service, "MAX_BYTES", 10)
    with pytest.raises(ImageTooLargeError):
        inspect_image(steel, "a.png")


def test_filenames_are_cleaned():
    assert clean_filename("..\\..\\etc/plate\n1.png") == "plate1.png"
    assert clean_filename("") == clean_filename(None) == "unnamed"
