"""The Gradio handlers show the right thing."""
from PIL import Image

import app


def test_inspection_shows_boxes_verdict_and_history(fake_model, steel, tmp_path):
    path = tmp_path / "<b>plate.png"
    try:
        path.write_bytes(steel)
    except OSError:  # Windows does not allow < in file names
        path = tmp_path / "plate.png"
        path.write_bytes(steel)
    image, panel, history = app.run_inspection(str(path), 0.25, "visitor-a")
    assert min(image.size) == 640
    assert image.getcolors(maxcolors=100_000) and len(image.getcolors(maxcolors=100_000)) > 1
    assert "FAIL" in panel and "2 defects" in panel and "<b>" not in panel
    assert history[0][2:] == ["FAIL", "1 scratches, 1 patches", "0.91", "0.25"]
    assert app.history_rows("visitor-b") == []


def test_pass_shows_no_defects(fake_model, steel, tmp_path):
    path = tmp_path / "plate.png"
    path.write_bytes(steel)
    _, panel, history = app.run_inspection(str(path), 0.95, "visitor-a")
    assert "PASS" in panel and "No defect" in panel
    assert history[0][2:5] == ["PASS", "none", "-"]


def test_missing_image_and_missing_model_are_explained(steel, tmp_path):
    assert "Choose an image" in app.run_inspection(None, 0.25, "v")[1]
    path = tmp_path / "plate.png"
    path.write_bytes(steel)
    image, panel, history = app.run_inspection(str(path), 0.25, "v")
    assert image is None and history == []
    assert "not been trained yet" in panel and "PASS" not in panel


def test_boxes_are_drawn_on_wide_images():
    from src.drawing import draw_defects
    from src.schemas import Defect

    defect = Defect(type="patches", confidence=0.5, box={"x1": 0, "y1": 0, "x2": 1000, "y2": 50})
    assert draw_defects(Image.new("RGB", (1000, 50)), [defect]).height == 640
