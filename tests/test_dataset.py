"""Label conversion, and splits that never separate related images."""
import pytest

from scripts import find_overlaps, prepare_dataset as prep
from src.schemas import CLASS_NAMES


def voc(*boxes):
    objects = "".join(
        f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax>"
        f"<ymax>{d}</ymax></bndbox></object>"
        for n, a, b, c, d in boxes
    )
    return f"<annotation><size><width>200</width><height>200</height></size>{objects}</annotation>"


def test_voc_boxes_become_yolo_lines_and_repeats_are_dropped():
    box = ("patches", 50, 100, 150, 200)
    assert prep.voc_to_yolo(voc(box, box)) == ["2 0.500000 0.750000 0.500000 0.500000"]


@pytest.mark.parametrize("boxes", [[], [("patches", 5, 5, 5, 9)], [("patches", 0, 0, 201, 9)], [("rust", 0, 0, 9, 9)]])
def test_bad_labels_stop_the_script(boxes):
    with pytest.raises(ValueError):
        prep.voc_to_yolo(voc(*boxes))


def test_related_images_stay_in_one_split():
    names = [f"{c}_{i}" for c in CLASS_NAMES for i in range(100)]
    pairs = [(f"{c}_{i}", f"{c}_{i + 1}") for c in CLASS_NAMES for i in range(0, 60) if i % 6 != 5]
    pairs.append(("crazing_0", "patches_0"))
    split_of = prep.split_groups(prep.group_related(names, pairs))
    assert set(split_of) == set(names)
    prep.check_no_leaks(split_of, pairs, {n: n for n in names})
    for split, share in prep.SPLITS.items():
        assert abs(sum(s == split for s in split_of.values()) / len(names) - share) < 0.03


def test_leaks_are_caught():
    split_of = {"a_1": "train", "a_2": "test"}
    with pytest.raises(RuntimeError, match="cross the splits"):
        prep.check_no_leaks(split_of, [("a_1", "a_2")], {"a_1": 1, "a_2": 2})
    with pytest.raises(RuntimeError, match="Identical"):
        prep.check_no_leaks(split_of, [], {"a_1": 1, "a_2": 1})


def test_overlapping_and_rotated_crops_are_found(monkeypatch):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    plate = torch.nn.functional.avg_pool2d(torch.rand(1, 1, 402, 402), 3, 1)[0, 0] * 900
    first = plate[:200, :200]
    shifted = plate[:200, 60:260] + torch.linspace(0, 80, 200)  # other lighting
    rotated = torch.rot90(plate[20:220, 40:240])
    unrelated = plate[200:400, 200:400]
    monkeypatch.setattr(find_overlaps, "PER_IMAGE", 3)
    found = find_overlaps.find_overlaps(torch.stack([first, shifted, rotated, unrelated]))
    linked = {(i, j) for i, j, *_ in found}
    assert {(0, 1), (0, 2)} <= linked
    assert not any(3 in pair for pair in linked)
