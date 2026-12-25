"""Turn the official NEU-DET archive into one YOLO-format zip for the Colab notebook.

    python scripts/prepare_dataset.py data/raw/NEU-DET.zip

It converts the Pascal VOC labels, drops exact copies, and splits the images 80/10/10. Images
that show the same steel (data/overlap_pairs.csv) always stay together in one split.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.schemas import CLASS_NAMES  # noqa: E402

PAIRS_PATH = ROOT / "data" / "overlap_pairs.csv"
OUT_PATH = ROOT / "data" / "neu-det-yolo.zip"
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 42
ZIP_TIME = (2026, 1, 1, 0, 0, 0)  # fixed, so the same input always gives the same zip


def voc_to_yolo(xml_text):
    """Return unique 'class x y w h' lines with values from 0 to 1."""
    root = ET.fromstring(xml_text)
    width, height = (float(root.findtext(f"size/{k}")) for k in ("width", "height"))
    lines = []
    for item in root.iter("object"):
        x1, y1, x2, y2 = (
            float(item.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")
        )
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Bad box: {(x1, y1, x2, y2)}")
        label = CLASS_NAMES.index(item.findtext("name"))
        box = ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)
        lines.append(" ".join([str(label), *(f"{v:.6f}" for v in box)]))
    if not lines:
        raise ValueError("No defects in the label file")
    return list(dict.fromkeys(lines))


def group_related(names, pairs):
    """Join images linked by any chain of overlapping pairs into groups."""
    parent = {name: name for name in names}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for a, b in pairs:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    groups = defaultdict(list)
    for name in names:
        groups[find(name)].append(name)
    return sorted(groups.values())


def folder_class(name):
    """NEU-DET names its files after the main defect: patches_12 -> patches."""
    return name.rsplit("_", 1)[0]


def split_groups(groups, seed=SEED):
    """Place whole groups, largest first, wherever their class is furthest below its target."""
    totals = Counter(folder_class(n) for g in groups for n in g)
    missing = {s: {c: share * n for c, n in totals.items()} for s, share in SPLITS.items()}
    groups = list(groups)
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    result = {}
    for group in groups:
        counts = Counter(folder_class(n) for n in group)
        # Relative to the split's size, so the small splits also get their share.
        split = max(
            SPLITS,
            key=lambda s: sum(k * (missing[s][c] - k) / (SPLITS[s] * totals[c]) for c, k in counts.items()),
        )
        for name in group:
            result[name] = split
        for c, k in counts.items():
            missing[split][c] -= k
    return result


def check_no_leaks(split_of, pairs, digests):
    """Stop if two related images, or two identical ones, ended up in different splits."""
    leaks = [(a, b) for a, b in pairs if a in split_of and b in split_of and split_of[a] != split_of[b]]
    if leaks:
        raise RuntimeError(f"{len(leaks)} related pairs cross the splits, for example {leaks[0]}")
    if len({digests[n] for n in split_of}) != len(split_of):
        raise RuntimeError("Identical images are still in the dataset")


def read_source(zip_path):
    """Return image bytes, YOLO labels and a hash of the pixels for every image."""
    images, labels, digests = {}, {}, {}
    with zipfile.ZipFile(zip_path) as archive:
        files = {Path(n).name: n for n in archive.namelist() if not n.endswith("/")}
        for file_name in sorted(n for n in files if n.endswith(".jpg")):
            name = Path(file_name).stem
            images[name] = archive.read(files[file_name])
            labels[name] = voc_to_yolo(archive.read(files[f"{name}.xml"]))
            pixels = Image.open(io.BytesIO(images[name])).convert("L").tobytes()
            digests[name] = hashlib.sha256(pixels).hexdigest()
    return images, labels, digests


def read_pairs():
    with PAIRS_PATH.open(encoding="utf-8", newline="") as f:
        return [(row["image_a"], row["image_b"]) for row in csv.DictReader(f)]


def write_zip(out_path, images, labels, split_of, summary):
    yaml = "\n".join(
        ["train: images/train", "val: images/val", "test: images/test", "names:"]
        + [f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]
    )
    entries = {"data.yaml": yaml + "\n", "summary.json": json.dumps(summary, indent=2)}
    for name, split in split_of.items():
        entries[f"images/{split}/{name}.jpg"] = images[name]
        entries[f"labels/{split}/{name}.txt"] = "\n".join(labels[name]) + "\n"
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(entries):
            archive.writestr(zipfile.ZipInfo(path, ZIP_TIME), entries[path], zipfile.ZIP_DEFLATED)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path", type=Path)
    args = parser.parse_args()

    images, labels, digests = read_source(args.zip_path)
    pairs = read_pairs()
    seen, copies = set(), []
    for name in sorted(images):
        if digests[name] in seen:
            copies.append(name)
        seen.add(digests[name])
    names = [n for n in sorted(images) if n not in copies]
    groups = group_related(names, pairs)
    split_of = split_groups(groups)
    check_no_leaks(split_of, pairs, digests)

    summary = {
        "source_sha256": hashlib.sha256(args.zip_path.read_bytes()).hexdigest(),
        "seed": SEED,
        "source_images": len(images),
        "exact_copies_removed": copies,
        "related_pairs": len(pairs),
        "images_with_a_relative": sum(len(g) for g in groups if len(g) > 1),
        "groups_of_related_images": sum(len(g) > 1 for g in groups),
        "largest_group": max(map(len, groups)),
        "splits": {},
    }
    for split in SPLITS:
        members = [n for n in names if split_of[n] == split]
        boxes = Counter(CLASS_NAMES[int(line.split()[0])] for n in members for line in labels[n])
        by_class = Counter(map(folder_class, members))
        summary["splits"][split] = {
            "images": len(members),
            "boxes": sum(boxes.values()),
            "images_per_class": {c: by_class[c] for c in CLASS_NAMES},
            "boxes_per_class": {c: boxes[c] for c in CLASS_NAMES},
        }
    write_zip(OUT_PATH, images, labels, split_of, summary)
    print(json.dumps(summary, indent=2))
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
