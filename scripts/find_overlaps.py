"""Find NEU-DET images that show the same piece of steel, and save the pairs to a CSV.

Many NEU-DET images are overlapping crops of one larger photo, sometimes rotated. If two of them
land in different splits, the model is tested on steel it has already seen. File hashes only find
exact copies, so this compares surface texture at every shift, rotation and mirror image.

The result (file names only) is saved in data/overlap_pairs.csv, so this slow scan (several
minutes on a laptop CPU) only has to be repeated if the source archive changes:

    python scripts/find_overlaps.py data/raw/NEU-DET.zip
"""
import argparse
import csv
import io
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

OUT_PATH = Path(__file__).parent.parent / "data" / "overlap_pairs.csv"
ORIENTATIONS = 8  # 4 rotations, each also mirrored
CANDIDATES = 40_000  # pairs passed from the coarse search to the closer look
PER_IMAGE = 15  # and at least this many for every image
MIN_OVERLAP = 0.2  # smallest shared area that is checked, as a share of the image
# Texture correlation inside the shared area. Matches above 0.9 looked right in every sample
# checked by eye. Between 0.75 and 0.9 some are only look-alikes (straight scratches), but others
# are the same steel, and keeping look-alikes together does no harm.
MIN_SIMILARITY = 0.75


def load_images(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        names = sorted(n for n in archive.namelist() if n.lower().endswith(".jpg"))
        images = [
            np.asarray(Image.open(io.BytesIO(archive.read(n))).convert("L"), np.float32)
            for n in names
        ]
    return [Path(n).stem for n in names], torch.tensor(np.stack(images))


def texture(images, window):
    """Remove lighting (the local average) so that only the surface texture is compared."""
    padded = F.pad(images[:, None], [window // 2] * 4, mode="reflect")
    detail = images - F.avg_pool2d(padded, window, 1)[:, 0]
    limit = 3 * detail.flatten(1).std(1)[:, None, None]
    return detail.clamp(-limit, limit)


def orient(images, k):
    turned = torch.rot90(images, k % 4, (1, 2))
    return turned.flip(2) if k >= 4 else turned


def coarse_search(images):
    """Best correlation of every pair over all shifts and orientations, at quarter size."""
    small = texture(F.avg_pool2d(images[:, None], 4)[:, 0], 9)
    small = small / small.flatten(1).norm(dim=1)[:, None, None].clamp(min=1e-6)
    n, size = len(small), small.shape[-1]
    score, turn = torch.zeros(n, n), torch.zeros(n, n, dtype=torch.uint8)
    fa = torch.fft.rfft2(small)
    for k in range(ORIENTATIONS):
        fb = torch.fft.rfft2(orient(small, k)).conj()
        for i in range(n - 1):
            peak = torch.fft.irfft2(fa[i] * fb[i + 1 :], s=(size, size)).flatten(1).amax(1)
            better = peak > score[i, i + 1 :]
            score[i, i + 1 :][better] = peak[better]
            turn[i, i + 1 :][better] = k
    return score, turn


def pick_candidates(score):
    n = len(score)
    chosen = set(score.flatten().topk(min(CANDIDATES, n * (n - 1) // 2)).indices.tolist())
    nearest = (score + score.T).topk(min(PER_IMAGE, n - 1), dim=1).indices
    for i, row in enumerate(nearest.tolist()):
        chosen.update(min(i, j) * n + max(i, j) for j in row)
    return [(q // n, q % n) for q in sorted(chosen)]


def compare(a, b):
    """Correlation inside the shared area at the best shift, for a batch of image pairs."""
    size = a.shape[-1]
    pad = (2 * size, 2 * size)

    def spectrum(x):
        return torch.fft.rfft2(x, s=pad)

    def correlate(x, y):
        return torch.fft.irfft2(x * y.conj(), s=pad)

    ones = spectrum(torch.ones(1, size, size))
    area = correlate(ones, ones)[0] / size**2
    energy = correlate(spectrum(a * a), ones).clamp(min=1) * correlate(ones, spectrum(b * b)).clamp(min=1)
    result = correlate(spectrum(a), spectrum(b)) / energy.sqrt()
    result[:, area < MIN_OVERLAP] = -1
    best, where = result.flatten(1).max(1)
    return best, area.flatten()[where]


def refine(images, pairs, turn, batch):
    scores, areas = [], []
    turned = [orient(images, k) for k in range(ORIENTATIONS)]
    for start in range(0, len(pairs), batch):
        part = pairs[start : start + batch]
        a = torch.stack([images[i] for i, _ in part])
        b = torch.stack([turned[turn[i, j]][j] for i, j in part])
        score, area = compare(a, b)
        scores += score.tolist()
        areas += area.tolist()
    return scores, areas


def find_overlaps(images):
    """Return (i, j, similarity, shared area, orientation) for each related pair."""
    started = time.time()
    score, turn = coarse_search(images)
    pairs = pick_candidates(score)
    print(f"{len(pairs)} candidate pairs after {time.time() - started:.0f} s")
    half = texture(F.avg_pool2d(images[:, None], 2)[:, 0], 9)
    rough, _ = refine(half, pairs, turn, batch=64)
    pairs = [p for p, s in zip(pairs, rough) if s > 0.7]
    print(f"{len(pairs)} pairs to confirm at full size after {time.time() - started:.0f} s")
    final, areas = refine(texture(images, 15), pairs, turn, batch=16)
    print(f"Finished in {time.time() - started:.0f} s")
    return [
        (i, j, s, area, int(turn[i, j]))
        for (i, j), s, area in zip(pairs, final, areas)
        if s >= MIN_SIMILARITY
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_path", type=Path)
    args = parser.parse_args()
    names, images = load_images(args.zip_path)
    related = find_overlaps(images)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_a", "image_b", "similarity", "shared_area", "orientation"])
        for i, j, s, area, k in related:
            writer.writerow([names[i], names[j], f"{s:.3f}", f"{area:.2f}", k])
    print(f"{len(related)} related pairs saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
