"""Inspect one image and log it. The app and the API both go through here."""
import io
import time
from pathlib import PurePosixPath

from PIL import Image, ImageOps

from src import db, detector
from src.errors import AppError, ImageTooLargeError, InspectionError, InvalidImageError
from src.schemas import DEFAULT_CONFIDENCE, Inspection

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
FORMATS = ("JPEG", "PNG", "BMP", "WEBP")


def read_image(data):
    """Check and decode an upload. The size is checked before the pixels are unpacked."""
    if len(data) > MAX_BYTES:
        raise ImageTooLargeError(f"{MAX_BYTES // 1024 // 1024} MB")
    try:
        image = Image.open(io.BytesIO(data), formats=FORMATS)
        too_large = image.width * image.height > MAX_PIXELS
        if not too_large:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as e:
        raise InvalidImageError() from e
    raise ImageTooLargeError(f"{MAX_PIXELS // 1_000_000} megapixels")


def clean_filename(name):
    """Keep only the file's own name: no folders, no control characters."""
    name = PurePosixPath((name or "").replace("\\", "/")).name
    return "".join(c for c in name if c.isprintable())[:200] or "unnamed"


def inspect_image(data, filename, confidence=DEFAULT_CONFIDENCE, source="app", visitor_id=None):
    """Return (Inspection, decoded image). Nothing is logged unless the model really ran."""
    image = read_image(data)
    started = time.perf_counter()
    try:
        defects = detector.detect(image, confidence)
    except AppError:
        raise
    except Exception as e:
        print(f"Inspection failed: {type(e).__name__}: {e}")
        raise InspectionError() from e
    inspection = Inspection(
        id=0,
        created_at=db.now(),
        filename=clean_filename(filename),
        threshold=confidence,
        defects=defects,
        duration_ms=round((time.perf_counter() - started) * 1000, 1),
    )
    inspection.id = db.log_inspection(
        inspection.created_at,
        source,
        visitor_id,
        inspection.filename,
        [d.model_dump() for d in inspection.defects],
        inspection.threshold,
        inspection.verdict,
        inspection.duration_ms,
    )
    return inspection, image
