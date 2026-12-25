"""YOLOv8 detector. Runs on a CPU, and on the shared GPU of a Hugging Face ZeroGPU Space."""
import os
import threading
from pathlib import Path

# Read by Ultralytics when it is imported: install nothing at run time, send no usage statistics.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

import spaces  # must be imported before torch, so that ZeroGPU can set up its CUDA support
import torch
from ultralytics import YOLO

from src.errors import ModelNotReadyError
from src.schemas import CLASS_NAMES

MODEL_PATH = Path(__file__).parent.parent / "models" / "best.pt"
ON_ZEROGPU = os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
GPU_SECONDS = 15  # short limits get a better place in the ZeroGPU queue

_lock = threading.Lock()  # a YOLO object is not safe to use from two threads at once
_model = None


def get_model():
    """Load best.pt once. Raises ModelNotReadyError if it is missing or is another model."""
    global _model
    with _lock:
        if _model is None:
            if not MODEL_PATH.is_file():
                raise ModelNotReadyError()
            try:
                model = YOLO(MODEL_PATH, task="detect")
                names = tuple(model.names[i] for i in sorted(model.names))
            except Exception as e:
                print(f"Could not load {MODEL_PATH.name}: {type(e).__name__}: {e}")
                raise ModelNotReadyError("models/best.pt could not be loaded.") from e
            if names != CLASS_NAMES:
                raise ModelNotReadyError("models/best.pt was not trained on the NEU-DET classes.")
            _model = model
        return _model


def _predict(image, confidence, device):
    model = get_model()
    with _lock:
        # torch.device is passed on purpose: Ultralytics changes CUDA_VISIBLE_DEVICES for strings.
        result = model.predict(image, conf=confidence, device=torch.device(device), verbose=False)[0]
    return [
        {"type": CLASS_NAMES[int(c)], "confidence": s, "box": dict(zip(("x1", "y1", "x2", "y2"), xy))}
        for c, s, xy in zip(
            result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()
        )
    ]


@spaces.GPU(duration=GPU_SECONDS)
def _predict_on_gpu(image, confidence):
    """On ZeroGPU this runs in a separate process that has the GPU. Elsewhere it is not used."""
    return _predict(image, confidence, "cuda:0")


def detect(image, confidence):
    """Return the defects at or above the confidence, as plain dicts, strongest first."""
    get_model()  # fail before a GPU is requested
    if ON_ZEROGPU:
        try:
            return _predict_on_gpu(image, confidence)
        except Exception as e:
            # For example, the visitor's daily GPU quota is used up. The model is small enough
            # for the CPU, so the inspection still goes ahead.
            print(f"GPU not available, using the CPU: {type(e).__name__}: {e}")
    return _predict(image, confidence, "cpu")
