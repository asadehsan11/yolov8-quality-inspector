"""FastAPI service: POST /inspect and GET /health. Start with: uvicorn api:app"""
from typing import Annotated

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from src import detector
from src.errors import AppError, ModelNotReadyError
from src.schemas import (
    DEFAULT_CONFIDENCE,
    MAX_CONFIDENCE,
    MIN_CONFIDENCE,
    ErrorMessage,
    Health,
    Inspection,
)
from src.service import MAX_BYTES, inspect_image

app = FastAPI(
    title="YOLOv8 Quality Inspector",
    description="Finds surface defects on images of hot-rolled steel and returns PASS or FAIL.",
    version="1.0.0",
)


@app.exception_handler(AppError)
def show_app_error(request, error):
    return JSONResponse(status_code=error.status_code, content={"detail": str(error)})


@app.get("/health")
def health() -> Health:
    """The service is up. model_ready says whether it can inspect images."""
    try:
        detector.get_model()
    except ModelNotReadyError as e:
        return Health(status="model_missing", model_ready=False, detail=str(e))
    return Health(status="ok", model_ready=True, detail="Ready to inspect images.")


@app.post("/inspect", responses={code: {"model": ErrorMessage} for code in (413, 415, 500, 503)})
def inspect(
    file: Annotated[UploadFile, File(description="JPG, PNG, BMP or WebP, up to 10 MB")],
    confidence: Annotated[
        float,
        Form(ge=MIN_CONFIDENCE, le=MAX_CONFIDENCE, description="Lowest confidence that counts"),
    ] = DEFAULT_CONFIDENCE,
) -> Inspection:
    """Inspect one image and log the result."""
    data = file.file.read(MAX_BYTES + 1)
    return inspect_image(data, file.filename, confidence, source="api")[0]
