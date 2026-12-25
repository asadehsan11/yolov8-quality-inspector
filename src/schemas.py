"""Data shapes shared by the app, the API and the log. Pydantic checks every value."""
from typing import Literal

from pydantic import BaseModel, Field, computed_field

CLASS_NAMES = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)
DEFAULT_CONFIDENCE = 0.25
MIN_CONFIDENCE = 0.05
MAX_CONFIDENCE = 0.95


class Box(BaseModel):
    """Corners in pixels of the uploaded image."""

    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(ge=0)
    y2: float = Field(ge=0)


class Defect(BaseModel):
    type: Literal[CLASS_NAMES]
    confidence: float = Field(ge=0, le=1)
    box: Box


class Inspection(BaseModel):
    id: int
    created_at: str
    filename: str
    threshold: float = Field(ge=MIN_CONFIDENCE, le=MAX_CONFIDENCE)
    defects: list[Defect]
    duration_ms: float = Field(ge=0)

    @computed_field
    @property
    def verdict(self) -> Literal["PASS", "FAIL"]:
        """One defect at or above the threshold is enough to fail the image."""
        return "FAIL" if self.defects else "PASS"

    @computed_field
    @property
    def defect_counts(self) -> dict[str, int]:
        found = [d.type for d in self.defects]
        return {name: found.count(name) for name in CLASS_NAMES if name in found}


class Health(BaseModel):
    status: Literal["ok", "model_missing"]
    model_ready: bool
    detail: str


class ErrorMessage(BaseModel):
    detail: str
