from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DegradationType(str, Enum):
    LOW_LIGHT = "low_light"
    BLUR = "blur"
    NOISE = "noise"
    HAZE = "haze"
    NORMAL = "normal"


class PipelineMode(str, Enum):
    NONE = "none"
    FULL = "full"
    ADAPTIVE = "adaptive"


@dataclass(slots=True)
class DegradationReport:
    primary: DegradationType
    scores: dict[DegradationType, float]


@dataclass(slots=True)
class Detection:
    cls_id: int
    confidence: float
    bbox_xyxy: list[float]


@dataclass(slots=True)
class FrameResult:
    image_path: str
    degradation: DegradationReport
    techniques_applied: list[str] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
