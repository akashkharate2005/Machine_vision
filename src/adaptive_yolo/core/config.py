from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class AppConfig:
    raw: dict[str, Any]

    @property
    def degradation_thresholds(self) -> dict[str, float]:
        return self.raw.get("degradation_thresholds", {})

    @property
    def selection(self) -> dict[str, list[str]]:
        return self.raw.get("selection", {})

    @property
    def preprocessing(self) -> dict[str, Any]:
        return self.raw.get("preprocessing", {})

    @property
    def yolo(self) -> dict[str, Any]:
        return self.raw.get("yolo", {})

    @property
    def postprocessing(self) -> dict[str, Any]:
        return self.raw.get("postprocessing", {})

    @property
    def experiment(self) -> dict[str, Any]:
        return self.raw.get("experiment", {})


def load_config(path: str | Path) -> AppConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return AppConfig(raw=raw)
