from __future__ import annotations

from adaptive_yolo.core.types import DegradationReport, DegradationType


class TechniqueSelectionEngine:
    def __init__(self, mapping: dict[str, list[str]], params: dict[str, float | int] | None = None) -> None:
        self.mapping = mapping
        self.params = params or {}
        self.secondary_score_threshold = float(self.params.get("secondary_score_threshold", 0.25))
        self.secondary_ratio = float(self.params.get("secondary_ratio", 0.6))
        self.max_techniques = int(self.params.get("max_techniques", 3))

    def select(self, report: DegradationReport, include_secondary: bool = True) -> list[str]:
        if report.primary == DegradationType.NORMAL:
            return []

        selected: list[str] = []
        for technique in self.mapping.get(report.primary.value, []):
            if technique not in selected:
                selected.append(technique)

        primary_score = float(report.scores.get(report.primary, 0.0))
        if include_secondary:
            for deg_type, score in report.scores.items():
                if deg_type in (DegradationType.NORMAL, report.primary):
                    continue
                if score < self.secondary_score_threshold:
                    continue
                if primary_score > 0.0 and score < (primary_score * self.secondary_ratio):
                    continue
                for technique in self.mapping.get(deg_type.value, []):
                    if technique not in selected:
                        selected.append(technique)

        if self.max_techniques > 0:
            return selected[: self.max_techniques]
        return selected
