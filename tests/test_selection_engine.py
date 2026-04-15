from adaptive_yolo.core.types import DegradationReport, DegradationType
from adaptive_yolo.modules.selection_engine import TechniqueSelectionEngine


def test_select_primary_mapping() -> None:
    engine = TechniqueSelectionEngine(
        {
            "low_light": ["histogram_equalization"],
            "blur": ["sharpen"],
            "noise": ["gaussian_denoise"],
            "haze": ["homomorphic_filter"],
        }
    )

    report = DegradationReport(
        primary=DegradationType.LOW_LIGHT,
        scores={
            DegradationType.LOW_LIGHT: 0.8,
            DegradationType.BLUR: 0.1,
            DegradationType.NOISE: 0.05,
            DegradationType.HAZE: 0.03,
            DegradationType.NORMAL: 0.0,
        },
    )

    selected = engine.select(report)
    assert "histogram_equalization" in selected
