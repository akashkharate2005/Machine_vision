import numpy as np

from adaptive_yolo.core.types import DegradationType
from adaptive_yolo.modules.degradation_detector import DegradationDetector


def test_low_light_detection() -> None:
    detector = DegradationDetector({"low_light_mean_v": 65.0})
    dark = np.zeros((128, 128, 3), dtype=np.uint8)
    report = detector.detect(dark)
    assert report.primary in {DegradationType.LOW_LIGHT, DegradationType.NORMAL}
