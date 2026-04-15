from __future__ import annotations

import cv2
import numpy as np

from adaptive_yolo.core.types import DegradationReport, DegradationType


class DegradationDetector:
    """Rule-based degradation detector from SRS baseline requirements."""

    def __init__(self, thresholds: dict[str, float]) -> None:
        self.low_light_mean_v = float(thresholds.get("low_light_mean_v", 65.0))
        self.blur_laplacian_var = float(thresholds.get("blur_laplacian_var", 90.0))
        self.noise_std_highfreq = float(thresholds.get("noise_std_highfreq", 22.0))
        self.haze_low_saturation = float(thresholds.get("haze_low_saturation", 60.0))

    def detect(self, image_bgr: np.ndarray) -> DegradationReport:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        mean_v = float(np.mean(hsv[:, :, 2]))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        blur_small = cv2.GaussianBlur(gray, (3, 3), 0)
        noise_residual = gray.astype(np.float32) - blur_small.astype(np.float32)
        noise_std = float(np.std(noise_residual))

        mean_sat = float(np.mean(hsv[:, :, 1]))

        low_light_score = max(0.0, (self.low_light_mean_v - mean_v) / max(self.low_light_mean_v, 1.0))
        blur_score = max(0.0, (self.blur_laplacian_var - lap_var) / max(self.blur_laplacian_var, 1.0))
        noise_score = max(0.0, (noise_std - self.noise_std_highfreq) / max(self.noise_std_highfreq, 1.0))
        haze_score = max(0.0, (self.haze_low_saturation - mean_sat) / max(self.haze_low_saturation, 1.0))

        scores = {
            DegradationType.LOW_LIGHT: low_light_score,
            DegradationType.BLUR: blur_score,
            DegradationType.NOISE: noise_score,
            DegradationType.HAZE: haze_score,
            DegradationType.NORMAL: 0.0,
        }

        primary = max(scores, key=scores.get)
        if scores[primary] < 0.05:
            primary = DegradationType.NORMAL

        return DegradationReport(primary=primary, scores=scores)
