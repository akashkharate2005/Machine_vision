from __future__ import annotations

import cv2
import numpy as np


def contrast_stretch(image_bgr: np.ndarray) -> np.ndarray:
    norm = cv2.normalize(image_bgr, None, 0, 255, cv2.NORM_MINMAX)
    return norm.astype(np.uint8)


def sharpen(image_bgr: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, -1, 0], [-1, 5.2, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image_bgr, -1, kernel)


def edge_enhance(image_bgr: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(image_bgr, 75, 150)
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(image_bgr, 0.9, edges_colored, 0.3, 0.0)
