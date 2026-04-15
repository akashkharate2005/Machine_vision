from __future__ import annotations

import random

import cv2
import numpy as np


def gaussian_blur(image_bgr: np.ndarray, kernel: int = 9) -> np.ndarray:
    k = kernel if kernel % 2 == 1 else kernel + 1
    return cv2.GaussianBlur(image_bgr, (k, k), 0)


def motion_blur(image_bgr: np.ndarray, size: int = 11) -> np.ndarray:
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = np.ones(size, dtype=np.float32)
    kernel /= size
    return cv2.filter2D(image_bgr, -1, kernel)


def inject_noise(image_bgr: np.ndarray, sigma: float = 20.0) -> np.ndarray:
    noise = np.random.normal(0, sigma, image_bgr.shape).astype(np.float32)
    noisy = image_bgr.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def reduce_brightness(image_bgr: np.ndarray, factor: float = 0.35) -> np.ndarray:
    out = image_bgr.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def random_degrade(image_bgr: np.ndarray) -> tuple[np.ndarray, str]:
    transforms = [
        ("gaussian_blur", lambda img: gaussian_blur(img, kernel=random.choice([7, 9, 11]))),
        ("motion_blur", lambda img: motion_blur(img, size=random.choice([9, 11, 13]))),
        ("noise", lambda img: inject_noise(img, sigma=random.choice([10.0, 20.0, 30.0]))),
        ("low_light", lambda img: reduce_brightness(img, factor=random.choice([0.25, 0.35, 0.45]))),
    ]
    name, fn = random.choice(transforms)
    return fn(image_bgr), name
