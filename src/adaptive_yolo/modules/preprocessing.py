from __future__ import annotations

import cv2
import numpy as np

from adaptive_yolo.modules.enhancement import contrast_stretch, edge_enhance, sharpen


class Preprocessor:
    def __init__(self, cfg: dict[str, float | int]) -> None:
        self.gaussian_kernel = int(cfg.get("gaussian_kernel", 5))
        self.lowpass_kernel = int(cfg.get("lowpass_kernel", 5))
        self.clahe_clip = float(cfg.get("clahe_clip", 2.0))
        self.clahe_tile = int(cfg.get("clahe_tile", 8))

    def histogram_equalization(self, image_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def clahe(self, image_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(self.clahe_tile, self.clahe_tile))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def gaussian_denoise(self, image_bgr: np.ndarray) -> np.ndarray:
        k = self.gaussian_kernel if self.gaussian_kernel % 2 == 1 else self.gaussian_kernel + 1
        return cv2.GaussianBlur(image_bgr, (k, k), 0)

    def low_pass_filter(self, image_bgr: np.ndarray) -> np.ndarray:
        k = self.lowpass_kernel if self.lowpass_kernel % 2 == 1 else self.lowpass_kernel + 1
        return cv2.blur(image_bgr, (k, k))

    def homomorphic_filter(self, image_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0
        log_img = np.log(gray)
        dft = np.fft.fft2(log_img)
        dft_shift = np.fft.fftshift(dft)

        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        y, x = np.ogrid[:rows, :cols]
        distance2 = (x - ccol) ** 2 + (y - crow) ** 2
        sigma2 = (0.2 * min(rows, cols)) ** 2
        highpass = 1.0 - np.exp(-distance2 / (2.0 * sigma2))

        filtered = dft_shift * highpass
        inv_shift = np.fft.ifftshift(filtered)
        inv = np.fft.ifft2(inv_shift)
        exp_img = np.exp(np.real(inv)) - 1.0
        exp_img = cv2.normalize(exp_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.cvtColor(exp_img, cv2.COLOR_GRAY2BGR)

    def apply_techniques(self, image_bgr: np.ndarray, techniques: list[str]) -> np.ndarray:
        out = image_bgr.copy()
        for t in techniques:
            if t == "histogram_equalization":
                out = self.histogram_equalization(out)
            elif t == "clahe":
                out = self.clahe(out)
            elif t == "gaussian_denoise":
                out = self.gaussian_denoise(out)
            elif t == "low_pass_filter":
                out = self.low_pass_filter(out)
            elif t == "homomorphic_filter":
                out = self.homomorphic_filter(out)
            elif t == "contrast_stretch":
                out = contrast_stretch(out)
            elif t == "sharpen":
                out = sharpen(out)
            elif t == "edge_enhance":
                out = edge_enhance(out)
        return out

    @staticmethod
    def full_preprocessing_techniques() -> list[str]:
        return [
            "histogram_equalization",
            "gaussian_denoise",
            "low_pass_filter",
            "homomorphic_filter",
            "contrast_stretch",
            "sharpen",
        ]
