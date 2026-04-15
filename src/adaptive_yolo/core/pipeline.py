from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from adaptive_yolo.core.config import AppConfig
from adaptive_yolo.core.types import FrameResult, PipelineMode
from adaptive_yolo.modules import (
    DegradationDetector,
    Preprocessor,
    TechniqueSelectionEngine,
    YOLODetector,
    postprocess_detections,
)


class AdaptiveYoloPipeline:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.degradation_detector = DegradationDetector(cfg.degradation_thresholds)
        self.selector = TechniqueSelectionEngine(cfg.selection, cfg.raw.get("selection_params", {}))
        self.preprocessor = Preprocessor(cfg.preprocessing)

        ycfg = cfg.yolo
        self.yolo = YOLODetector(
            model=str(ycfg.get("model", "yolov8n.pt")),
            conf_threshold=float(ycfg.get("conf_threshold", 0.25)),
            iou_threshold=float(ycfg.get("iou_threshold", 0.45)),
            device=str(ycfg.get("device", "cpu")),
        )

        pcfg = cfg.postprocessing
        self.post_conf = float(pcfg.get("conf_threshold", 0.25))
        self.post_iou = float(pcfg.get("nms_iou_threshold", 0.45))

    def run_on_image(self, image_bgr: np.ndarray, image_path: str, mode: PipelineMode) -> FrameResult:
        start = time.perf_counter()

        report = self.degradation_detector.detect(image_bgr)
        if mode == PipelineMode.NONE:
            techniques: list[str] = []
        elif mode == PipelineMode.FULL:
            techniques = self.preprocessor.full_preprocessing_techniques()
        else:
            techniques = self.selector.select(report)

        processed = self.preprocessor.apply_techniques(image_bgr, techniques)
        detections = self.yolo.predict(processed)
        detections = postprocess_detections(detections, conf_threshold=self.post_conf, iou_threshold=self.post_iou)

        latency_ms = (time.perf_counter() - start) * 1000.0
        return FrameResult(
            image_path=image_path,
            degradation=report,
            techniques_applied=techniques,
            detections=detections,
            latency_ms=latency_ms,
            extra={"mode": mode.value},
        )

    def run_on_path(self, image_path: str | Path, mode: PipelineMode) -> FrameResult:
        import cv2

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.run_on_image(image, str(image_path), mode)
