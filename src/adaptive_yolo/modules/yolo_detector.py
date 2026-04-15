from __future__ import annotations

from typing import Any

import numpy as np

from adaptive_yolo.core.types import Detection


class YOLODetector:
    def __init__(self, model: str = "yolov8n.pt", conf_threshold: float = 0.25, iou_threshold: float = 0.45, device: str = "cpu") -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "ultralytics is required for YOLO detection. Install with 'pip install ultralytics'."
            ) from exc

        self.model = YOLO(model)
        self.device = device

    def predict(self, image_bgr: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        detections: list[Detection] = []
        for r in results:
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                continue
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].tolist()
                conf = float(boxes.conf[i].item())
                cls_id = int(boxes.cls[i].item())
                detections.append(Detection(cls_id=cls_id, confidence=conf, bbox_xyxy=xyxy))
        return detections

    @staticmethod
    def visualize(image_bgr: np.ndarray, detections: list[Detection], class_names: dict[int, str] | None = None) -> np.ndarray:
        import cv2

        out = image_bgr.copy()
        for d in detections:
            x1, y1, x2, y2 = [int(v) for v in d.bbox_xyxy]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = f"{class_names.get(d.cls_id, d.cls_id) if class_names else d.cls_id}: {d.confidence:.2f}"
            cv2.putText(out, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
        return out
