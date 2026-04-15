from __future__ import annotations

import cv2

from adaptive_yolo.core.types import Detection


def apply_confidence_threshold(detections: list[Detection], conf_threshold: float) -> list[Detection]:
    return [d for d in detections if d.confidence >= conf_threshold]


def apply_nms(detections: list[Detection], iou_threshold: float = 0.45) -> list[Detection]:
    if not detections:
        return []

    boxes = []
    scores = []
    for d in detections:
        x1, y1, x2, y2 = d.bbox_xyxy
        boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
        scores.append(float(d.confidence))

    indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=iou_threshold)
    if len(indices) == 0:
        return []

    keep = {int(i) for i in indices.flatten()}
    return [d for idx, d in enumerate(detections) if idx in keep]


def postprocess_detections(detections: list[Detection], conf_threshold: float, iou_threshold: float) -> list[Detection]:
    filt = apply_confidence_threshold(detections, conf_threshold)
    return apply_nms(filt, iou_threshold)
