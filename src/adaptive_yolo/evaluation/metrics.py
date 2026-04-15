from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from adaptive_yolo.core.types import Detection


@dataclass(slots=True)
class EvalStats:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_yolo_labels(label_path: str | Path, image_w: int, image_h: int) -> list[Detection]:
    path = Path(label_path)
    if not path.exists():
        return []

    detections: list[Detection] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = [float(x) for x in parts[1:5]]

        bw = w * image_w
        bh = h * image_h
        x1 = (cx * image_w) - bw / 2
        y1 = (cy * image_h) - bh / 2
        x2 = x1 + bw
        y2 = y1 + bh
        detections.append(Detection(cls_id=cls_id, confidence=1.0, bbox_xyxy=[x1, y1, x2, y2]))
    return detections


def match_detections(preds: list[Detection], gts: list[Detection], iou_thr: float = 0.5) -> EvalStats:
    stats = EvalStats()
    gt_used = set()

    for p in sorted(preds, key=lambda x: x.confidence, reverse=True):
        best_iou = 0.0
        best_idx = -1
        for i, gt in enumerate(gts):
            if i in gt_used:
                continue
            if p.cls_id != gt.cls_id:
                continue
            iou = iou_xyxy(p.bbox_xyxy, gt.bbox_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_idx >= 0 and best_iou >= iou_thr:
            stats.tp += 1
            gt_used.add(best_idx)
        else:
            stats.fp += 1

    stats.fn += max(0, len(gts) - len(gt_used))
    return stats


def read_image_shape(image_path: str | Path) -> tuple[int, int]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image for labels: {image_path}")
    h, w = image.shape[:2]
    return w, h
