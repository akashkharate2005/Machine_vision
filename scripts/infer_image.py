from __future__ import annotations

import argparse

import cv2
import numpy as np

from adaptive_yolo.core.config import load_config
from adaptive_yolo.core.pipeline import AdaptiveYoloPipeline
from adaptive_yolo.core.types import PipelineMode
from adaptive_yolo.utils.io import read_image, save_image


def _add_title(image: np.ndarray, title: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def _make_triptych(original: np.ndarray, preprocessed: np.ndarray, detections: np.ndarray) -> np.ndarray:
    h, w = original.shape[:2]
    prep = cv2.resize(preprocessed, (w, h), interpolation=cv2.INTER_AREA)
    det = cv2.resize(detections, (w, h), interpolation=cv2.INTER_AREA)

    p1 = _add_title(original, "Original")
    p2 = _add_title(prep, "Preprocessed")
    p3 = _add_title(det, "Object Detection")
    return cv2.hconcat([p1, p2, p3])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on a single image.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--image", required=True)
    parser.add_argument("--mode", choices=[m.value for m in PipelineMode], default="adaptive")
    parser.add_argument("--output", default="runs/single_inference.jpg")
    parser.add_argument(
        "--demo-triptych",
        action="store_true",
        help="Save a 3-panel demo image: original, preprocessed, and detection visualization.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    pipeline = AdaptiveYoloPipeline(cfg)
    image = read_image(args.image)
    result = pipeline.run_on_image(image, args.image, mode=PipelineMode(args.mode))

    preprocessed = pipeline.preprocessor.apply_techniques(image, result.techniques_applied)
    detection_vis = pipeline.yolo.visualize(preprocessed, result.detections)

    if args.demo_triptych:
        vis = _make_triptych(image, preprocessed, detection_vis)
    else:
        vis = detection_vis

    save_image(args.output, vis)

    print("Primary degradation:", result.degradation.primary.value)
    print("Applied techniques:", result.techniques_applied)
    print("Detections:", len(result.detections))
    print("Latency (ms):", round(result.latency_ms, 3))
    if args.demo_triptych:
        print("Saved demo view: original | preprocessed | detection")


if __name__ == "__main__":
    main()
