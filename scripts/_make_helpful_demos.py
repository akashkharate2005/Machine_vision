from pathlib import Path

import cv2

from adaptive_yolo.core.config import load_config
from adaptive_yolo.core.pipeline import AdaptiveYoloPipeline
from adaptive_yolo.core.types import PipelineMode
from adaptive_yolo.utils.io import read_image


def add_title(image, title):
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def make_triptych(original, preprocessed, detected):
    h, w = original.shape[:2]
    prep = cv2.resize(preprocessed, (w, h), interpolation=cv2.INTER_AREA)
    det = cv2.resize(detected, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.hconcat(
        [
            add_title(original, "Original"),
            add_title(prep, "Preprocessed"),
            add_title(det, "Object Detection"),
        ]
    )


def main():
    cfg = load_config("configs/tuned_adaptive_best_gpu_eval_30e.yaml")
    pipeline = AdaptiveYoloPipeline(cfg)

    images_dir = Path("runs/train_tuned30/pseudo_dataset/images/val")
    out_dir = Path("runs/demo_helpful_more")
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = []
    for img_path in sorted(images_dir.glob("*.jpg")):
        img = read_image(img_path)

        none_res = pipeline.run_on_image(img, str(img_path), mode=PipelineMode.NONE)
        adap_res = pipeline.run_on_image(img, str(img_path), mode=PipelineMode.ADAPTIVE)

        if not adap_res.techniques_applied:
            continue

        delta = len(adap_res.detections) - len(none_res.detections)
        if delta <= 0:
            continue

        score = (delta * 1000) + len(adap_res.detections)
        candidates.append((score, img_path, adap_res, img))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[:10]

    for _, img_path, adap_res, img in selected:
        preprocessed = pipeline.preprocessor.apply_techniques(img, adap_res.techniques_applied)
        det_vis = pipeline.yolo.visualize(preprocessed, adap_res.detections)
        triptych = make_triptych(img, preprocessed, det_vis)
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), triptych)
        print(
            f"{img_path.name} | degradation={adap_res.degradation.primary.value} | "
            f"techniques={adap_res.techniques_applied} | detections={len(adap_res.detections)}"
        )

    print(f"SAVED={len(selected)}")


if __name__ == "__main__":
    main()
