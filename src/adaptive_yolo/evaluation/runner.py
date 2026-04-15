from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from adaptive_yolo.core.pipeline import AdaptiveYoloPipeline
from adaptive_yolo.core.types import DegradationType, PipelineMode
from adaptive_yolo.evaluation.metrics import EvalStats, load_yolo_labels, match_detections, read_image_shape
from adaptive_yolo.utils.io import list_images, read_image, save_image


def evaluate(
    pipeline: AdaptiveYoloPipeline,
    images_dir: str | Path,
    labels_dir: str | Path | None,
    output_dir: str | Path,
    max_images: int = 100,
    save_visualizations: bool = True,
    subset_primary: str | None = None,
    min_primary_score: float = 0.15,
) -> dict:
    images = list_images(images_dir)
    if subset_primary:
        target = DegradationType(subset_primary)
        filtered: list[Path] = []
        for img_path in images:
            img = read_image(img_path)
            report = pipeline.degradation_detector.detect(img)
            if report.primary != target:
                continue
            if float(report.scores.get(target, 0.0)) < min_primary_score:
                continue
            filtered.append(img_path)
        images = filtered

    images = images[:max_images]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    mode_stats: dict[PipelineMode, EvalStats] = defaultdict(EvalStats)
    mode_latency: dict[PipelineMode, list[float]] = defaultdict(list)

    for mode in [PipelineMode.NONE, PipelineMode.FULL, PipelineMode.ADAPTIVE]:
        vis_dir = output / mode.value / "visualizations"
        if save_visualizations:
            vis_dir.mkdir(parents=True, exist_ok=True)

        for img_path in tqdm(images, desc=f"Evaluating {mode.value}"):
            img = read_image(img_path)
            frame = pipeline.run_on_image(img, str(img_path), mode=mode)
            mode_latency[mode].append(frame.latency_ms)

            if labels_dir is not None:
                label_path = Path(labels_dir) / f"{img_path.stem}.txt"
                iw, ih = read_image_shape(img_path)
                gt = load_yolo_labels(label_path, iw, ih)
                s = match_detections(frame.detections, gt, iou_thr=0.5)
                mode_stats[mode].tp += s.tp
                mode_stats[mode].fp += s.fp
                mode_stats[mode].fn += s.fn

            if save_visualizations:
                vis = pipeline.yolo.visualize(img, frame.detections)
                out_path = vis_dir / img_path.name
                save_image(out_path, vis)

    result = {}
    for mode in [PipelineMode.NONE, PipelineMode.FULL, PipelineMode.ADAPTIVE]:
        stats = mode_stats[mode]
        lat = mode_latency[mode]
        result[mode.value] = {
            "num_images": len(images),
            "precision": stats.precision,
            "recall": stats.recall,
            "f1": stats.f1,
            "tp": stats.tp,
            "fp": stats.fp,
            "fn": stats.fn,
            "avg_latency_ms": (sum(lat) / len(lat)) if lat else 0.0,
        }

    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
