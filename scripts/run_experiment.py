from __future__ import annotations

import argparse
from pathlib import Path

from adaptive_yolo.core.config import load_config
from adaptive_yolo.core.pipeline import AdaptiveYoloPipeline
from adaptive_yolo.core.types import DegradationType
from adaptive_yolo.evaluation.runner import evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline/full/adaptive experiment.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--images", type=str, required=True, help="Directory containing evaluation images")
    parser.add_argument("--labels", type=str, default=None, help="Directory containing YOLO labels (*.txt)")
    parser.add_argument("--output", type=str, default="runs/experiment")
    parser.add_argument(
        "--subset-primary",
        choices=[d.value for d in DegradationType if d != DegradationType.NORMAL],
        default=None,
        help="Evaluate only images whose detected primary degradation matches this type",
    )
    parser.add_argument(
        "--min-primary-score",
        type=float,
        default=0.15,
        help="Minimum primary degradation score used when subset filtering is enabled",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    pipeline = AdaptiveYoloPipeline(cfg)
    exp_cfg = cfg.experiment
    summary = evaluate(
        pipeline=pipeline,
        images_dir=args.images,
        labels_dir=args.labels,
        output_dir=args.output,
        max_images=int(exp_cfg.get("max_images", 100)),
        save_visualizations=bool(exp_cfg.get("save_visualizations", True)),
        subset_primary=args.subset_primary,
        min_primary_score=float(args.min_primary_score),
    )

    print("Experiment complete")
    print(summary)
    print(f"Saved summary: {Path(args.output) / 'summary.json'}")


if __name__ == "__main__":
    main()
