from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adaptive_yolo.training.yolo_train import prepare_and_train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO using ExDark, RESIDE, and GoPro with pseudo labels."
    )
    parser.add_argument("--work-dir", default="runs/train", help="Working directory for prepared data and outputs")
    parser.add_argument("--base-model", default="yolov8n.pt", help="Base YOLO checkpoint")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--pseudo-conf", type=float, default=0.35)
    parser.add_argument("--max-per-dataset", type=int, default=1200)
    parser.add_argument("--preprocess-aware-aug", action="store_true", help="Apply preprocessing-aware augmentation on pseudo train images")
    parser.add_argument("--preprocess-aug-copies", type=int, default=1, help="Number of augmentation attempts per pseudo train image")
    parser.add_argument("--preprocess-aug-prob", type=float, default=0.5, help="Probability of emitting each preprocessing-aware augmented copy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = prepare_and_train(
        work_dir=args.work_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        pseudo_conf=args.pseudo_conf,
        max_per_dataset=args.max_per_dataset,
        preprocess_aware_aug=args.preprocess_aware_aug,
        preprocess_aug_copies=args.preprocess_aug_copies,
        preprocess_aug_prob=args.preprocess_aug_prob,
    )

    print("Training complete")
    print(f"Pseudo dataset yaml: {result['pseudo_dataset_yaml']}")
    print(f"Pseudo-labeled images: {result['pseudo_labeled_images']}")
    print(f"Preprocessing-augmented images: {result['preprocess_augmented_images']}")
    print(f"Run directory: {result['run_dir']}")
    print(f"Best model: {result['best_weights']}")


if __name__ == "__main__":
    main()
