from __future__ import annotations

import argparse

from adaptive_yolo.data.dataset_manager import DATASET_KEYS, download_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download project datasets via kagglehub.")
    parser.add_argument("--dataset", choices=list(DATASET_KEYS), default=None)
    parser.add_argument("--all", action="store_true", help="Download all supported datasets")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    targets = list(DATASET_KEYS) if args.all else [args.dataset] if args.dataset else []
    if not targets:
        raise SystemExit("Provide --dataset <name> or --all")

    for name in targets:
        path = download_dataset(name)
        print(f"Downloaded {name}: {path}")


if __name__ == "__main__":
    main()
