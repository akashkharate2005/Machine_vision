from __future__ import annotations

from pathlib import Path

import kagglehub

from adaptive_yolo.utils.io import list_images


DATASET_KEYS = {
    "exdark": "washingtongold/exdark-dataset",
    "reside": "kmljts/reside-6k",
    "gopro": "adwythdarsanr/gopro-image-deblurring-dataset",
}


def download_dataset(name: str) -> str:
    if name not in DATASET_KEYS:
        raise ValueError(f"Unknown dataset '{name}'. Valid: {list(DATASET_KEYS)}")
    return kagglehub.dataset_download(DATASET_KEYS[name])


def scan_dataset_images(root: str | Path) -> list[Path]:
    return list_images(root)
