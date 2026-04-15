from __future__ import annotations

import time

import kagglehub

DATASETS = [
    "washingtongold/exdark-dataset",
    "kmljts/reside-6k",
    "adwythdarsanr/gopro-image-deblurring-dataset",
]


def download_with_retry(dataset: str, retries: int = 5, base_sleep: int = 8) -> str:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            path = kagglehub.dataset_download(dataset)
            print(f"SUCCESS {dataset} -> {path}")
            return path
        except Exception as exc:
            last_error = exc
            print(f"RETRY {dataset} attempt {attempt}/{retries} failed: {exc}")
            if attempt < retries:
                time.sleep(base_sleep * attempt)
    raise RuntimeError(f"FAILED {dataset} after {retries} attempts") from last_error


def main() -> None:
    for ds in DATASETS:
        download_with_retry(ds)
    print("All dataset downloads completed.")


if __name__ == "__main__":
    main()
