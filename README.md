# Adaptive Preprocessing for Robust YOLO Detection

This project implements an end-to-end adaptive preprocessing pipeline described in the SRS for robust object detection on degraded images.

## Implemented Scope

- Degradation detection (rule-based): low-light, blur, noise, haze
- Technique selection engine (adaptive mapping)
- Selective preprocessing module
- YOLO detection wrapper (Ultralytics)
- Post-processing (confidence filtering + NMS)
- Synthetic degradation generation
- Evaluation framework for:
  - No preprocessing
  - Full preprocessing
  - Adaptive preprocessing

## Project Structure

- `src/adaptive_yolo/core`: pipeline and shared types
- `src/adaptive_yolo/modules`: detection, preprocessing, selection, YOLO, post-processing
- `src/adaptive_yolo/data`: dataset and synthetic data utilities
- `src/adaptive_yolo/evaluation`: metrics and experiment runner
- `scripts`: runnable entrypoints
- `configs/default.yaml`: configurable thresholds and paths

## Setup

```bash
pip install -r requirements.txt
pip install -e .
```

## Download Datasets (Optional)

```bash
python scripts/download_datasets.py --all
```

## Train Model Using ExDark + RESIDE + GoPro

```bash
python scripts/train_degradation_classifier.py \
  --work-dir runs/train \
  --base-model yolov8n.pt \
  --epochs 30 \
  --imgsz 640 \
  --batch 8 \
  --device cpu
```

What this training command does:

- Downloads all three datasets via `kagglehub`
- Scans images recursively from each dataset
- Generates pseudo-labels using a teacher YOLO model
- Builds a YOLO-format train/val dataset
- Trains a student YOLO model and saves `best.pt`

Note: ExDark/RESIDE/GoPro are not a unified object detection dataset with consistent YOLO labels out-of-the-box. This project uses pseudo-labeling to make end-to-end training possible with these datasets.

## Run Experiment

```bash
python scripts/run_experiment.py \
  --config configs/default.yaml \
  --images data/sample_images \
  --output runs/exp1
```

## Notes

- YOLO model defaults to `yolov8n.pt` and will auto-download via Ultralytics.
- For accurate detection metrics, provide YOLO-format labels via `--labels`.
- If labels are not provided, only runtime and degradation statistics are computed.
