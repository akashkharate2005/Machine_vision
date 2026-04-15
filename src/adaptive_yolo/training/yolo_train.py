from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from adaptive_yolo.data.dataset_manager import DATASET_KEYS, download_dataset, scan_dataset_images
from adaptive_yolo.modules.preprocessing import Preprocessor


def _log(msg: str) -> None:
    print(msg, flush=True)


def _ensure_clean_dirs(root: Path) -> None:
    (root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "val").mkdir(parents=True, exist_ok=True)


def _xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[float, float, float, float]:
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / w, cy / h, bw / w, bh / h


def _collect_downloaded_images(max_per_dataset: int) -> list[tuple[str, Path]]:
    all_images: list[tuple[str, Path]] = []
    for ds_name in DATASET_KEYS:
        _log(f"[1/4] Resolving dataset: {ds_name}")
        ds_path = Path(download_dataset(ds_name))
        _log(f"     Cached path: {ds_path}")

        _log(f"[2/4] Scanning images in {ds_name} ...")
        images = scan_dataset_images(ds_path)
        _log(f"     Found {len(images)} images in {ds_name}")
        if not images:
            continue

        if max_per_dataset > 0:
            random.shuffle(images)
            images = images[:max_per_dataset]
            _log(f"     Using {len(images)} sampled images from {ds_name}")

        all_images.extend((ds_name, p) for p in images)
    _log(f"[3/4] Total selected images across datasets: {len(all_images)}")
    return all_images


def _write_data_yaml(output_root: Path, class_names: dict[int, str]) -> Path:
    names = [class_names[k] for k in sorted(class_names)]
    payload = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    data_yaml = output_root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return data_yaml


def _augment_training_images_with_preprocessing(
    dataset_root: Path,
    copies_per_image: int = 1,
    apply_probability: float = 0.5,
) -> int:
    train_img_dir = dataset_root / "images" / "train"
    train_lbl_dir = dataset_root / "labels" / "train"
    if not train_img_dir.exists() or not train_lbl_dir.exists():
        return 0

    image_paths = sorted([p for p in train_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not image_paths:
        return 0

    preprocessor = Preprocessor(
        {
            "gaussian_kernel": 5,
            "lowpass_kernel": 5,
            "clahe_clip": 2.0,
            "clahe_tile": 8,
        }
    )
    technique_pool = [
        "clahe",
        "contrast_stretch",
        "histogram_equalization",
        "gaussian_denoise",
        "sharpen",
        "homomorphic_filter",
    ]

    generated = 0
    for img_path in image_paths:
        label_path = train_lbl_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            continue

        for aug_idx in range(copies_per_image):
            if random.random() > apply_probability:
                continue

            technique = random.choice(technique_pool)
            aug_img = preprocessor.apply_techniques(image, [technique])
            aug_stem = f"{img_path.stem}_ppa{aug_idx + 1}_{technique}"

            out_img_path = train_img_dir / f"{aug_stem}.jpg"
            out_lbl_path = train_lbl_dir / f"{aug_stem}.txt"
            cv2.imwrite(str(out_img_path), aug_img)
            shutil.copy2(label_path, out_lbl_path)
            generated += 1

    return generated


def prepare_dataset_with_pseudolabels(
    output_root: str | Path,
    teacher_model: str = "yolov8n.pt",
    device: str = "cpu",
    conf: float = 0.35,
    iou: float = 0.45,
    val_ratio: float = 0.2,
    max_per_dataset: int = 1200,
    min_boxes_per_image: int = 1,
) -> tuple[Path, int]:
    root = Path(output_root)
    _ensure_clean_dirs(root)

    _log(f"Preparing pseudo-labeled dataset at: {root}")
    _log(f"Loading teacher model: {teacher_model} on {device}")
    teacher = YOLO(teacher_model)
    class_names = teacher.names

    data = _collect_downloaded_images(max_per_dataset=max_per_dataset)
    if not data:
        raise RuntimeError("No images found after dataset download.")

    random.shuffle(data)
    split = int(len(data) * (1.0 - val_ratio))
    train_items = data[:split]
    val_items = data[split:]
    _log(f"Train images: {len(train_items)} | Val images: {len(val_items)}")

    kept = 0
    processed = 0
    total = len(train_items) + len(val_items)

    for split_name, items in (("train", train_items), ("val", val_items)):
        _log(f"Generating pseudo labels for split: {split_name}")
        for idx, (ds_name, src_img) in enumerate(items):
            processed += 1
            if processed % 20 == 0 or processed == total:
                _log(f"     Progress: {processed}/{total} images | Kept: {kept}")

            image = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
            if image is None:
                continue
            h, w = image.shape[:2]

            pred = teacher.predict(source=image, conf=conf, iou=iou, device=device, verbose=False)
            if not pred:
                continue

            boxes = pred[0].boxes
            if boxes is None or len(boxes) < min_boxes_per_image:
                continue

            stem = f"{ds_name}_{idx:07d}"
            out_img = root / "images" / split_name / f"{stem}.jpg"
            out_lbl = root / "labels" / split_name / f"{stem}.txt"

            cv2.imwrite(str(out_img), image)

            lines: list[str] = []
            for b_idx in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[b_idx].tolist()
                cls_id = int(boxes.cls[b_idx].item())
                cx, cy, bw, bh = _xyxy_to_yolo(x1, y1, x2, y2, w, h)
                if bw <= 0 or bh <= 0:
                    continue
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            if not lines:
                out_img.unlink(missing_ok=True)
                continue

            out_lbl.write_text("\n".join(lines), encoding="utf-8")
            kept += 1

    if kept < 50:
        raise RuntimeError(
            "Very few pseudo-labeled images were created (<50). Increase --max-per-dataset or lower --pseudo-conf."
        )

    _log(f"Pseudo labeling complete. Kept images: {kept}")
    data_yaml = _write_data_yaml(root, class_names)
    _log(f"Wrote YOLO data config: {data_yaml}")
    return data_yaml, kept


def prepare_and_train(
    work_dir: str | Path,
    base_model: str = "yolov8n.pt",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 8,
    device: str = "cpu",
    pseudo_conf: float = 0.35,
    max_per_dataset: int = 1200,
    preprocess_aware_aug: bool = True,
    preprocess_aug_copies: int = 1,
    preprocess_aug_prob: float = 0.5,
) -> dict:
    work = Path(work_dir)
    dataset_root = work / "pseudo_dataset"
    dataset_root.mkdir(parents=True, exist_ok=True)
    _log(f"Work directory: {work.resolve()}")

    data_yaml, kept = prepare_dataset_with_pseudolabels(
        output_root=dataset_root,
        teacher_model=base_model,
        device=device,
        conf=pseudo_conf,
        max_per_dataset=max_per_dataset,
    )

    augmented_images = 0
    if preprocess_aware_aug:
        _log("Applying preprocessing-aware augmentation to pseudo train split...")
        augmented_images = _augment_training_images_with_preprocessing(
            dataset_root=dataset_root,
            copies_per_image=max(1, int(preprocess_aug_copies)),
            apply_probability=float(preprocess_aug_prob),
        )
        _log(f"Generated preprocessing-aware augmented images: {augmented_images}")

    student = YOLO(base_model)
    _log("Starting YOLO student training...")
    result = student.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(work / "training_runs"),
        name="adaptive_yolo_student",
        pretrained=True,
    )

    best = Path(result.save_dir) / "weights" / "best.pt"
    _log(f"Training complete. Best weights at: {best}")
    return {
        "pseudo_dataset_yaml": str(data_yaml),
        "pseudo_labeled_images": kept,
        "preprocess_augmented_images": augmented_images,
        "run_dir": str(result.save_dir),
        "best_weights": str(best),
    }
