"""
Face Preprocessing Pipeline
============================
Uses MTCNN (from ``facenet-pytorch``) to detect, crop, and resize faces
to **224 × 224** from the sampled CelebA-Spoof images.

Processing Flow
---------------
    dataset/train/{live,spoof}/  →  MTCNN detect → crop → resize
                                 →  dataset/processed/train/{live,spoof}/

Usage
-----
    python src/preprocessing.py \\
        --input-dir  dataset/train \\
        --output-dir dataset/processed/train \\
        --img-size   224
"""

import os
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN

# ── Supported image extensions ────────────────────────────────────────
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def build_mtcnn(device: torch.device) -> MTCNN:
    """Initialise MTCNN with sensible defaults for liveness data."""
    return MTCNN(
        image_size=160,          # Internal crop size (we resize ourselves)
        margin=40,               # Extra margin around the bounding box
        min_face_size=40,        # Minimum face size to detect
        thresholds=[0.6, 0.7, 0.7],  # P-Net, R-Net, O-Net thresholds
        factor=0.709,
        keep_all=False,          # Only the most prominent face
        device=device,
    )


def detect_and_crop(
    image_bgr: np.ndarray,
    mtcnn: MTCNN,
    target_size: int = 224,
) -> np.ndarray | None:
    """Detect a face, crop with margin, and resize to *target_size*.

    Parameters
    ----------
    image_bgr : np.ndarray
        Input image in BGR colour order (as read by OpenCV).
    mtcnn : MTCNN
        Pre-initialised MTCNN detector.
    target_size : int
        Output square size (default 224).

    Returns
    -------
    np.ndarray or None
        Cropped & resized face in BGR, or ``None`` if no face found.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Detect bounding boxes  →  shape (n, 4) or None
    boxes, probs = mtcnn.detect(image_rgb)

    if boxes is None or len(boxes) == 0:
        return None

    # Take the highest-confidence detection
    best_idx = int(np.argmax(probs))
    x1, y1, x2, y2 = boxes[best_idx].astype(int)

    # Clamp to image boundaries
    h, w = image_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return None

    face_crop = image_bgr[y1:y2, x1:x2]
    face_resized = cv2.resize(face_crop, (target_size, target_size),
                               interpolation=cv2.INTER_AREA)
    return face_resized


def process_directory(
    input_dir: Path,
    output_dir: Path,
    mtcnn: MTCNN,
    target_size: int = 224,
    label_name: str = "",
) -> tuple[int, int]:
    """Process every image in *input_dir* and write cropped faces
    to *output_dir*.

    Returns (processed_count, skipped_count).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    processed, skipped = 0, 0
    total = len(image_files)

    for idx, img_path in enumerate(image_files, 1):
        image = cv2.imread(str(img_path))
        if image is None:
            skipped += 1
            continue

        face = detect_and_crop(image, mtcnn, target_size)

        if face is None:
            skipped += 1
            if idx <= 5 or idx % 50 == 0:
                print(f"    [SKIP] No face detected: {img_path.name}")
            continue

        out_path = output_dir / img_path.name
        cv2.imwrite(str(out_path), face)
        processed += 1

        if idx % 100 == 0 or idx == total:
            print(f"    {label_name:>5}  [{idx:>4}/{total}]  "
                  f"processed={processed}  skipped={skipped}")

    return processed, skipped


# ── Main ──────────────────────────────────────────────────────────────
def preprocess(
    input_dir: str = "dataset/train",
    output_dir: str = "dataset/processed/train",
    img_size: int = 224,
) -> None:
    """Run the full preprocessing pipeline on live/ and spoof/ folders."""
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)

    print("\n╔══════════════════════════════════════════╗")
    print("║   MTCNN Face Preprocessing Pipeline      ║")
    print("╚══════════════════════════════════════════╝\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    print(f"  Target size: {img_size} × {img_size}\n")

    mtcnn = build_mtcnn(device)

    total_processed, total_skipped = 0, 0

    for label in ("live", "spoof"):
        src = input_dir / label
        dst = output_dir / label

        if not src.exists():
            print(f"  [WARN] Directory not found: {src}  — skipping.")
            continue

        n_images = sum(1 for p in src.iterdir()
                       if p.suffix.lower() in IMAGE_EXTENSIONS)
        print(f"  Processing {label}/ ({n_images} images) …")

        proc, skip = process_directory(src, dst, mtcnn, img_size, label)
        total_processed += proc
        total_skipped   += skip
        print(f"    → {proc} saved, {skip} skipped\n")

    print(f"✓ Preprocessing complete")
    print(f"  Total processed: {total_processed}")
    print(f"  Total skipped:   {total_skipped}")
    print(f"  Output:          {output_dir}/\n")


# ── CLI ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="MTCNN face detection, cropping & resizing pipeline.",
    )
    parser.add_argument(
        "--input-dir", default="dataset/train",
        help="Root input directory containing live/ and spoof/ (default: dataset/train).",
    )
    parser.add_argument(
        "--output-dir", default="dataset/processed/train",
        help="Root output directory for cropped faces (default: dataset/processed/train).",
    )
    parser.add_argument(
        "--img-size", type=int, default=224,
        help="Target face size in pixels (default: 224).",
    )
    args = parser.parse_args()
    preprocess(args.input_dir, args.output_dir, args.img_size)


if __name__ == "__main__":
    main()
