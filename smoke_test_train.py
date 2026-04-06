"""Generate synthetic test images and run training smoke test."""
import sys
import os
import math
import numpy as np
import cv2
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn

from src.model import LivenessResNet
from src.augmentation import get_transforms_by_mode, get_val_transforms


# ── Step 1: Generate synthetic images in dataset/train/ ───────────────
def generate_images():
    base = PROJECT_ROOT / "dataset" / "train"
    for label in ("live", "spoof"):
        d = base / label
        d.mkdir(parents=True, exist_ok=True)
        for i in range(20):
            img = np.random.randint(40, 180, (256, 256, 3), dtype=np.uint8)
            cx, cy = 128, 128
            if label == "live":
                cv2.ellipse(img, (cx, cy), (60, 80), 0, 0, 360, (210, 185, 165), -1)
                cv2.circle(img, (108, 110), 6, (50, 40, 30), -1)
                cv2.circle(img, (148, 110), 6, (50, 40, 30), -1)
            else:
                cv2.ellipse(img, (cx, cy), (60, 80), 0, 0, 360, (180, 170, 155), -1)
                for y in range(0, 256, 4):
                    row = img[y, :].astype(np.int32)
                    img[y, :] = np.clip(row * 85 // 100, 0, 255).astype(np.uint8)
            cv2.imwrite(str(d / f"{label}_{i:04d}.jpg"), img)

    n_live = len(list((base / "live").glob("*.jpg")))
    n_spoof = len(list((base / "spoof").glob("*.jpg")))
    print(f"  live:  {n_live} images")
    print(f"  spoof: {n_spoof} images")
    return base


# ── Step 2: Run 2-iteration training smoke test ──────────────────────
def smoke_test(data_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model
    model = LivenessResNet(pretrained=True).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Build a small dataloader using the train.py machinery
    from src.train import scan_data_dir, LivenessSubset
    samples = scan_data_dir(data_dir)
    transform = get_transforms_by_mode("combined", img_size=224)
    dataset = LivenessSubset(samples, transform)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=8, shuffle=True, num_workers=0,
    )

    print(f"  Device:      {device}")
    print(f"  Dataset:     {len(dataset)} samples")
    print(f"  Model params:{sum(p.numel() for p in model.parameters()):,}")

    model.train()
    for iteration, (images, labels) in enumerate(loader):
        if iteration >= 2:
            break

        images = images.to(device)
        labels = labels.float().to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        has_nan = torch.isnan(loss).item()

        print(f"\n  Iteration {iteration + 1}/2:")
        print(f"    Batch shape:  {list(images.shape)}")
        print(f"    Labels:       {labels.tolist()}")
        print(f"    Predictions:  {[round(p, 4) for p in outputs.detach().cpu().tolist()]}")
        print(f"    Loss value:   {loss.item():.6f}")
        print(f"    Loss is NaN:  {has_nan}")
        print(f"    Grad norm:    {sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None):.4f}")

        assert not has_nan, "FAIL: Loss is NaN!"
        assert images.shape[1:] == (3, 224, 224), f"FAIL: Wrong shape {images.shape}"

    return True


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print()
    print("=" * 60)
    print("  PHASE 3 SMOKE TEST")
    print("  DataLoader -> Model -> Loss -> Backward")
    print("=" * 60)

    print("\n[1/2] Generating synthetic images in dataset/train/ ...")
    data_dir = generate_images()

    print("\n[2/2] Running 2-iteration training smoke test ...")
    success = smoke_test(data_dir)

    print()
    print("=" * 60)
    if success:
        print("  [PASS] Full pipeline works: load -> forward -> loss -> backward")
    else:
        print("  [FAIL] Smoke test encountered errors")
    print("=" * 60)
    print()
