"""
Training Script for CNN Liveness Detection
============================================
Trains a ResNet-18 model with configurable data augmentation strategies
and tracks performance via TensorBoard. Supports strict train/val folders.
"""

import os
import sys
import random
import argparse
import time
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import LivenessResNet
from src.augmentation import get_transforms_by_mode, get_val_transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
CLASS_MAP = {"live": 1, "spoof": 0}

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

class LivenessSubset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        image = cv2.imread(str(path))
        if image is None:
            raise IOError(f"Cannot read image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transformed = self.transform(image=image)
        return transformed["image"], label

def scan_data_dir(data_dir: str | Path) -> list[tuple[Path, int]]:
    data_dir = Path(data_dir)
    samples = []
    for class_name, label in CLASS_MAP.items():
        class_dir = data_dir / class_name
        if not class_dir.exists(): continue
        for p in sorted(class_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((p, label))
    return samples

def prepare_loaders(data_dir: str, aug_mode: str, batch_size: int = 32, seed: int = 42) -> tuple[DataLoader, DataLoader]:
    root_dir = Path(data_dir)
    # Target exact inner folders per User requirements
    train_dir = root_dir / "train"
    val_dir = root_dir / "val"
    test_dir = root_dir / "test"
    
    if not train_dir.exists() or not val_dir.exists():
        # Fallback if the user just gave 'dataset/train' expecting to run the old code, 
        # point them back to the exact folder
        train_dir = root_dir
        val_dir = root_dir

    train_samples = scan_data_dir(train_dir)
    val_samples = scan_data_dir(val_dir)

    if not train_samples:
        raise FileNotFoundError(f"No train images found in {train_dir}")
        
    # --- Strict Assertions to guard Data Leakage ---
    train_stems = set(p.name for p, _ in train_samples)
    val_stems = set(p.name for p, _ in val_samples)
    
    if train_dir != val_dir: # Only assert if they are actually different folders
        assert len(train_stems & val_stems) == 0, f"Data Leakage ERROR: {len(train_stems & val_stems)} overlapping files between Train and Val!"
        
    if test_dir.exists():
        test_samples = scan_data_dir(test_dir)
        test_stems = set(p.name for p, _ in test_samples)
        assert len(train_stems & test_stems) == 0, f"Data Leakage ERROR: {len(train_stems & test_stems)} overlapping files between Train and Test!"
        assert len(val_stems & test_stems) == 0, f"Data Leakage ERROR: {len(val_stems & test_stems)} overlapping files between Val and Test!"

    train_ds = LivenessSubset(train_samples, get_transforms_by_mode(aug_mode))
    val_ds   = LivenessSubset(val_samples,   get_val_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    return train_loader, val_loader

def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: optim.Optimizer, device: torch.device) -> float:
    model.train()
    running_loss = 0.0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)

@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    for images, labels in loader:
        images = images.to(device)
        labels_f = labels.float().to(device)
        outputs = model(images)
        loss = criterion(outputs, labels_f)
        running_loss += loss.item() * images.size(0)
        all_preds.extend(outputs.cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())

    avg_loss = running_loss / len(loader.dataset)
    preds_binary = [1 if p > 0.5 else 0 for p in all_preds]
    accuracy = accuracy_score(all_labels, preds_binary)
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except ValueError:
        auc = 0.0
    return avg_loss, accuracy, auc

def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*64}")
    print(f"  TRAINING  -  Liveness Detection CNN (ResNet-18)")
    print(f"{'='*64}")
    print(f"  Device:       {device}")
    print(f"  Aug mode:     {args.aug_mode}")
    print(f"  Epochs:       {args.epochs}")
    print(f"  Learning rate:{args.lr}")
    print(f"  Data dir:     {args.data_dir}")
    print(f"{'='*64}\n")

    train_loader, val_loader = prepare_loaders(args.data_dir, args.aug_mode, args.batch_size, args.seed)
    print(f"  Train samples: {len(train_loader.dataset):,}")
    print(f"  Val samples:   {len(val_loader.dataset):,}\n")

    model = LivenessResNet(pretrained=True).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    log_dir = Path(args.log_dir) / args.aug_mode
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_auc = 0.0

    print(f"  {'Epoch':>7}  {'Train Loss':>10}  {'Val Loss':>10}  {'Val Acc':>8}  {'Val AUC':>8}  {'Time':>6}")
    print(f"  {'-'*7}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*6}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_auc = validate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("AUC/val", val_auc, epoch)

        is_best = val_auc > best_auc
        if is_best:
            best_auc = val_auc
            ckpt_path = ckpt_dir / f"best_model_{args.aug_mode}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_auc": val_auc,
                "val_acc": val_acc,
                "aug_mode": args.aug_mode,
            }, str(ckpt_path))

        marker = "  *" if is_best else ""
        print(f"  [{epoch:>3}/{args.epochs}]  {train_loss:>10.4f}  {val_loss:>10.4f}  {val_acc:>8.4f}  {val_auc:>8.4f}  {elapsed:>5.1f}s{marker}")

    writer.close()
    print(f"\n  Training complete  [{args.aug_mode}]  |  Best Val AUC: {best_auc:.4f}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aug_mode", choices=["none", "basic", "advanced", "combined"], default="combined")
    parser.add_argument("--data_dir", default="dataset", help="Root dir containing train/ and val/")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_dir", default="results/logs")
    parser.add_argument("--ckpt_dir", default="results/checkpoints")
    args = parser.parse_args()
    train(args)
