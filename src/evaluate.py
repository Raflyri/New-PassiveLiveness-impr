import os
import sys
import argparse
from pathlib import Path
import json

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import LivenessResNet
from src.train import scan_data_dir, LivenessSubset
from src.augmentation import get_val_transforms

def prepare_test_loader(data_dir: str, batch_size: int = 32) -> DataLoader:
    # Intelligently target dataset/test if root dataset/ is provided
    root_dir = Path(data_dir)
    test_dir = root_dir / "test"
    if not test_dir.exists():
        test_dir = root_dir # fallback if direct dir is passed

    test_samples = scan_data_dir(test_dir)
    if not test_samples:
        raise FileNotFoundError(f"Could not locate any valid images in {test_dir}/{{live,spoof}}")
    
    test_ds = LivenessSubset(test_samples, get_val_transforms())
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

def evaluate_model(aug_mode: str, data_dir: str, ckpt_dir: str, batch_size: int = 32) -> dict:    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ── 1. Create precisely an isolated TEST loader ──────────────────────────
    test_loader = prepare_test_loader(data_dir, batch_size)
    
    # ── 2. Load the best Model Checkpoint ────────────────────────────────────
    model = LivenessResNet(pretrained=False).to(device)
    
    ckpt_path = Path(ckpt_dir) / f"best_model_{aug_mode}.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Cannot find checkpoint: {ckpt_path}. Did you run train.py first?")
        
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
        
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    
    # ── 3. Run Inference ─────────────────────────────────────────────────────
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            all_preds.extend(outputs.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    preds_binary = (all_preds > 0.5).astype(int)
    
    # ── 4. Compute Metrics ───────────────────────────────────────────────────
    acc = accuracy_score(all_labels, preds_binary)
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except ValueError:
        auc = 0.5 # Default fallback
        
    fpr, tpr, thresholds = roc_curve(all_labels, all_preds)
    fnr = 1 - tpr
    
    idxEER = np.nanargmin(np.absolute((fnr - fpr)))
    eer_threshold = thresholds[idxEER]
    eer = fpr[idxEER]
    
    hter = (fpr[idxEER] + fnr[idxEER]) / 2.0
    
    # ── 5. Generate Plots ────────────────────────────────────────────────────
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.plot(fpr[idxEER], tpr[idxEER], 'ro', label=f'EER = {eer:.4f}')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Acceptance Rate (FAR)')
    plt.ylabel('True Positive Rate (1 - FRR)')
    plt.title(f'ROC Curve - {aug_mode.capitalize()}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(results_dir / f"roc_{aug_mode}.png", dpi=300)
    plt.close()
    
    cm = confusion_matrix(all_labels, preds_binary)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Spoof (0)', 'Live (1)'], 
                yticklabels=['Spoof (0)', 'Live (1)'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {aug_mode.capitalize()}')
    plt.tight_layout()
    plt.savefig(results_dir / f"cm_{aug_mode}.png", dpi=300)
    plt.close()
    
    metrics = {
        "aug_mode": aug_mode,
        "Accuracy": float(acc),
        "AUC": float(auc),
        "EER": float(eer),
        "HTER": float(hter)
    }
    
    return metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aug_mode", required=True, choices=["none", "basic", "advanced", "combined"])
    parser.add_argument("--data_dir", default="dataset", help="Root dir (uses dataset/test automatically)")
    parser.add_argument("--ckpt_dir", default="results/checkpoints")
    args = parser.parse_args()
    
    try:
        metrics = evaluate_model(args.aug_mode, args.data_dir, args.ckpt_dir)
        print(json.dumps(metrics, indent=4))
    except Exception as e:
        print(f"Error during evaluation: {e}")
