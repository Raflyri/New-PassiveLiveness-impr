"""
CelebA-Spoof Dataset Preparation
=================================
Reads CelebA-Spoof annotation files (TXT or JSON), samples a strict partitioned
subset of images into train/, val/, and test/, completely avoiding overlap.

Usage
-----
    python src/prepare_celeba.py \
        --annotation  path/to/train_label.txt \
        --celeba-root path/to/CelebA_Spoof/ \
        --output-dir  dataset \
        --n-train 700 --n-val 150 --n-test 500
"""

import os
import json
import shutil
import random
import argparse
from pathlib import Path
from collections import Counter

# ── CelebA-Spoof column indices ──────────────────────────────────────
LIVE_SPOOF_INDEX = 43   # 0 = live, 1 = spoof
SPOOF_TYPE_INDEX = 40   # Categorical spoof-type code

def parse_annotation_txt(annotation_path: str) -> list[dict]:
    samples = []
    skipped = 0
    with open(annotation_path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            parts = line.strip().split()
            if len(parts) < LIVE_SPOOF_INDEX + 1:
                skipped += 1
                continue
            try:
                samples.append({
                    "path": parts[0],
                    "label": int(parts[LIVE_SPOOF_INDEX]),
                    "spoof_type": int(parts[SPOOF_TYPE_INDEX]),
                })
            except (ValueError, IndexError) as exc:
                skipped += 1
    if skipped:
        print(f"  Skipped {skipped} malformed lines.")
    return samples

def parse_annotation_json(annotation_path: str) -> list[dict]:
    with open(annotation_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    samples = []
    for img_path, attrs in data.items():
        if len(attrs) < LIVE_SPOOF_INDEX + 1:
            continue
        samples.append({
            "path": img_path,
            "label": int(attrs[LIVE_SPOOF_INDEX]),
            "spoof_type": int(attrs[SPOOF_TYPE_INDEX]),
        })
    return samples

def parse_annotations(annotation_path: str) -> list[dict]:
    ext = Path(annotation_path).suffix.lower()
    if ext == ".json":
        print(f"  Detected JSON annotation: {annotation_path}")
        return parse_annotation_json(annotation_path)
    else:
        print(f"  Detected TXT annotation:  {annotation_path}")
        return parse_annotation_txt(annotation_path)

def slice_disjoint_subsets(samples: list[dict], n_train: int, n_val: int, n_test: int, seed: int = 42) -> dict:
    """Returns strictly disjoint partitions for train, val, and test sequences by scrambling."""
    random.seed(seed)

    live  = [s for s in samples if s["label"] == 0]
    spoof = [s for s in samples if s["label"] == 1]
    
    # Shuffle fully
    random.shuffle(live)
    random.shuffle(spoof)

    def partition(data):
        return (
            data[:n_train], 
            data[n_train:n_train+n_val], 
            data[n_train+n_val:n_train+n_val+n_test]
        )

    l_train, l_val, l_test = partition(live)
    s_train, s_val, s_test = partition(spoof)

    return {
        "train": (l_train, s_train),
        "val":   (l_val, s_val),
        "test":  (l_test, s_test),
    }

def copy_images(selected: list[dict], celeba_root: Path, dest_dir: Path, class_name: str) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()
    copied = 0

    for sample in selected:
        src = celeba_root / sample["path"]
        if not src.exists():
            continue

        stem = src.stem
        suffix = src.suffix
        name = f"{stem}{suffix}"
        counter = 1
        while name in used_names:
            name = f"{stem}_{counter}{suffix}"
            counter += 1
        used_names.add(name)

        shutil.copy2(str(src), str(dest_dir / name))
        copied += 1

    return copied

def prepare(annotation_path: str, celeba_root: str, output_dir: str, n_train: int, n_val: int, n_test: int, seed: int) -> None:
    celeba_root = Path(celeba_root)
    output_dir  = Path(output_dir)

    print("\n╔══════════════════════════════════════════════╗")
    print("║   CelebA-Spoof  ·  Strict Partitioning       ║")
    print("╚══════════════════════════════════════════════╝\n")

    print("[1/3] Parsing annotations …")
    samples = parse_annotations(annotation_path)
    print(f"       Total entries parsed: {len(samples):,}")

    print(f"\n[2/3] Slicing into strictly disjoint subsets...")
    print(f"       Configuration per class -> Train={n_train}, Val={n_val}, Test={n_test}")
    splits = slice_disjoint_subsets(samples, n_train, n_val, n_test, seed)

    print(f"\n[3/3] Copying to directories ({output_dir}/)...")
    for phase, (live_list, spoof_list) in splits.items():
        dst_live = output_dir / phase / "live"
        dst_spoof = output_dir / phase / "spoof"
        
        c_live = copy_images(live_list, celeba_root, dst_live, "live")
        c_spoof = copy_images(spoof_list, celeba_root, dst_spoof, "spoof")
        
        print(f"  [{phase:>5}]  Live: {c_live:>4} | Spoof: {c_spoof:>4} | Total: {c_live + c_spoof:>4}")
        
    print("\n✓ Preparation Complete.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", required=True)
    parser.add_argument("--celeba-root", required=True)
    parser.add_argument("--output-dir", default="dataset", help="Default: dataset/")
    parser.add_argument("--n-train", type=int, default=700)
    parser.add_argument("--n-val", type=int, default=150)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare(
        annotation_path=args.annotation,
        celeba_root=args.celeba_root,
        output_dir=args.output_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
