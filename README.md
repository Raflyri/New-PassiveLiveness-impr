# CNN Liveness Detection in Biometric Systems

> **Master's Thesis** — Application of Convolutional Neural Networks (CNN) for Liveness Detection in Biometric Systems with Data Augmentation Techniques Against Spoofing Attacks.

---

## 📋 Overview

This project implements a robust **Face Liveness Detection** (Anti-Spoofing) system using **ResNet-18**. The primary research focus is evaluating how domain-specific **data augmentation** (simulating moiré patterns, screen glare, and sensor noise) improves model generalization against sophisticated spoofing attacks like high-resolution screen replays and printed photo presentations.

## 🗂️ Project Structure

```text
project00/
├── dataset/                  # Prepared datasets (train/val/test)
├── src/                      # Core Source Code
│   ├── augmentation.py       # Albumentations pipelines (Moire, SunFlare, etc.)
│   ├── preprocessing.py      # MTCNN face detection & cropping utilities
│   ├── dataset.py            # PyTorch Dataset implementation
│   ├── model.py              # ResNet-18 architecture with binary head
│   ├── train.py              # Training script with augmentation modes
│   ├── evaluate.py           # Evaluation script (AUC, EER, HTER, Confusion Matrix)
│   ├── live_test.py          # Real-time webcam inference script
│   ├── prepare_celeba.py     # CelebA-Spoof dataset sampling & partitioning
│   └── compare_experiments.py # Script to visualize results across all modes
├── experiments/
│   └── run_all.sh            # Automation script for all augmentation experiments
├── results/                  # Generated plots, logs, and checkpoints
│   ├── checkpoints/          # Best model weights (.pth)
│   ├── figures/              # Metrics visualization
│   └── logs/                 # TensorBoard & console logs
├── requirements.txt          # Project dependencies
└── README.md
```

## 🛠️ Tech Stack

- **Deep Learning**: `PyTorch`, `torchvision`
- **Computer Vision**: `OpenCV`, `MTCNN` (via `facenet-pytorch`)
- **Data Augmentation**: `Albumentations`
- **Metrics & Analysis**: `scikit-learn`, `Matplotlib`, `Seaborn`
- **Monitoring**: `TensorBoard`

## 🚀 Getting Started

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd project00

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Preparation (CelebA-Spoof)

Sample a balanced and strictly partitioned subset (Train/Val/Test) from the CelebA-Spoof dataset:

```bash
python src/prepare_celeba.py \
    --annotation  path/to/train_label.txt \
    --celeba-root path/to/CelebA_Spoof/ \
    --output-dir  dataset \
    --n-train 700 --n-val 150 --n-test 500
```

### 3. Running Experiments

The project supports four augmentation modes to study their impact:

- `none`: Baseline (No augmentation).
- `basic`: Standard geometric (flip, rotate) and colour transforms.
- `advanced`: Domain-specific transforms (**Moiré effect**, **Screen grid**, **Sun flare**).
- `combined`: Both basic and advanced transforms.

**Train all modes automatically:**

```bash
bash experiments/run_all.sh --epochs 30
```

**Manual Training:**

```bash
python src/train.py --aug_mode combined --epochs 30 --batch_size 32
```

## 📊 Evaluation & Results

### Model Evaluation

Generate detailed performance metrics (Accuracy, AUC, EER, HTER) and plots:

```bash
python src/evaluate.py --aug_mode combined --data_dir dataset
```

### Comparative Analysis

Compare metrics across all trained modes to see the performance lift from advanced augmentations:

```bash
python src/compare_experiments.py
```

### Metrics Visualized

The system automatically generates:

- **ROC Curves** with EER (Equal Error Rate) calculation.
- **Confusion Matrices** for detailed error analysis.
- **Comparison Tables** saved as `.csv` for thesis documentation.

## 📹 Real-Time Live Test

Test the trained model using your webcam. The script performs real-time face detection (MTCNN) and liveness classification:

```bash
python src/live_test.py --model_path results/checkpoints/best_model_combined.pth
```

*Press **'q'** to exit the webcam feed.*

---

## 📝 Research Methodology

1. **Face Detection**: MTCNN is used to locate and crop faces, ensuring the model focuses on facial features rather than background noise.
2. **Domain-Specific Augmentation**: Custom Albumentations simulate artefacts from **Replay Attacks** (Moiré interference) and **Print Attacks** (specular glare).
3. **Metrics**: Performance is measured using **HTER** (Half Total Error Rate) and **AUC-ROC**, which are standard in liveness detection research.
---
*Built with PyTorch • Last updated: April 2026*
