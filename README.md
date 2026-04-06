# CNN Liveness Detection in Biometric Systems

> **Master's Thesis** — Application of Convolutional Neural Networks (CNN) for Liveness Detection in Biometric Systems with Data Augmentation Techniques Against Spoofing Attacks

---

## 📋 Overview

This project implements a CNN-based face liveness detection system to distinguish **genuine (live)** faces from **spoofed (fake)** presentations in biometric authentication pipelines. It explores how **data augmentation techniques** can improve model robustness against various spoofing attack vectors (printed photos, screen replays, 3D masks, etc.).

## 🗂️ Project Structure

```
project00/
├── configs/                  # Training & experiment configuration files
├── dataset/
│   ├── raw/                  # Original unprocessed dataset
│   │   ├── real/             # Genuine face samples
│   │   └── spoof/            # Spoofed face samples
│   └── processed/            # Preprocessed & split dataset
│       ├── train/            # Training set (real/ & spoof/)
│       ├── val/              # Validation set (real/ & spoof/)
│       └── test/             # Test set (real/ & spoof/)
├── src/                      # Source code
│   ├── data/                 # Dataset loading, preprocessing, augmentation
│   ├── models/               # CNN architectures & model definitions
│   ├── training/             # Training loops, callbacks, schedulers
│   ├── evaluation/           # Metrics, evaluation scripts, visualization
│   └── utils/                # Helper functions & utilities
├── notebooks/                # Jupyter notebooks for EDA & experiments
├── results/
│   ├── figures/              # Plots, confusion matrices, ROC curves
│   ├── logs/                 # TensorBoard logs & training logs
│   └── checkpoints/          # Saved model weights
├── requirements.txt          # Python dependencies
└── README.md
```

## 🛠️ Tech Stack

| Category              | Library            | Purpose                                    |
| --------------------- | ------------------ | ------------------------------------------ |
| Deep Learning         | PyTorch            | Model training & inference                 |
| Computer Vision       | OpenCV             | Image preprocessing & face detection       |
| Data Augmentation     | Albumentations     | Advanced augmentation pipeline             |
| Face Processing       | facenet-pytorch    | MTCNN face detection & FaceNet embeddings  |
| ML Utilities          | scikit-learn       | Metrics, data splitting, classification    |
| Visualization         | Matplotlib         | Plotting results & analysis                |
| Experiment Tracking   | TensorBoard        | Training monitoring & comparison           |
| Data Processing       | NumPy, Pandas      | Numerical computation & data management    |

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- CUDA-compatible GPU (recommended)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd project00

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Quick Start

```bash
# 1. Place raw data in dataset/raw/{real,spoof}/
# 2. Run preprocessing (coming in Phase 2)
# 3. Train model (coming in Phase 3)
# 4. Evaluate results (coming in Phase 4)
```

## 📊 Research Methodology

1. **Data Collection** — Gather face images (real & spoof) from benchmark datasets
2. **Preprocessing** — Face detection, alignment, and normalization via MTCNN
3. **Data Augmentation** — Apply augmentation strategies to improve generalization
4. **Model Training** — Train CNN architectures with cross-validation
5. **Evaluation** — Assess performance using accuracy, precision, recall, F1, AUC-ROC, and EER

## 📝 License

This project is part of academic research for a Master's thesis.

---

*Built with PyTorch • Last updated: April 2026*
