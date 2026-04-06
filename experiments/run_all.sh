#!/bin/bash
# =================================================================
#  Run All Augmentation Experiments
# =================================================================
#  Trains the liveness CNN four times — once per augmentation mode.
#  Logs are saved to results/logs/train_<mode>.log
#
#  Usage:
#      bash experiments/run_all.sh
#      bash experiments/run_all.sh --epochs 10   # override epochs
# =================================================================

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────
MODES=("none" "basic" "advanced" "combined")
DATA_DIR="dataset/train"
EPOCHS="${1:---epochs 30}"         # pass --epochs N as first arg to override
LOG_DIR="results/logs"
SCRIPT="src/train.py"

# ── Ensure log directory exists ───────────────────────────────────
mkdir -p "$LOG_DIR"

echo ""
echo "========================================================"
echo "  Liveness Detection  -  All Augmentation Experiments"
echo "========================================================"
echo "  Modes:    ${MODES[*]}"
echo "  Data dir: $DATA_DIR"
echo "  Logs:     $LOG_DIR/"
echo "========================================================"

TOTAL_START=$(date +%s)

for mode in "${MODES[@]}"; do
    echo ""
    echo "--------------------------------------------------------"
    echo "  Starting experiment:  aug_mode = $mode"
    echo "  Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "--------------------------------------------------------"

    python "$SCRIPT" \
        --aug_mode "$mode" \
        --data_dir "$DATA_DIR" \
        --epochs 30 \
        --seed 42 \
        2>&1 | tee "${LOG_DIR}/train_${mode}.log"

    echo "  Finished: $mode"
done

TOTAL_END=$(date +%s)
ELAPSED=$(( TOTAL_END - TOTAL_START ))

echo ""
echo "========================================================"
echo "  All experiments completed in ${ELAPSED}s"
echo "  Checkpoints: results/checkpoints/"
echo "  TensorBoard: tensorboard --logdir results/logs/"
echo "========================================================"
echo ""
