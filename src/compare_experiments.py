import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import evaluate_model

def run_comparisons(data_dir="dataset/train", ckpt_dir="results/checkpoints"):
    modes = ["none", "basic", "advanced", "combined"]
    
    results = []
    
    print("\n" + "="*50)
    print("  PHASE 4: EXPERIMENT COMPARISON")
    print("="*50)
    
    for mode in modes:
        print(f"[*] Evaluating \'{mode}\' checkpoint...")
        try:
            metrics = evaluate_model(aug_mode=mode, data_dir=data_dir, ckpt_dir=ckpt_dir)
            results.append(metrics)
        except Exception as e:
            print(f"    [Error] Failed to evaluate {mode}: {e}")
            
    if not results:
        print("No valid results computed. Exiting.")
        return
        
    df = pd.DataFrame(results)
    
    # Fix column ordering just in case
    cols = ["aug_mode", "Accuracy", "AUC", "EER", "HTER"]
    df = df[[c for c in cols if c in df.columns]]
    
    # Print the aggregate table
    print("\n" + "="*60)
    print("                  COMPARISON TABLE")
    print("="*60)
    print(df.to_string(index=False, float_format="%.4f"))
    print("="*60)
    
    # ── Save CSV ──
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "comparison_table.csv", index=False)
    
    # ── Save Grouped Bar Chart ──
    features = ["Accuracy", "AUC", "EER", "HTER"]
    x = np.arange(len(features))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot grouped bars
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, mode in enumerate(modes):
        mode_data = df[df["aug_mode"] == mode]
        if mode_data.empty:
            continue
        vals = mode_data.iloc[0][features].tolist()
        # center the 4 bars over their respective feature label
        offset = (i - 1.5) * width
        rects = ax.bar(x + offset, vals, width, label=mode.capitalize(), color=colors[i])
        ax.bar_label(rects, padding=3, fmt="%.3f", fontsize=8)
        
    ax.set_ylabel('Score / Rate')
    ax.set_title('Evaluation Metrics by Augmentation Strategy')
    ax.set_xticks(x)
    ax.set_xticklabels(features)
    
    # Place legend outside right
    box = ax.get_position()
    ax.set_position([box.x0, box.y0, box.width * 0.85, box.height])
    ax.legend(title='Aug Mode', loc='center left', bbox_to_anchor=(1, 0.5))
    
    plt.tight_layout()
    plt.savefig(results_dir / "comparison_chart.png", dpi=300)
    plt.close()
    
    print("\n[✔] Generated: results/comparison_table.csv")
    print("[✔] Generated: results/comparison_chart.png")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run comparisons across all checkpoints.")
    parser.add_argument("--data_dir", default="dataset/train")
    parser.add_argument("--ckpt_dir", default="results/checkpoints")
    args = parser.parse_args()
    
    run_comparisons(args.data_dir, args.ckpt_dir)
