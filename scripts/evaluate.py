# scripts/evaluate.py

import sys
import os
import re
import argparse

# Add current working directory to sys.path for imports
sys.path.append(os.getcwd())

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.evaluation import (
    compute_coverage,
    compute_interval_width,
    compute_rmse,
)

# =======================
# 📥 加载预测文件
# =======================
def load_prediction_csv(path, pred_col):
    df = pd.read_csv(path)
    y_true = df["y_true"].values
    y_pred = df[pred_col].values

    has_interval = "y_lower" in df.columns and "y_upper" in df.columns
    y_lower = df["y_lower"].values if has_interval else None
    y_upper = df["y_upper"].values if has_interval else None

    return y_true, y_pred, y_lower, y_upper


# =======================
# 📊 指标计算逻辑
# =======================
def evaluate_prediction_intervals(y_true, y_pred, y_lower, y_upper, quantile):
    metrics = {}

    # Always compute RMSE
    metrics[f"rmse_p{quantile}"] = compute_rmse(y_true, y_pred)

    # Optional interval metrics
    if y_lower is not None and y_upper is not None:
        metrics["coverage"] = compute_coverage(y_true, y_lower, y_upper)
        metrics["interval_width"] = compute_interval_width(y_lower, y_upper)

    return metrics


# =======================
# 📈 可视化（仅有 interval 时画图）
# =======================
def plot_intervals(y_true, y_pred, y_lower, y_upper, save_path=None, n=100, quantile=None):
    if y_lower is None or y_upper is None:
        print("[WARN] Interval bounds not available. Skipping plot.")
        return

    x = np.arange(n)
    plt.figure(figsize=(10, 5))
    plt.plot(x, y_true[:n], label="True", color="black")
    plt.plot(x, y_pred[:n], label=f"Pred P{quantile}", color="blue")
    plt.fill_between(x, y_lower[:n], y_upper[:n], color="blue", alpha=0.3, label="Prediction Interval")
    plt.legend()
    plt.xlabel("Time")
    plt.ylabel("Load")
    plt.title(f"Prediction Interval Visualization (P{quantile}) (First 100 samples)")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# =======================
# 🧪 主程序
# =======================
def main(input_path="data/preds/calibrated_p90_predictions.csv"):
    filename = os.path.basename(input_path)
    match = re.search(r'p(\d+)_predictions\.csv', filename)
    if match:
        quantile = match.group(1)
    else:
        raise ValueError("Invalid filename format. Expected 'pXX_predictions.csv' where XX is a number.")

    pred_col = f"y_pred_p{quantile}"
    plot_path = f"data/preds/interval_plot_p{quantile}.png"

    print(f"[INFO] Loading prediction result from {input_path}")
    y_true, y_pred, y_lower, y_upper = load_prediction_csv(input_path, pred_col)

    print(f"[INFO] Computing available metrics...")
    metrics = evaluate_prediction_intervals(y_true, y_pred, y_lower, y_upper, quantile)

    print(f"\n[RESULT] Evaluation Summary:")
    for k, v in metrics.items():
        print(f" - {k}: {v:.4f}")

    print(f"[INFO] Attempting plot...")
    plot_intervals(y_true, y_pred, y_lower, y_upper, save_path=plot_path, quantile=quantile)

    print("[INFO] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate predictions")
    parser.add_argument('--input_path', type=str, default="data/preds/calibrated_p90_predictions.csv", help='Path to the prediction CSV file')
    args = parser.parse_args()
    main(args.input_path)