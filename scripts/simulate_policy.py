# scripts/simulate_policy.py

import sys
import os

# Add current working directory to sys.path for imports
sys.path.append(os.getcwd())

import pandas as pd

from utils.scheduling import evaluate_policy

# ============================
# ⚙️ 设定参数
# ============================
THRESHOLD = 8000
PRED_FILES = {
    "p50": "data/preds/p50_predictions.csv",
    "raw_p90": "data/preds/raw_p90_predictions.csv",
    "calibrated_p90": "data/preds/calibrated_p90_predictions.csv"
}
OUTPUT_PATH = "data/preds/policy_metrics.csv"

# ============================
# 🎯 主函数
# ============================
def main():
    results = []

    for name, path in PRED_FILES.items():
        print(f"[INFO] Processing: {name}")

        df = pd.read_csv(path)
        y_true = df["y_true"].values
        if f"y_pred_{name}" in df.columns:
            y_pred = df[f"y_pred_{name}"].values
        else:
            # fallback to generic column
            y_pred = df[[col for col in df.columns if "y_pred" in col][0]].values

        metrics = evaluate_policy(y_true, y_pred, threshold=THRESHOLD)
        metrics["strategy"] = name
        results.append(metrics)

    # 保存结果
    df_out = pd.DataFrame(results)
    df_out = df_out[["strategy", "missed_peaks", "false_alarms", "trigger_count"]]
    df_out.to_csv(OUTPUT_PATH, index=False)

    print(f"\n[RESULT] Saved to {OUTPUT_PATH}")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
