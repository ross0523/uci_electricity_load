# scripts/predict_p50.py

import sys
import os

# Add current working directory to sys.path for imports
sys.path.append(os.getcwd())

import joblib
import pandas as pd

from utils.extract_features import extract_multi_client_samples
# =======================
# 🔄 测试数据加载函数（你来补）
# =======================
def load_test_data():
    test_path = 'data/uci_dataset/test.csv'
    horizon = 1
    include_stats = True
    X_test, y_test = extract_multi_client_samples(test_path, horizon, include_stats)
    return X_test, y_test

# =======================
# 🎯 主函数
# =======================
def main():
    model_path = "models/model_p50.joblib"
    output_path = "data/preds/p50_predictions.csv"

    print(f"[INFO] Loading model from {model_path}...")
    model = joblib.load(model_path)

    print("[INFO] Loading test data...")
    X_test, y_test = load_test_data()

    print(f"[INFO] Predicting P50 (median)...")
    y_pred = model.predict(X_test)

    print(f"[INFO] Saving predictions to {output_path}...")
    df = pd.DataFrame({
        "y_true": y_test,
        "y_pred_p50": y_pred
    })
    df.to_csv(output_path, index=False)

    print("[INFO] Done.")

if __name__ == "__main__":
    main()