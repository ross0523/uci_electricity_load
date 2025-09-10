# scripts/calibrate.py

import sys
import os
import argparse

# Add current working directory to sys.path for imports
sys.path.append(os.getcwd())

import joblib
import numpy as np
import pandas as pd

from utils.model_wrappers import calibrate_quantile_model
from utils.extract_features import extract_multi_client_samples

# =======================
# 🔄 数据加载部分（你来补）
# =======================
def load_calibration_data():
    # Path to calibration data
    calib_path = 'data/uci_dataset/calibration.csv'
    horizon = 1
    include_stats = True
    X_calib, y_calib = extract_multi_client_samples(calib_path, horizon, include_stats)
    return X_calib, y_calib

def load_test_data():
    # Path to test data
    test_path = 'data/uci_dataset/test.csv'
    horizon = 1
    include_stats = True
    X_test, y_test = extract_multi_client_samples(test_path, horizon, include_stats)
    return X_test, y_test

# =======================
# 🎯 主函数
# =======================
def main(alpha=0.1):
    print("[INFO] Loading model_p90.joblib...")
    model_p90 = joblib.load("models/model_p90.joblib")

    print("[INFO] Loading calibration data...")
    X_calib, y_calib = load_calibration_data()

    print("[INFO] Calibrating with split-conformal (MAPIE)...")
    mapie_model = calibrate_quantile_model(model_p90, X_calib, y_calib, alpha=alpha, method="quantile")

    print("[INFO] Loading test data for prediction...")
    X_test, y_test = load_test_data()

    print("[INFO] Predicting with calibrated model...")
    y_pred, y_interval = mapie_model.predict(X_test, return_pred_int=True)

    y_lower = y_interval[:, 0, 0]
    y_upper = y_interval[:, 1, 0]

    print("[INFO] Saving prediction results...")
    output = pd.DataFrame({
        "y_true": y_test,
        f"y_pred_p{int((1 - alpha) * 100)}": y_pred,
        "y_lower": y_lower,
        "y_upper": y_upper,
    })
    output.to_csv(f"data/preds/calibrated_p{int((1 - alpha) * 100)}_predictions.csv", index=False)
    print(f"[INFO] Results saved to data/preds/calibrated_p{int((1 - alpha) * 100)}_predictions.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate quantile model")
    parser.add_argument('--alpha', type=float, default=0.1, help='Alpha value for calibration (default: 0.1)')
    args = parser.parse_args()
    main(args.alpha)