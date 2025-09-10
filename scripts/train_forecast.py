# scripts/train_forecast.py

import sys
import os

# Add current working directory to sys.path for imports
sys.path.append(os.getcwd())

import joblib
import numpy as np
import pandas as pd

from utils.model_wrappers import train_quantile_model
from utils.extract_features import extract_multi_client_samples

# =======================
# 🔄 数据加载部分（你来补）
# =======================
def load_train_data():
    # Path to training data
    train_path = 'data/uci_dataset/train.csv'# Example client; adjust as needed
    horizon = 1
    include_stats = True

    X_train, y_train = extract_multi_client_samples(train_path, horizon, include_stats)
    return X_train, y_train

# =======================
# 🎯 主函数
# =======================
def main():
    X_train, y_train = load_train_data()

    print(f"[INFO] Loaded training data: X={X_train.shape}, y={y_train.shape}")

    # 训练 P50 模型
    print("[INFO] Training P50 model...")
    model_p50 = train_quantile_model(X_train, y_train, alpha=0.5)
    joblib.dump(model_p50, "models/model_p50.joblib")
    print("[INFO] Saved P50 model to models/model_p50.joblib")

    # 训练 P90 模型
    print("[INFO] Training P90 model...")
    model_p90 = train_quantile_model(X_train, y_train, alpha=0.9)
    joblib.dump(model_p90, "models/model_p90.joblib")
    print("[INFO] Saved P90 model to models/model_p90.joblib")


if __name__ == "__main__":
    main()