# utils/scheduling.py

import numpy as np

# ============================
# 🎯 基于预测值应用触发策略
# ============================
def apply_threshold_policy(y_pred, threshold):
    """
    Return a binary array of trigger decisions based on threshold.
    1 = trigger; 0 = no trigger
    """
    return (y_pred > threshold).astype(int)


# ============================
# 📊 策略评估函数
# ============================
def evaluate_policy(y_true, y_pred, threshold):
    """
    Compare trigger decisions against true values.

    Returns:
        - missed_peaks: actual > T but not triggered
        - false_alarms: predicted > T but actual <= T
        - trigger_count: number of times strategy triggered
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    actual_peak = (y_true > threshold).astype(int)
    trigger = apply_threshold_policy(y_pred, threshold)

    missed_peaks = int(np.sum((actual_peak == 1) & (trigger == 0)))
    false_alarms = int(np.sum((actual_peak == 0) & (trigger == 1)))
    trigger_count = int(np.sum(trigger))

    return {
        "missed_peaks": missed_peaks,
        "false_alarms": false_alarms,
        "trigger_count": trigger_count
    }