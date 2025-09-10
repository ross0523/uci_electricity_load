# utils/evaluation.py

import numpy as np

# ---------------------------------------------
# 📐 1. Interval Evaluation
# ---------------------------------------------

def compute_coverage(y_true, y_lower, y_upper):
    """
    Compute empirical coverage of prediction intervals.
    """
    covered = (y_true >= y_lower) & (y_true <= y_upper)
    return np.mean(covered)


def compute_interval_width(y_lower, y_upper):
    """
    Compute the average width of prediction intervals.
    """
    return np.mean(y_upper - y_lower)


def compute_rmse(y_true, y_pred):
    """
    Root Mean Square Error between prediction and true values.
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def compute_mae(y_true, y_pred):
    """
    Mean Absolute Error between prediction and true values.
    """
    return np.mean(np.abs(y_true - y_pred))


def compute_pinball_loss(y_true, y_pred, alpha=0.9):
    """
    Quantile loss (pinball loss) for quantile regression evaluation.
    """
    diff = y_true - y_pred
    return np.mean(np.maximum(alpha * diff, (alpha - 1) * diff))


# ---------------------------------------------
# ⚡ 2. Scheduling Policy Evaluation
# ---------------------------------------------

def simulate_policy_metrics(y_true, y_pred, threshold):
    """
    Evaluate a simple threshold-based policy:
    - Trigger = 1 if predicted value > threshold
    - True peak = y_true > threshold

    Returns:
        missed_peaks: real peaks not triggered
        false_alarms: trigger on non-peaks
        trigger_count: total number of triggers
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    trigger = y_pred > threshold
    real_peak = y_true > threshold

    missed_peaks = np.sum(real_peak & ~trigger)
    false_alarms = np.sum(~real_peak & trigger)
    trigger_count = np.sum(trigger)

    return {
        "missed_peaks": missed_peaks,
        "false_alarms": false_alarms,
        "trigger_count": trigger_count,
    }