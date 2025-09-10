import pandas as pd
import numpy as np
import os

from tqdm import tqdm

def aggregate_to_hourly(df, client_col):
    """
    Aggregate 15-minute data to hourly average kW for a specific client.
    Assumes df has 'timestamp' as datetime index and client_col as the load column.
    """
    df = df.set_index('timestamp')
    hourly_df = df[client_col].resample('h').mean().reset_index()
    return hourly_df

def extract_past_load(hourly_df, t, window=24):
    """
    Extract past 24 hourly loads: [y_{t-23}, ..., y_{t}]
    """
    return hourly_df['load'].iloc[t - window + 1 : t + 1].values  # Assuming 'load' is the column after aggregation

def extract_time_features(timestamp):
    """
    Extract time features: hour (0-23), weekday (0-6), is_weekend (0/1)
    """
    hour = timestamp.hour
    weekday = timestamp.weekday()
    is_weekend = 1 if weekday >= 5 else 0
    return np.array([hour, weekday, is_weekend])

def extract_stat_features(past_load):
    """
    Extract optional statistical features: mean, max, std of past 24 hours
    """
    return np.array([np.mean(past_load), np.max(past_load), np.std(past_load)])

def extract_training_samples(data_path, client_col, horizon=1, include_stats=False):
    """
    Generate input-prediction pairs for training.
    - data_path: Path to the CSV data file
    - client_col: Column name of the client's load data
    - horizon: Number of hours ahead to predict
    - include_stats: Whether to include statistical features

    Returns: X (features), y (targets)
    """
    # Determine separator based on file extension
    ext = os.path.splitext(data_path)[1].lower()
    if ext == '.txt':
        df = pd.read_csv(data_path, sep=';', decimal=',', low_memory=False)
    else:
        df = pd.read_csv(data_path, low_memory=False)  # Default sep=','

    # Rename first column to 'timestamp'
    df = df.rename(columns={df.columns[0]: 'timestamp'})

    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Ensure client_col is numeric (convert if necessary)
    if not pd.api.types.is_numeric_dtype(df[client_col]):
        df[client_col] = df[client_col].astype(str).str.replace(',', '.').astype(float)

    # Aggregate to hourly
    hourly_df = aggregate_to_hourly(df, client_col)
    hourly_df = hourly_df.rename(columns={client_col: 'load'})

    features = []
    targets = []

    for t in range(24, len(hourly_df) - horizon):
        past_load = extract_past_load(hourly_df, t)
        time_feats = extract_time_features(hourly_df['timestamp'].iloc[t])

        feat_vector = np.concatenate([past_load, time_feats])

        if include_stats:
            stat_feats = extract_stat_features(past_load)
            feat_vector = np.concatenate([feat_vector, stat_feats])

        target = hourly_df['load'].iloc[t + horizon]

        features.append(feat_vector)
        targets.append(target)

    return np.array(features), np.array(targets)

def extract_multi_client_samples(data_path, horizon=1, include_stats=False):
    """
    Generate input-prediction pairs for all clients in the dataset.
    - data_path: Path to the data file
    - horizon: Number of hours ahead to predict
    - include_stats: Whether to include statistical features

    Returns: X (features), y (targets) concatenated across all clients
    """
    # Load the dataset once
    ext = os.path.splitext(data_path)[1].lower()
    if ext == '.txt':
        df = pd.read_csv(data_path, sep=';', decimal=',', low_memory=False)
    else:
        df = pd.read_csv(data_path, low_memory=False)  # Default sep=','

    # Rename first column to 'timestamp'
    df = df.rename(columns={df.columns[0]: 'timestamp'})

    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Identify client columns
    client_cols = [col for col in df.columns if col.startswith('MT_')]

    # Ensure all client_cols are numeric
    for col in tqdm(client_cols, desc="Converting columns to numeric"):
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(str).str.replace(',', '.').astype(float)

    X_all = []
    y_all = []

    for client_col in tqdm(client_cols, desc="Processing clients"):
        # Aggregate to hourly for this client
        hourly_df = aggregate_to_hourly(df, client_col)
        hourly_df = hourly_df.rename(columns={client_col: 'load'})

        features = []
        targets = []

        for t in range(24, len(hourly_df) - horizon):
            past_load = extract_past_load(hourly_df, t)
            time_feats = extract_time_features(hourly_df['timestamp'].iloc[t])

            feat_vector = np.concatenate([past_load, time_feats])

            if include_stats:
                stat_feats = extract_stat_features(past_load)
                feat_vector = np.concatenate([feat_vector, stat_feats])

            target = hourly_df['load'].iloc[t + horizon]

            features.append(feat_vector)
            targets.append(target)

        if features:
            X_all.append(np.array(features))
            y_all.append(np.array(targets))

    if X_all:
        X = np.vstack(X_all)
        y = np.concatenate(y_all)
    else:
        X, y = np.array([]), np.array([])

    return X, y

if __name__ == "__main__":
    # Example usage for testing
    sample_path = 'data/uci_dataset/train.csv'  # Adjust if needed
    horizon = 1
    include_stats = True

    # test extract_multi_client_samples
    X, y = extract_multi_client_samples(sample_path, horizon, include_stats)
    print("Feature matrix X shape:", X.shape)  # e.g., (num_samples, 30)
    print("Target vector y shape:", y.shape)  # e.g., (num_samples,)
    print("Number of samples:", len(y))


