import pandas as pd

# Paths to the split files
train_path = 'data/uci_dataset/train.csv'
calib_path = 'data/uci_dataset/calibration.csv'
test_path = 'data/uci_dataset/test.csv'

# Load the datasets (assuming they are not too large individually)
train_df = pd.read_csv(train_path)
calib_df = pd.read_csv(calib_path)
test_df = pd.read_csv(test_path)

# Convert timestamp to datetime
train_df['timestamp'] = pd.to_datetime(train_df['timestamp'])
calib_df['timestamp'] = pd.to_datetime(calib_df['timestamp'])
test_df['timestamp'] = pd.to_datetime(test_df['timestamp'])

# Function to get stats
def get_stats(df, name):
    min_ts = df['timestamp'].min()
    max_ts = df['timestamp'].max()
    row_count = len(df)
    print(f"{name} Set:")
    print(f"  Row count: {row_count}")
    print(f"  Min timestamp: {min_ts}")
    print(f"  Max timestamp: {max_ts}")
    return row_count

# Get stats for each
train_rows = get_stats(train_df, "Training")
calib_rows = get_stats(calib_df, "Calibration")
test_rows = get_stats(test_df, "Test")

# Calculate proportions
total_rows = train_rows + calib_rows + test_rows
print("\nProportions:")
print(f"  Training: {train_rows / total_rows * 100:.2f}%")
print(f"  Calibration: {calib_rows / total_rows * 100:.2f}%")
print(f"  Test: {test_rows / total_rows * 100:.2f}%")
