import pandas as pd
import os

# Load the dataset
data_path = 'data/LD2011_2014.txt'  # Adjust path if necessary, assuming scripts is sibling to data
df = pd.read_csv(data_path, sep=';')

# Rename the first column to 'timestamp' for clarity
df = df.rename(columns={df.columns[0]: 'timestamp'})

# Convert timestamp to datetime
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Define the time periods
train_start = pd.to_datetime('2012-01-01')
train_end = pd.to_datetime('2013-12-31 23:59:59')

calib_start = pd.to_datetime('2014-01-01')
calib_end = pd.to_datetime('2014-06-30 23:59:59')

test_start = pd.to_datetime('2014-07-01')
test_end = pd.to_datetime('2014-12-31 23:59:59')

# Split the datasets
train_df = df[(df['timestamp'] >= train_start) & (df['timestamp'] <= train_end)]
calib_df = df[(df['timestamp'] >= calib_start) & (df['timestamp'] <= calib_end)]
test_df = df[(df['timestamp'] >= test_start) & (df['timestamp'] <= test_end)]

# Save to CSV files
os.makedirs('data/uci_dataset', exist_ok=True)
train_df.to_csv('data/uci_dataset/train.csv', index=False)
calib_df.to_csv('data/uci_dataset/calibration.csv', index=False)
test_df.to_csv('data/uci_dataset/test.csv', index=False)

print("Datasets split and saved successfully.")
