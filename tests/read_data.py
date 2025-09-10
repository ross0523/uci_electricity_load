import pandas as pd

# Read the data file
df = pd.read_csv('data/LD2011_2014.txt', sep=';')

# Print column information
print("Columns in the dataset:")
print(df.columns.tolist())

# Print basic info
print("\nDataFrame Info:")
df.info()
