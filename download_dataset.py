
import pandas as pd
from ucimlrepo import fetch_ucirepo

print("Downloading UCI Auto MPG Dataset...")

# Fetch dataset from UCI Repository
auto_mpg = fetch_ucirepo(id=9)

# Get input features and target
features = auto_mpg.data.features
target = auto_mpg.data.targets

# Combine into one dataframe
df = pd.concat([features, target], axis=1)

# Save original dataset
df.to_csv("data/auto_mpg.csv", index=False)

print("\nDataset downloaded successfully!")

print("\nFirst five records:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset shape:")
print(df.shape)

print("\nMPG statistics:")
print(df["mpg"].describe())
