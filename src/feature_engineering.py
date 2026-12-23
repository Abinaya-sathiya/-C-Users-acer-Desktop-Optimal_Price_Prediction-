
# ============================================================
# OPTIMAL PRICE PREDICTION
# FEATURE ENGINEERING
# ============================================================

import pandas as pd
from pathlib import Path

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    ROOT / "data" / "raw" /
    "Optimal_Price_Prediction_Decision_Trees.csv"
)

OUTPUT_PATH = (
    ROOT / "data" / "processed" /
    "feature_engineered_dataset.csv"
)

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading Dataset...")

df = pd.read_csv(INPUT_PATH)

print("Dataset Loaded Successfully!")
print("Original Shape:", df.shape)

# ============================================================
# 3. DATE FEATURE ENGINEERING
# ============================================================

print("\nCreating Date Features...")

if "record_date" in df.columns:

    df["record_date"] = pd.to_datetime(
        df["record_date"],
        errors="coerce"
    )

    df["record_quarter"] = df["record_date"].dt.quarter
    df["record_month"] = df["record_date"].dt.month
    df["record_year"] = df["record_date"].dt.year
    df["record_day"] = df["record_date"].dt.day
    df["record_dayofweek"] = df["record_date"].dt.dayofweek

    print("Date Features Created Successfully!")

else:
    raise ValueError("record_date column not found!")

# ============================================================
# 4. REMOVE UNNECESSARY IDENTIFIER
# ============================================================

if "product_id" in df.columns:

    df.drop(columns=["product_id"], inplace=True)

    print("Product ID Removed Successfully!")

# ============================================================
# 5. CHECK NEW FEATURES
# ============================================================

print("\nNewly Created Features:")

date_features = [
    "record_quarter",
    "record_month",
    "record_year",
    "record_day",
    "record_dayofweek"
]

print(df[date_features].head())

# ============================================================
# 6. CHECK DATASET INFORMATION
# ============================================================

print("\nFeature Engineering Summary")

print("Final Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df[date_features].isnull().sum())

# ============================================================
# 7. SAVE FEATURE ENGINEERED DATASET
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nFeature Engineered Dataset Saved Successfully!")
print("Location:", OUTPUT_PATH)

print("\nFEATURE ENGINEERING COMPLETED!")
