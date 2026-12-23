
# ============================================================
# OPTIMAL PRICE PREDICTION
# MACHINE LEARNING PIPELINE TESTING
# ============================================================

import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "feature_engineered_dataset.csv"

PIPELINE_PATH = ROOT / "models" / "final_pipeline.joblib"

OUTPUT_PATH = ROOT / "output" / "pipeline_test_results.csv"

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# ============================================================
# 3. SEPARATE FEATURES AND TARGET
# ============================================================

TARGET = "optimal_price_usd"

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found!")

X = df.drop(columns=[TARGET])

y = df[TARGET]

# Remove Product ID if it was removed during training
if "product_id" in X.columns:
    X = X.drop(columns=["product_id"])

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# ============================================================
# 4. SPLIT TESTING DATA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTesting Data Shape:", X_test.shape)

# ============================================================
# 5. LOAD SAVED PIPELINE
# ============================================================

print("\nLoading Final ML Pipeline...")

pipeline = joblib.load(PIPELINE_PATH)

print("Final Pipeline Loaded Successfully!")

# ============================================================
# 6. MAKE PREDICTIONS
# ============================================================

print("\nGenerating Predictions...")

y_pred = pipeline.predict(X_test)

print("Predictions Generated Successfully!")

# ============================================================
# 7. MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("\n========================================")
print("       PIPELINE TEST RESULTS")
print("========================================")

print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

# ============================================================
# 8. ACTUAL VS PREDICTED PRICE
# ============================================================

results = pd.DataFrame({
    "Actual_Price": y_test.values,
    "Predicted_Price": y_pred,
    "Prediction_Error": y_test.values - y_pred
})

print("\nACTUAL VS PREDICTED PRICE")

print(results.head(10).to_string(index=False))

# ============================================================
# 9. SAVE RESULTS
# ============================================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

results.to_csv(OUTPUT_PATH, index=False)

print("\nPipeline Testing Results Saved Successfully!")
print("Location:", OUTPUT_PATH)

# ============================================================
# 10. FINAL STATUS
# ============================================================

print("\n========================================")
print("PIPELINE TESTING COMPLETED SUCCESSFULLY")
print("========================================")
