
# ============================================================
# OPTIMAL PRICE PREDICTION
# FINAL MODEL EVALUATION
# ============================================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FOLDER = ROOT / "reports" / "preprocessing"
MODEL_PATH = ROOT / "models" / "decision_tree_tuned.pkl"

# ============================================================
# 2. LOAD TEST DATA
# ============================================================

test_data = pd.read_csv(
    DATA_FOLDER / "processed_test_data.csv"
)

print("Testing Dataset Loaded Successfully!")
print("Testing Shape:", test_data.shape)

# ============================================================
# 3. SEPARATE FEATURES AND TARGET
# ============================================================

TARGET = "optimal_price_usd"

X_test = test_data.drop(columns=[TARGET])
y_test = test_data[TARGET]

# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

model = joblib.load(MODEL_PATH)

print("\nFinal Decision Tree Model Loaded Successfully!")

# ============================================================
# 5. PREDICTION
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# 6. EVALUATION METRICS
# ============================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\n===================================")
print("FINAL DECISION TREE MODEL RESULTS")
print("===================================")

print("MAE      :", round(mae, 4))
print("MSE      :", round(mse, 4))
print("RMSE     :", round(rmse, 4))
print("R2 Score :", round(r2, 4))

# ============================================================
# 8. SAVE PREDICTION RESULTS
# ============================================================

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

OUTPUT_FOLDER = ROOT / "output"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

results.to_csv(
    OUTPUT_FOLDER / "final_model_evaluation.csv",
    index=False
)

print("\nEvaluation Results Saved Successfully!")
print("\nEvaluation Completed!")
