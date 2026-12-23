
# ============================================================
# OPTIMAL PRICE PREDICTION
# NEW PRODUCT PRICE PREDICTION
# ============================================================

import pandas as pd
import joblib
from pathlib import Path

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "final_pipeline.joblib"

OUTPUT_FOLDER = ROOT / "output"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD COMPLETE ML PIPELINE
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Final pipeline not found: {MODEL_PATH}"
    )

pipeline = joblib.load(MODEL_PATH)

print("Complete ML Pipeline Loaded Successfully!")

# ============================================================
# 3. LOAD NEW PRODUCT DATA
# ============================================================

input_path = input(
    "\nEnter CSV file path containing new product details: "
).strip().strip('"')

if not Path(input_path).is_file():
    raise FileNotFoundError(
        f"Input dataset not found: {input_path}"
    )

new_data = pd.read_csv(input_path)

print("\nNew Product Dataset Loaded!")
print("Input Shape:", new_data.shape)

# ============================================================
# 4. VALIDATE INPUT FEATURES
# ============================================================

preprocessor = pipeline.named_steps["preprocessing"]

if not hasattr(preprocessor, "feature_names_in_"):
    raise ValueError(
        "Cannot identify the original input feature names."
    )

expected_features = list(preprocessor.feature_names_in_)

missing_features = [
    col for col in expected_features
    if col not in new_data.columns
]

if missing_features:
    raise ValueError(
        f"Missing required features: {missing_features}"
    )

extra_features = [
    col for col in new_data.columns
    if col not in expected_features
]

if extra_features:
    print("Ignoring extra columns:", extra_features)

# Keep the original input features in training order
X_new = new_data[expected_features].copy()

# ============================================================
# 5. PREDICT OPTIMAL PRICE
# ============================================================

predicted_prices = pipeline.predict(X_new)

# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

results = pd.DataFrame({
    "Product Number": range(1, len(X_new) + 1),
    "Predicted Optimal Price (USD)": predicted_prices
})

print("\n===================================")
print("OPTIMAL PRICE PREDICTION RESULTS")
print("===================================")

print(results.to_string(index=False))

# ============================================================
# 7. SAVE PREDICTIONS
# ============================================================

OUTPUT_PATH = (
    OUTPUT_FOLDER / "predicted_optimal_prices.csv"
)

results.to_csv(OUTPUT_PATH, index=False)

print("\nPredictions Saved Successfully!")
print("Location:", OUTPUT_PATH)

# ============================================================
# 8. COMPLETION
# ============================================================

print("\n===================================")
print("PRICE PREDICTION COMPLETED")
print("===================================")
