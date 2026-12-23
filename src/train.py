
# ============================================================
# OPTIMAL PRICE PREDICTION
# FINAL DECISION TREE MODEL TRAINING
# ============================================================

import pandas as pd
import joblib

from pathlib import Path
from sklearn.tree import DecisionTreeRegressor

# ============================================================
# 1. PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FOLDER = ROOT / "reports" / "preprocessing"
MODEL_FOLDER = ROOT / "models"

MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD PROCESSED TRAINING DATA
# ============================================================

train_data = pd.read_csv(
    DATA_FOLDER / "processed_train_data.csv"
)

print("Training Dataset Loaded Successfully!")
print("Training Shape:", train_data.shape)

# ============================================================
# 3. SEPARATE FEATURES AND TARGET
# ============================================================

TARGET = "optimal_price_usd"

X_train = train_data.drop(columns=[TARGET])
y_train = train_data[TARGET]

print("Number of Features:", X_train.shape[1])

# ============================================================
# 4. FINAL TUNED DECISION TREE MODEL
# ============================================================

model = DecisionTreeRegressor(
    max_depth=12,
    max_features=None,
    min_samples_leaf=20,
    min_samples_split=50,
    random_state=42
)

# ============================================================
# 5. TRAIN MODEL
# ============================================================

print("\nTraining Final Decision Tree Model...")

model.fit(X_train, y_train)

print("Model Training Completed Successfully!")

# ============================================================
# 6. SAVE MODEL
# ============================================================

model_path = MODEL_FOLDER / "decision_tree_tuned.pkl"

joblib.dump(
    model,
    model_path
)

print("\nFinal Model Saved Successfully!")
print("Model Location:", model_path)

print("\nTraining Process Completed!")
