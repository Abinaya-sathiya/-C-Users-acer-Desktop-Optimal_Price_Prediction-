
# ============================================================
# OPTIMAL PRICE PREDICTION
# COMPLETE MACHINE LEARNING PIPELINE
# ============================================================

import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

PREPROCESSOR_PATH = (
    ROOT / "reports" / "preprocessing" / "preprocessor.joblib"
)

MODEL_PATH = (
    ROOT / "models" / "decision_tree_tuned.pkl"
)

OUTPUT_FOLDER = ROOT / "models"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

FINAL_PIPELINE_PATH = (
    OUTPUT_FOLDER / "final_pipeline.joblib"
)

# ============================================================
# 2. CHECK EXISTING FILES
# ============================================================

if not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError(
        f"Preprocessor not found: {PREPROCESSOR_PATH}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

# ============================================================
# 3. LOAD EXISTING FITTED PREPROCESSOR
# ============================================================

preprocessor = joblib.load(PREPROCESSOR_PATH)

print("Fitted Preprocessor Loaded Successfully!")

# ============================================================
# 4. LOAD EXISTING TUNED DECISION TREE
# ============================================================

model = joblib.load(MODEL_PATH)

print("Tuned Decision Tree Model Loaded Successfully!")

# ============================================================
# 5. VERIFY FEATURE COMPATIBILITY
# ============================================================

processed_feature_count = len(
    preprocessor.get_feature_names_out()
)

model_feature_count = model.n_features_in_

print("\nPreprocessed Features:", processed_feature_count)
print("Model Expected Features:", model_feature_count)

if processed_feature_count != model_feature_count:
    raise ValueError(
        "Feature mismatch! Preprocessor output does not "
        "match the trained Decision Tree input."
    )

print("Feature Compatibility Verified!")

# ============================================================
# 6. CREATE COMPLETE ML PIPELINE
# ============================================================

final_pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", model)
    ]
)

print("\nComplete Machine Learning Pipeline Created!")

# ============================================================
# 7. SAVE FINAL PIPELINE
# ============================================================

joblib.dump(
    final_pipeline,
    FINAL_PIPELINE_PATH
)

print("\nFinal Pipeline Saved Successfully!")
print("Location:", FINAL_PIPELINE_PATH)

# ============================================================
# 8. VERIFY SAVED PIPELINE
# ============================================================

loaded_pipeline = joblib.load(
    FINAL_PIPELINE_PATH
)

print("\nSaved Pipeline Loaded Successfully!")

print("\nPipeline Steps:")

for step_name, step_object in loaded_pipeline.steps:
    print(f"{step_name}: {type(step_object).__name__}")

# ============================================================
# 9. FINAL MESSAGE
# ============================================================

print("\n========================================")
print("MACHINE LEARNING PIPELINE COMPLETED")
print("========================================")

print("Preprocessor: Loaded and Reused")
print("Decision Tree: Loaded and Reused")
print("Hyperparameter Tuning: Not Repeated")
print("Pipeline: Saved Successfully")
print("\nFinal File: models/final_pipeline.joblib")
