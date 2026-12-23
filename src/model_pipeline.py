
# ============================================================
# OPTIMAL PRICE PREDICTION
# COMPLETE MACHINE LEARNING PIPELINE
# ============================================================

import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "decision_tree_tuned.pkl"

PREPROCESSOR_PATH = (
    ROOT / "reports" / "preprocessing" / "preprocessor.joblib"
)

PIPELINE_PATH = ROOT / "models" / "final_pipeline.joblib"


# ============================================================
# 2. LOAD TRAINED PREPROCESSOR AND MODEL
# ============================================================

print("Loading Preprocessor and Decision Tree Model...")

preprocessor = joblib.load(PREPROCESSOR_PATH)
decision_tree = joblib.load(MODEL_PATH)

print("Preprocessor Loaded Successfully!")
print("Decision Tree Model Loaded Successfully!")

# ============================================================
# 3. CREATE COMPLETE PIPELINE
# ============================================================

final_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", decision_tree)
])

print("\nComplete Machine Learning Pipeline Created!")

# ============================================================
# 4. SAVE COMPLETE PIPELINE
# ============================================================

joblib.dump(final_pipeline, PIPELINE_PATH)

print("\nFinal Pipeline Saved Successfully!")
print("Location:", PIPELINE_PATH)

# ============================================================
# 5. VERIFY SAVED PIPELINE
# ============================================================

loaded_pipeline = joblib.load(PIPELINE_PATH)

print("\nSaved Pipeline Loaded Successfully!")

print("\nPipeline Steps:")

for name, step in loaded_pipeline.named_steps.items():
    print(name, ":", type(step).__name__)

print("\nPipeline Verification Completed!")
