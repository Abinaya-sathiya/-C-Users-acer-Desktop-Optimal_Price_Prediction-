# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 2. DEFINE PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PREPROCESSING_DIR = ROOT / "reports" / "preprocessing"

OUTPUT_DIR = ROOT / "reports" / "model_training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 3. LOAD PREPROCESSED DATA
# ============================================================

train_data = pd.read_csv(
    PREPROCESSING_DIR / "processed_train_data.csv"
)

test_data = pd.read_csv(
    PREPROCESSING_DIR / "processed_test_data.csv"
)

print("Training data:", train_data.shape)
print("Testing data:", test_data.shape)