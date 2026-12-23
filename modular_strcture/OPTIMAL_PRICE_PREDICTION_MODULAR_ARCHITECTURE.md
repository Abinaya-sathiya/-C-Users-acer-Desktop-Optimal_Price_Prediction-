# Optimal Price Prediction Using Decision Trees
## Modular Project Architecture

**Project type:** Supervised Machine Learning – Regression  
**Target variable:** `optimal_price_usd`  
**Primary model:** Tuned `DecisionTreeRegressor`  
**Dataset:** `Optimal_Price_Prediction_Decision_Trees.csv`

This architecture separates experimentation in Jupyter Notebooks from reusable Python modules. It is designed around the work completed in this project and keeps the `src` folder focused on the code needed to reproduce the final prediction pipeline.

---

## 1. Project root structure

```text
OPTIMAL_PRICE_PREDICTION/
│
├── data/
│   ├── raw/
│   │   └── Optimal_Price_Prediction_Decision_Trees.csv
│   │
│   └── processed/
│       ├── cleaned_dataset.csv
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_preprocessing.ipynb
│   ├── 06_model_training_comparison.ipynb
│   ├── 07_hyperparameter_tuning.ipynb
│   ├── 08_model_evaluation.ipynb
│   └── 09_final_pipeline.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── hyperparameter_tuning.py
│   ├── model_comparison.py
│   ├── model_pipeline.py
│   └── prediction.py
│
├── models/
│   └── final_pipeline.joblib
│
├── reports/
│   ├── eda/
│   ├── model_comparison.csv
│   └── final_model_evaluation.csv
│
├── app/
│   └── app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

> **Note:** This is the proposed logical structure. Keep your existing folder and file names if they already work. The notebook names above are an organizational suggestion, not a requirement to recreate notebooks or move completed work.

---

## 2. Dataset module

The dataset module stores the original data and the outputs produced during cleaning and splitting.

```text
data/
├── raw/
│   └── Optimal_Price_Prediction_Decision_Trees.csv
│
└── processed/
    ├── cleaned_dataset.csv
    ├── X_train.csv
    ├── X_test.csv
    ├── y_train.csv
    └── y_test.csv
```

**Purpose**

- `raw/` – Original dataset.
- `cleaned_dataset.csv` – Dataset after data-cleaning operations.
- `X_train.csv` and `X_test.csv` – Training and testing input features.
- `y_train.csv` and `y_test.csv` – Training and testing target values.

Target column: `optimal_price_usd`.

---

## 3. Jupyter Notebook module

All experiments and detailed analysis can remain in notebooks.

| Notebook | Responsibility |
|---|---|
| `01_data_understanding.ipynb` | Understand dataset shape, columns and data types. |
| `02_eda.ipynb` | Univariate, bivariate and correlation analysis. |
| `03_data_cleaning.ipynb` | Handle missing values, duplicates and data-quality issues. |
| `04_feature_engineering.ipynb` | Create or transform useful input features. |
| `05_preprocessing.ipynb` | Prepare numerical and categorical features. |
| `06_model_training_comparison.ipynb` | Train and compare regression algorithms. |
| `07_hyperparameter_tuning.ipynb` | Tune the Decision Tree model. |
| `08_model_evaluation.ipynb` | Evaluate the final model on testing data. |
| `09_final_pipeline.ipynb` | Build, save and reload the complete pipeline. |

**Important:** Continue using your existing notebooks. These names describe the logical workflow; they do not mean you must create duplicate notebooks.

---

## 4. Source code modular structure

The `src/` folder contains reusable Python code. Each file has one main responsibility.

```text
src/
├── __init__.py
├── config.py
├── data_loader.py
├── data_cleaning.py
├── feature_engineering.py
├── preprocessing.py
├── model_training.py
├── model_evaluation.py
├── hyperparameter_tuning.py
├── model_comparison.py
├── model_pipeline.py
└── prediction.py
```

### 4.1 Module responsibilities

| File | Responsibility |
|---|---|
| `config.py` | Store dataset paths, target column and model settings. |
| `data_loader.py` | Load the raw or processed dataset. |
| `data_cleaning.py` | Reusable missing-value and duplicate-handling functions. |
| `feature_engineering.py` | Apply the project's approved feature transformations. |
| `preprocessing.py` | Define numerical and categorical preprocessing using scikit-learn. |
| `model_training.py` | Train the selected Decision Tree regressor. |
| `model_evaluation.py` | Calculate MAE, MSE, RMSE and R². |
| `hyperparameter_tuning.py` | Run GridSearchCV or the selected tuning procedure. |
| `model_comparison.py` | Compare regression models using consistent evaluation metrics. |
| `model_pipeline.py` | Combine preprocessing and the trained model into one pipeline. |
| `prediction.py` | Load the saved pipeline and predict an optimal price for new input. |

**Keep in mind:** You do not need to move all your notebook code into `src`. Add a module when its functionality is needed outside the notebook or must be reused by the application.

---

## 5. Model training and selection

The project compares regression algorithms before selecting the Decision Tree model for the stated problem.

Candidate models used in the reported comparison:

1. Linear Regression
2. Gradient Boosting Regressor
3. Random Forest Regressor
4. Extra Trees Regressor
5. Hist Gradient Boosting Regressor
6. Decision Tree Regressor

### Selected model

`DecisionTreeRegressor`

Reported tuned parameters:

```python
DecisionTreeRegressor(
    max_depth=12,
    max_features=None,
    min_samples_leaf=20,
    min_samples_split=50,
    random_state=42
)
```

The parameters above reflect the reported tuning result. Use the actual fitted estimator saved in the final artifact when making predictions.

**Model selection note:** The Decision Tree is retained as the project’s specified model. The comparison results should still be reported honestly; do not claim that it has the best test score if another regressor scores higher.

---

## 6. Evaluation module

The final model is evaluated using the held-out test dataset.

| Metric | Meaning |
|---|---|
| MAE | Average absolute prediction error. |
| MSE | Average squared prediction error. |
| RMSE | Square root of MSE, in the target's units. |
| R² | Proportion of target variance explained by the model. |

Evaluation flow:

```text
Testing Features (X_test)
          │
          ▼
   Saved ML Pipeline
          │
          ▼
   Predicted Prices
          │
          ▼
 Compare with y_test
          │
          ▼
 MAE | MSE | RMSE | R²
```

Use the test set for final evaluation after model selection and tuning. Do not use test results to repeatedly tune the model.

---

## 7. Final machine learning pipeline

The preprocessing transformer and Decision Tree estimator are saved together as one pipeline.

```text
New Product Details
        │
        ▼
Input Validation
        │
        ▼
Saved Preprocessing
(ColumnTransformer)
        │
        ▼
Tuned Decision Tree Regressor
        │
        ▼
Predicted Optimal Price
        │
        ▼
Display Price in USD
```

### Pipeline artifact

```text
models/
└── final_pipeline.joblib
```

The reported pipeline contains:

- Preprocessing: `ColumnTransformer`
- Model: `DecisionTreeRegressor`
- Preprocessed feature count: 48
- Model expected feature count: 48

The matching feature counts confirm the reported dimensional compatibility. They do not alone guarantee that every input column, data type and category is correct; prediction inputs must follow the fitted pipeline's feature contract.

---

## 8. Prediction module

The prediction module loads the complete saved pipeline and accepts new product details.

Expected workflow:

1. Receive new product feature values.
2. Check that the required input columns are present.
3. Load `models/final_pipeline.joblib`.
4. Pass the input through the saved preprocessing and model steps.
5. Return the predicted `optimal_price_usd`.

Example usage, after implementing `src/prediction.py`:

```python
from src.prediction import predict_price

# Example:
# prediction = predict_price(new_product_data)
# print("Predicted Optimal Price (USD):", prediction)
```

The example shows the intended interface. The import will work only after the function is implemented with the project's actual input schema.

---

## 9. Optional application module

```text
app/
└── app.py
```

The application can provide a simple interface to enter product details and display the predicted optimal price.

The application should reuse the saved pipeline. It should not independently recreate or refit preprocessing.

This folder is optional if the project is currently limited to notebook-based machine learning.

---

## 10. Project workflow

```text
Raw Dataset
     │
     ▼
Data Understanding
     │
     ▼
Exploratory Data Analysis
     │
     ▼
Data Cleaning
     │
     ▼
Feature Engineering
     │
     ▼
Data Preprocessing
     │
     ▼
Train-Test Split
     │
     ▼
Regression Model Training
     │
     ▼
Model Comparison
     │
     ▼
Decision Tree Hyperparameter Tuning
     │
     ▼
Final Model Evaluation
     │
     ▼
Preprocessing + Decision Tree Pipeline
     │
     ▼
Save final_pipeline.joblib
     │
     ▼
New Product Price Prediction
```

---

## 11. Installation and execution

Install project dependencies:

```bash
pip install -r requirements.txt
```

Suggested core dependencies:

```text
pandas
numpy
scikit-learn
joblib
matplotlib
seaborn
```

Add application dependencies only if an application is implemented.

Run a notebook from Jupyter, or execute a Python module from the project root using:

```bash
python -m src.prediction
```

This command requires an executable entry point in `prediction.py`; otherwise, import and call the prediction function from a separate script or application.

---

## 12. Final architecture summary

The project follows a modular machine learning workflow:

- **Data layer:** Stores raw and processed datasets.
- **Notebook layer:** Performs analysis, experimentation and model development.
- **Source layer:** Organizes reusable ML functions.
- **Model layer:** Stores the fitted preprocessing-and-model pipeline.
- **Evaluation layer:** Stores model comparison and final evaluation reports.
- **Application layer:** Optionally accepts new product details and displays predicted prices.

The central deployment artifact is `models/final_pipeline.joblib`. It combines preprocessing and the tuned Decision Tree regressor so that new data receives the same transformations used during model training.

**Architecture status:** This document describes the proposed modular organization. It does not claim that every listed module or application feature has already been implemented.
