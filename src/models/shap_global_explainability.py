
import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "models/xgboost_default.joblib"

X_VALIDATION_PATH = (
    "data/processed/X_validation_processed.npz"
)

FEATURE_NAMES_PATH = (
    "data/processed/processed_feature_names.csv"
)

OUTPUT_DIR = "outputs/figures/shap"

REPORT_DIR = "outputs/reports"

SAMPLE_SIZE = 5000
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD MODEL
# ============================================================

print("\nLOADING XGBOOST MODEL")
print("=" * 75)

model = joblib.load(MODEL_PATH)

print("Model loaded successfully.")

# ============================================================
# 3. LOAD VALIDATION DATA
# ============================================================

print("\nLOADING VALIDATION DATA")
print("=" * 75)

X_validation = load_npz(X_VALIDATION_PATH)

feature_df = pd.read_csv(FEATURE_NAMES_PATH)

feature_names = feature_df["feature_name"].tolist()

if X_validation.shape[1] != len(feature_names):
    raise ValueError(
        "Feature count mismatch between matrix and feature names."
    )

print("Validation shape:", X_validation.shape)
print("Number of features:", len(feature_names))

# ============================================================
# 4. CREATE REPRODUCIBLE SAMPLE
# ============================================================

print("\nCREATING SHAP SAMPLE")
print("=" * 75)

rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(SAMPLE_SIZE, X_validation.shape[0])

sample_indices = rng.choice(
    X_validation.shape[0],
    size=sample_size,
    replace=False
)

X_sample = X_validation[sample_indices].toarray()

X_sample_df = pd.DataFrame(
    X_sample,
    columns=feature_names
)

print("SHAP sample shape:", X_sample_df.shape)

# ============================================================
# 5. CREATE TREE EXPLAINER
# ============================================================

print("\nINITIALISING SHAP TREE EXPLAINER")
print("=" * 75)

explainer = shap.TreeExplainer(model)

# ============================================================
# 6. CALCULATE SHAP VALUES
# ============================================================

print("\nCALCULATING SHAP VALUES")
print("=" * 75)

shap_values = explainer.shap_values(X_sample_df)

# For binary XGBoost classification, SHAP may return either
# a two-dimensional array or a class-specific array.
if isinstance(shap_values, list):
    shap_values = shap_values[-1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, -1]

if shap_values.shape != X_sample_df.shape:
    raise ValueError(
        f"Unexpected SHAP shape: {shap_values.shape}"
    )

print("SHAP calculation completed.")
print("SHAP values shape:", shap_values.shape)

# ============================================================
# 7. GLOBAL FEATURE IMPORTANCE
# ============================================================

print("\nCALCULATING GLOBAL FEATURE IMPORTANCE")
print("=" * 75)

importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature_name": feature_names,
    "mean_absolute_shap": importance
})

importance_df = importance_df.sort_values(
    by="mean_absolute_shap",
    ascending=False
).reset_index(drop=True)

importance_df["importance_rank"] = (
    np.arange(1, len(importance_df) + 1)
)

importance_df.to_csv(
    f"{REPORT_DIR}/shap_global_feature_importance.csv",
    index=False
)

print("\nTOP 15 FEATURES")
print(
    importance_df.head(15).to_string(index=False)
)

# ============================================================
# 8. SHAP BAR PLOT
# ============================================================

print("\nGENERATING SHAP FEATURE IMPORTANCE PLOT")

plt.figure(figsize=(12, 9))

shap.summary_plot(
    shap_values,
    X_sample_df,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.title(
    "Global SHAP Feature Importance - XGBoost",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/shap_global_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 9. SHAP BEESWARM PLOT
# ============================================================

print("\nGENERATING SHAP SUMMARY PLOT")

plt.figure(figsize=(12, 10))

shap.summary_plot(
    shap_values,
    X_sample_df,
    max_display=20,
    show=False
)

plt.title(
    "SHAP Summary Plot - XGBoost Fraud Detection",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/shap_summary_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 10. SAVE SHAP VALUES
# ============================================================

shap_values_df = pd.DataFrame(
    shap_values,
    columns=feature_names
)

shap_values_df.to_csv(
    f"{REPORT_DIR}/shap_validation_sample_values.csv",
    index=False
)

print("\nOUTPUT FILES")
print("=" * 75)

print(
    f"{REPORT_DIR}/shap_global_feature_importance.csv"
)

print(
    f"{REPORT_DIR}/shap_validation_sample_values.csv"
)

print(
    f"{OUTPUT_DIR}/shap_global_importance.png"
)

print(
    f"{OUTPUT_DIR}/shap_summary_beeswarm.png"
)

print("\nGLOBAL SHAP EXPLAINABILITY COMPLETED SUCCESSFULLY")
