
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz


# ============================================================
# CONFIGURATION
# ============================================================

X_VALIDATION_PATH = "data/processed/X_validation_processed.npz"

XGB_MODEL_PATH = "models/xgboost_default.joblib"
ISOLATION_MODEL_PATH = "models/isolation_forest.joblib"

XGB_RISK_PATH = (
    "outputs/reports/fraud_risk_scored_validation.csv"
)

ISOLATION_PREDICTIONS_PATH = (
    "outputs/reports/isolation_forest_validation_predictions.csv"
)

OUTPUT_PATH = (
    "outputs/reports/combined_risk_anomaly_validation.csv"
)

SUMMARY_PATH = (
    "outputs/reports/combined_risk_anomaly_summary.csv"
)

XGB_THRESHOLD = 0.456
ISOLATION_THRESHOLD = 0.571824

TOLERANCE = 1e-5


# ============================================================
# 1. LOAD EXISTING VALIDATION RESULTS
# ============================================================

print("\nLOADING VALIDATION RESULTS")
print("=" * 75)

xgb_df = pd.read_csv(XGB_RISK_PATH)
isolation_df = pd.read_csv(ISOLATION_PREDICTIONS_PATH)

X_validation = load_npz(X_VALIDATION_PATH)

print("XGBoost rows:", len(xgb_df))
print("Isolation Forest rows:", len(isolation_df))
print("Validation feature shape:", X_validation.shape)


# ============================================================
# 2. VALIDATE ROW ALIGNMENT
# ============================================================

print("\nVALIDATING ROW ALIGNMENT")
print("-" * 75)

if len(xgb_df) != len(isolation_df):
    raise ValueError("Prediction files have different row counts.")

if X_validation.shape[0] != len(xgb_df):
    raise ValueError("Validation matrix and prediction files differ in size.")

if not np.array_equal(
    xgb_df["actual_fraud"].to_numpy(),
    isolation_df["actual_fraud"].to_numpy()
):
    raise ValueError("Actual fraud labels do not match row by row.")

print("Row counts match.")
print("Actual fraud labels match row by row.")


# ============================================================
# 3. LOAD TRAINED MODELS
# ============================================================

print("\nLOADING TRAINED MODELS")
print("-" * 75)

xgb_model = joblib.load(XGB_MODEL_PATH)
isolation_model = joblib.load(ISOLATION_MODEL_PATH)

print("XGBoost model loaded.")
print("Isolation Forest model loaded.")


# ============================================================
# 4. REGENERATE MODEL SCORES
# ============================================================

print("\nREGENERATING MODEL SCORES")
print("-" * 75)

# XGBoost fraud scores
xgb_scores = xgb_model.predict_proba(X_validation)[:, 1]

# Isolation Forest anomaly scores
# Higher score means more anomalous.
anomaly_scores = -isolation_model.score_samples(X_validation)

print("XGBoost scores generated:", len(xgb_scores))
print("Anomaly scores generated:", len(anomaly_scores))


# ============================================================
# 5. VERIFY SAVED SCORES
# ============================================================

print("\nVERIFYING SAVED MODEL SCORES")
print("-" * 75)

xgb_saved_scores = xgb_df["fraud_probability"].to_numpy()
anomaly_saved_scores = isolation_df["anomaly_score"].to_numpy()

xgb_match = np.allclose(
    xgb_scores,
    xgb_saved_scores,
    atol=TOLERANCE,
    rtol=0
)

anomaly_match = np.allclose(
    anomaly_scores,
    anomaly_saved_scores,
    atol=TOLERANCE,
    rtol=0
)

print("XGBoost score consistency:", xgb_match)
print("Isolation Forest score consistency:", anomaly_match)

if not xgb_match:
    raise ValueError(
        "Recalculated XGBoost scores do not match saved predictions."
    )

if not anomaly_match:
    raise ValueError(
        "Recalculated anomaly scores do not match saved predictions."
    )

print("Both model score checks passed.")


# ============================================================
# 6. GENERATE CLASSIFICATIONS
# ============================================================

print("\nGENERATING CLASSIFICATIONS")
print("-" * 75)

xgb_predictions = (
    xgb_scores >= XGB_THRESHOLD
).astype(int)

anomaly_flags = (
    anomaly_scores >= ISOLATION_THRESHOLD
).astype(int)

# Verify Isolation Forest's saved predictions.
if not np.array_equal(
    anomaly_flags,
    isolation_df["predicted_fraud"].to_numpy()
):
    raise ValueError(
        "Isolation Forest predictions do not match the selected threshold."
    )

print("XGBoost threshold:", XGB_THRESHOLD)
print("Isolation Forest threshold:", ISOLATION_THRESHOLD)

print("XGBoost fraud flags:", int(xgb_predictions.sum()))
print("Anomalous transactions:", int(anomaly_flags.sum()))


# ============================================================
# 7. BUILD COMBINED VALIDATION DATASET
# ============================================================

print("\nBUILDING COMBINED OUTPUT")
print("-" * 75)

combined_df = pd.DataFrame({
    "actual_fraud": xgb_df["actual_fraud"].to_numpy(),

    "fraud_probability": xgb_scores,

    "xgb_risk_level": xgb_df["risk_level"].to_numpy(),

    "xgb_predicted_fraud": xgb_predictions,

    "anomaly_score": anomaly_scores,

    "anomaly_threshold": ISOLATION_THRESHOLD,

    "anomaly_flag": anomaly_flags
})


# ============================================================
# 8. GENERATE COMBINED INVESTIGATION SIGNAL
# ============================================================

def assign_combined_signal(row):

    if row["xgb_predicted_fraud"] == 1 and row["anomaly_flag"] == 1:
        return "Both models raise concerns"

    elif row["xgb_predicted_fraud"] == 1:
        return "Fraud model only"

    elif row["anomaly_flag"] == 1:
        return "Anomaly model only"

    else:
        return "Neither model raises concern"


combined_df["combined_signal"] = combined_df.apply(
    assign_combined_signal,
    axis=1
)


# ============================================================
# 9. VALIDATE COMBINED OUTPUT
# ============================================================

print("\nVALIDATING COMBINED OUTPUT")
print("-" * 75)

if combined_df.isnull().any().any():
    raise ValueError("Missing values found in combined output.")

if len(combined_df) != X_validation.shape[0]:
    raise ValueError("Combined output row count is incorrect.")

if not combined_df["combined_signal"].isin([
    "Both models raise concerns",
    "Fraud model only",
    "Anomaly model only",
    "Neither model raises concern"
]).all():
    raise ValueError("Unexpected combined signal found.")

print("Missing value check: PASSED")
print("Row count check: PASSED")
print("Combined signal check: PASSED")


# ============================================================
# 10. CREATE COMBINED SUMMARY
# ============================================================

summary_df = (
    combined_df
    .groupby("combined_signal", sort=False)
    .agg(
        transactions=("actual_fraud", "size"),
        actual_fraud=("actual_fraud", "sum"),
        xgb_flagged=("xgb_predicted_fraud", "sum"),
        anomaly_flagged=("anomaly_flag", "sum"),
        average_fraud_score=("fraud_probability", "mean"),
        average_anomaly_score=("anomaly_score", "mean")
    )
    .reset_index()
)

summary_df["actual_fraud_rate"] = (
    summary_df["actual_fraud"] / summary_df["transactions"]
)


# ============================================================
# 11. SAVE OUTPUTS
# ============================================================

Path(OUTPUT_PATH).parent.mkdir(
    parents=True,
    exist_ok=True
)

combined_df.to_csv(OUTPUT_PATH, index=False)
summary_df.to_csv(SUMMARY_PATH, index=False)

print("\nOUTPUT FILES SAVED")
print("-" * 75)

print("Combined dataset:", OUTPUT_PATH)
print("Summary report:", SUMMARY_PATH)


# ============================================================
# 12. DISPLAY FINAL RESULTS
# ============================================================

print("\nCOMBINED MODEL SUMMARY")
print("=" * 75)

print(
    summary_df.to_string(
        index=False,
        formatters={
            "average_fraud_score": "{:.6f}".format,
            "average_anomaly_score": "{:.6f}".format,
            "actual_fraud_rate": "{:.4%}".format
        }
    )
)

print("\nFINAL VALIDATION CHECKS")
print("=" * 75)

print("Total transactions:", len(combined_df))
print("Actual fraud:", int(combined_df["actual_fraud"].sum()))
print("XGBoost flagged:", int(combined_df["xgb_predicted_fraud"].sum()))
print("Anomalies flagged:", int(combined_df["anomaly_flag"].sum()))

print("\nCOMBINED RISK AND ANOMALY INTEGRATION COMPLETED")
