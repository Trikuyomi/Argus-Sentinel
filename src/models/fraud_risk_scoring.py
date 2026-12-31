
import pandas as pd
import numpy as np

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = (
    "outputs/reports/"
    "xgboost_default_validation_predictions.csv"
)

OUTPUT_PATH = (
    "outputs/reports/"
    "fraud_risk_scored_validation.csv"
)

SUMMARY_PATH = (
    "outputs/reports/"
    "fraud_risk_level_summary.csv"
)

FRAUD_THRESHOLD = 0.456

# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLOADING VALIDATION PREDICTIONS")
print("=" * 70)

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "actual_fraud",
    "fraud_probability"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Required columns are missing.")

df["actual_fraud"] = df["actual_fraud"].astype(int)

scores = df["fraud_probability"].to_numpy()

if not np.isfinite(scores).all():
    raise ValueError("Invalid or non-finite fraud scores.")

if not np.all((scores >= 0) & (scores <= 1)):
    raise ValueError("Fraud scores must be between 0 and 1.")

print("Transactions loaded:", f"{len(df):,}")

# ============================================================
# 3. CALCULATE FRAUD PREDICTIONS
# ============================================================

df["predicted_fraud"] = (
    df["fraud_probability"] >= FRAUD_THRESHOLD
).astype(int)

df["classification_threshold"] = FRAUD_THRESHOLD

# ============================================================
# 4. ASSIGN RISK LEVELS
# ============================================================

conditions = [
    df["fraud_probability"] < 0.01,

    (df["fraud_probability"] >= 0.01) &
    (df["fraud_probability"] < 0.10),

    (df["fraud_probability"] >= 0.10) &
    (df["fraud_probability"] < FRAUD_THRESHOLD),

    df["fraud_probability"] >= FRAUD_THRESHOLD
]

risk_levels = [
    "Low",
    "Medium",
    "High",
    "Critical"
]

df["risk_level"] = np.select(
    conditions,
    risk_levels,
    default="Unknown"
)

# ============================================================
# 5. VALIDATE RISK ASSIGNMENT
# ============================================================

if (df["risk_level"] == "Unknown").any():
    raise ValueError("Some transactions have no risk level.")

if df["risk_level"].isna().any():
    raise ValueError("Missing risk levels detected.")

if not np.array_equal(
    df["predicted_fraud"].to_numpy(),
    (df["risk_level"] == "Critical").astype(int).to_numpy()
):
    raise ValueError(
        "Risk levels and fraud classifications are inconsistent."
    )

print("\nRISK ASSIGNMENT VALIDATED")

# ============================================================
# 6. GENERATE RISK SUMMARY
# ============================================================

summary = (
    df.groupby("risk_level", observed=False)
    .agg(
        total_transactions=("actual_fraud", "size"),
        actual_fraud=("actual_fraud", "sum"),
        predicted_fraud=("predicted_fraud", "sum"),
        average_fraud_score=("fraud_probability", "mean")
    )
    .reindex(risk_levels)
)

summary["legitimate_transactions"] = (
    summary["total_transactions"] - summary["actual_fraud"]
)

summary["fraud_rate_percent"] = (
    summary["actual_fraud"] /
    summary["total_transactions"] * 100
)

summary["transaction_share_percent"] = (
    summary["total_transactions"] / len(df) * 100
)

summary = summary.reset_index(names="risk_level")

# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\nFRAUD RISK LEVEL SUMMARY")
print("=" * 90)

print(
    summary.to_string(
        index=False,
        formatters={
            "average_fraud_score": "{:.6f}".format,
            "fraud_rate_percent": "{:.4f}%".format,
            "transaction_share_percent": "{:.4f}%".format
        }
    )
)

# ============================================================
# 8. SAVE REPORTS
# ============================================================

df.to_csv(OUTPUT_PATH, index=False)
summary.to_csv(SUMMARY_PATH, index=False)

print("\nFILES SAVED")
print("Transaction report:", OUTPUT_PATH)
print("Risk summary:", SUMMARY_PATH)

print("\nFRAUD RISK SCORING COMPLETED SUCCESSFULLY")
