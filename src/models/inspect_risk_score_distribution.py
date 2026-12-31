
import pandas as pd
import numpy as np

# ============================================================
# 1. LOAD VALIDATION PREDICTIONS
# ============================================================

file_path = (
    "outputs/reports/"
    "xgboost_default_validation_predictions.csv"
)

df = pd.read_csv(file_path)

required_columns = [
    "actual_fraud",
    "fraud_probability"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

df["actual_fraud"] = df["actual_fraud"].astype(int)
df["fraud_probability"] = pd.to_numeric(
    df["fraud_probability"],
    errors="raise"
)

if df["fraud_probability"].isna().any():
    raise ValueError("Fraud scores contain missing values.")

if not df["fraud_probability"].between(0, 1).all():
    raise ValueError("Fraud scores must be between 0 and 1.")

# Recalculate predictions using our selected threshold.
SELECTED_THRESHOLD = 0.456

df["predicted_fraud"] = (
    df["fraud_probability"] >= SELECTED_THRESHOLD
).astype(int)

print("\nXGBOOST FRAUD SCORE DISTRIBUTION")
print("=" * 75)

print(f"\nTotal transactions: {len(df):,}")
print(f"Actual fraud transactions: {df['actual_fraud'].sum():,}")
print(
    "Actual fraud rate: "
    f"{df['actual_fraud'].mean() * 100:.4f}%"
)

print(f"\nSelected classification threshold: {SELECTED_THRESHOLD}")
print(
    "Predicted fraud transactions: "
    f"{df['predicted_fraud'].sum():,}"
)

# ============================================================
# 2. SCORE DISTRIBUTION
# ============================================================

print("\n1. FRAUD SCORE STATISTICS")
print("-" * 75)

print(df["fraud_probability"].describe(
    percentiles=[
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
        0.995,
        0.999
    ]
).to_string())

# ============================================================
# 3. FRAUD SCORE QUANTILES
# ============================================================

print("\n2. IMPORTANT SCORE QUANTILES")
print("-" * 75)

quantiles = [
    0.50,
    0.75,
    0.90,
    0.95,
    0.975,
    0.99,
    0.995,
    0.999
]

for q in quantiles:
    value = df["fraud_probability"].quantile(q)

    print(
        f"{q * 100:6.2f}th percentile: "
        f"{value:.8f}"
    )

# ============================================================
# 4. FRAUD RATE ACROSS SCORE RANGES
# ============================================================

print("\n3. FRAUD RATE BY SCORE RANGE")
print("-" * 75)

bins = [
    0.0,
    0.01,
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.456,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
    0.99,
    1.000001
]

labels = [
    "0.00-0.01",
    "0.01-0.05",
    "0.05-0.10",
    "0.10-0.20",
    "0.20-0.30",
    "0.30-0.40",
    "0.40-0.456",
    "0.456-0.50",
    "0.50-0.60",
    "0.60-0.70",
    "0.70-0.80",
    "0.80-0.90",
    "0.90-0.95",
    "0.95-0.99",
    "0.99-1.00"
]

df["score_range"] = pd.cut(
    df["fraud_probability"],
    bins=bins,
    labels=labels,
    include_lowest=True,
    right=False
)

summary = (
    df.groupby("score_range", observed=False)
    .agg(
        transactions=("actual_fraud", "size"),
        actual_fraud=("actual_fraud", "sum"),
        fraud_rate=("actual_fraud", "mean"),
        average_score=("fraud_probability", "mean")
    )
    .reset_index()
)

summary["fraud_rate"] *= 100

print(summary.to_string(
    index=False,
    formatters={
        "fraud_rate": "{:.3f}%".format,
        "average_score": "{:.6f}".format
    }
))

# ============================================================
# 5. FRAUD VS LEGITIMATE SCORE QUANTILES
# ============================================================

print("\n4. SCORE DISTRIBUTION BY ACTUAL CLASS")
print("-" * 75)

class_summary = (
    df.groupby("actual_fraud")["fraud_probability"]
    .agg([
        "count",
        "mean",
        "median",
        "min",
        "max"
    ])
)

print(class_summary.to_string())

# ============================================================
# 6. SAVE REPORT
# ============================================================

output_path = (
    "outputs/reports/"
    "risk_score_distribution.csv"
)

summary.to_csv(output_path, index=False)

print("\nReport saved to:", output_path)
print("\nINSPECTION COMPLETED SUCCESSFULLY")
