
import pandas as pd
import numpy as np

RAW_PATH = "data/processed/transactions_validation.csv"
RISK_PATH = "outputs/reports/fraud_risk_scored_validation.csv"
COMBINED_PATH = "outputs/reports/combined_risk_anomaly_validation.csv"

raw_df = pd.read_csv(RAW_PATH)
risk_df = pd.read_csv(RISK_PATH)
combined_df = pd.read_csv(COMBINED_PATH)

print("\nORIGINAL VALIDATION DATA")
print("=" * 75)

print("Shape:", raw_df.shape)
print("Columns:")
print(raw_df.columns.tolist())

print("\nFirst 3 original transactions:")
print(raw_df.head(3).to_string(index=False))

print("\nNUMERIC FEATURE VALUES")
print("-" * 75)

numeric_columns = [
    "amount",
    "customer_previous_avg_amount",
    "customer_previous_max_amount",
    "merchant_previous_avg_amount",
    "customer_merchant_previous_avg_amount",
    "amount_vs_customer_previous_avg",
    "amount_vs_merchant_previous_avg"
]

available_columns = [
    col for col in numeric_columns if col in raw_df.columns
]

print(raw_df[available_columns].head(5).to_string(index=False))

print("\nALIGNMENT VALIDATION")
print("-" * 75)

print("Raw validation rows:", len(raw_df))
print("Risk report rows:", len(risk_df))
print("Combined report rows:", len(combined_df))

if len(raw_df) != len(risk_df):
    raise ValueError("Raw and risk report row counts do not match.")

if len(raw_df) != len(combined_df):
    raise ValueError("Raw and combined report row counts do not match.")

if "fraud" not in raw_df.columns:
    raise ValueError("Original validation data has no fraud column.")

if not np.array_equal(
    raw_df["fraud"].to_numpy(),
    risk_df["actual_fraud"].to_numpy()
):
    raise ValueError("Raw and risk report labels do not match.")

if not np.array_equal(
    raw_df["fraud"].to_numpy(),
    combined_df["actual_fraud"].to_numpy()
):
    raise ValueError("Raw and combined report labels do not match.")

print("Row counts: PASSED")
print("Fraud labels: PASSED")

print("\nRAW VALIDATION INSPECTION COMPLETED")
