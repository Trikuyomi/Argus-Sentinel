
import pandas as pd

REPORT_PATH = "outputs/reports/combined_risk_anomaly_validation.csv"
DATA_PATH = "data/processed/transactions_validation.csv"

report = pd.read_csv(REPORT_PATH)
transactions = pd.read_csv(DATA_PATH)

if len(report) != len(transactions):
    raise ValueError("Report and transaction row counts do not match.")

# Reconstruct the combined validation results.
combined = pd.concat(
    [
        transactions.reset_index(drop=True),
        report.reset_index(drop=True)
    ],
    axis=1
)

# Select transactions flagged by Isolation Forest but not XGBoost.
anomaly_only = combined[
    (combined["anomaly_flag"] == 1) &
    (combined["xgb_predicted_fraud"] == 0)
].copy()

if anomaly_only.empty:
    raise ValueError("No anomaly-only candidates found.")

# Select the strongest anomaly.
candidate = anomaly_only.sort_values(
    "anomaly_score",
    ascending=False
).iloc[0]

historical_features = [
    "customer_previous_txn_count",
    "customer_previous_avg_amount",
    "customer_previous_max_amount",
    "merchant_previous_txn_count",
    "merchant_previous_avg_amount",
    "customer_merchant_previous_txn_count",
    "customer_merchant_previous_avg_amount",
    "amount_vs_customer_previous_avg",
    "amount_vs_merchant_previous_avg"
]

print("\nSELECTED ANOMALY-ONLY CANDIDATE")
print("=" * 70)

print("Step:", candidate["step"])
print("Customer:", candidate["customer"])
print("Merchant:", candidate["merchant"])
print("Amount:", candidate["amount"])
print("Age:", candidate["age"])
print("Gender:", candidate["gender"])
print("Category:", candidate["category"])

print("\nHISTORICAL FEATURES")
print("-" * 70)

for feature in historical_features:
    print(f"{feature}: {candidate[feature]}")

print("\nMODEL RESULTS")
print("-" * 70)

print("Actual fraud:", candidate["fraud"])
print("Fraud probability:", candidate["fraud_probability"])
print("XGBoost threshold: 0.456")
print("XGBoost prediction:", candidate["xgb_predicted_fraud"])
print("Anomaly score:", candidate["anomaly_score"])
print("Anomaly threshold:", candidate["anomaly_threshold"])
print("Anomaly prediction:", candidate["anomaly_flag"])
print("Combined signal:", candidate["combined_signal"])

# Save the selected candidate for subsequent inspection.
candidate.to_frame().T.to_csv(
    "outputs/reports/selected_anomaly_only_candidate.csv",
    index=False
)

print("\nSaved selected candidate successfully.")
