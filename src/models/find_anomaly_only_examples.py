
import pandas as pd

REPORT_PATH = "outputs/reports/combined_risk_anomaly_validation.csv"
DATA_PATH = "data/processed/transactions_validation.csv"

report = pd.read_csv(REPORT_PATH)
transactions = pd.read_csv(DATA_PATH)

print("\nVALIDATING ROW ALIGNMENT")
print("=" * 65)

if len(report) != len(transactions):
    raise ValueError("Row counts do not match. Cannot safely map predictions.")

print("Report rows:", len(report))
print("Transaction rows:", len(transactions))

# Map each prediction to its original transaction by row position.
combined = pd.concat(
    [
        transactions.reset_index(drop=True),
        report.reset_index(drop=True)
    ],
    axis=1
)

# Find anomaly-only transactions.
candidates = combined[
    (combined["xgb_predicted_fraud"] == 0) &
    (combined["anomaly_flag"] == 1)
].copy()

print("\nTOTAL ANOMALY-ONLY CANDIDATES:", len(candidates))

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

# Prefer transactions whose historical features are all zero.
zero_history = candidates[
    (candidates[historical_features] == 0).all(axis=1)
].copy()

print("Candidates with all historical features zero:", len(zero_history))

if len(zero_history) > 0:
    selected = zero_history.sort_values(
        "anomaly_score",
        ascending=False
    ).head(5)

    print("\nBEST ZERO-HISTORY CANDIDATES")
    print("=" * 65)

    display_columns = [
        "step",
        "customer",
        "merchant",
        "amount",
        "age",
        "gender",
        "category",
        "fraud_probability",
        "anomaly_score",
        "anomaly_threshold",
        "xgb_predicted_fraud",
        "anomaly_flag"
    ]

    print(selected[display_columns].to_string(index=False))

    selected.to_csv(
        "outputs/reports/anomaly_only_zero_history_candidates.csv",
        index=False
    )

    print("\nSaved: anomaly_only_zero_history_candidates.csv")

else:
    print("\nNo anomaly-only candidate has all nine historical features zero.")
    print("Showing the five strongest anomaly-only candidates instead.")

    selected = candidates.sort_values(
        "anomaly_score",
        ascending=False
    ).head(5)

    print(
        selected[
            [
                "step",
                "customer",
                "merchant",
                "amount",
                "fraud_probability",
                "anomaly_score",
                "anomaly_flag"
            ]
        ].to_string(index=False)
    )
