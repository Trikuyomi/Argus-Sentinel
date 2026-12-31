
import pandas as pd
import numpy as np

DATA_PATH = "data/processed/transactions_cleaned.csv"
CANDIDATE_PATH = "outputs/reports/selected_anomaly_only_candidate.csv"
OUTPUT_PATH = "outputs/reports/anomaly_candidate_historical_context.csv"

CUSTOMER_ID = "C375144053"
MERCHANT_ID = "M1535107174"
CURRENT_STEP = 125

df = pd.read_csv(DATA_PATH)
candidate = pd.read_csv(CANDIDATE_PATH).iloc[0]

# Only transactions strictly before the candidate's step.
previous = df[df["step"] < CURRENT_STEP].copy()

customer_history = previous[
    previous["customer"] == CUSTOMER_ID
].copy()

merchant_history = previous[
    previous["merchant"] == MERCHANT_ID
].copy()

pair_history = previous[
    (previous["customer"] == CUSTOMER_ID) &
    (previous["merchant"] == MERCHANT_ID)
].copy()

print("\nHISTORICAL DATA RECONSTRUCTION")
print("=" * 70)

print("Customer history:", len(customer_history))
print("Merchant history:", len(merchant_history))
print("Customer-merchant history:", len(pair_history))

# Validate expected counts.
assert len(customer_history) == 45
assert len(merchant_history) == 1530
assert len(pair_history) == 1

# Calculate the historical features independently.
checks = {
    "customer_previous_txn_count": len(customer_history),
    "customer_previous_avg_amount": customer_history["amount"].mean(),
    "customer_previous_max_amount": customer_history["amount"].max(),
    "merchant_previous_txn_count": len(merchant_history),
    "merchant_previous_avg_amount": merchant_history["amount"].mean(),
    "customer_merchant_previous_txn_count": len(pair_history),
    "customer_merchant_previous_avg_amount": pair_history["amount"].mean(),
}

checks["amount_vs_customer_previous_avg"] = (
    candidate["amount"] / checks["customer_previous_avg_amount"]
)

checks["amount_vs_merchant_previous_avg"] = (
    candidate["amount"] / checks["merchant_previous_avg_amount"]
)

print("\nHISTORICAL FEATURE COMPARISON")
print("-" * 70)

for feature, calculated_value in checks.items():
    expected_value = candidate[feature]

    print(
        f"{feature}: "
        f"calculated={calculated_value:.12f}, "
        f"expected={expected_value:.12f}"
    )

    assert np.isclose(
        calculated_value,
        expected_value,
        rtol=1e-8,
        atol=1e-8
    ), f"Historical feature mismatch: {feature}"

# Preserve original row indices to remove overlap correctly.
customer_history = customer_history.assign(
    source_row_id=customer_history.index
)

merchant_history = merchant_history.assign(
    source_row_id=merchant_history.index
)

context = pd.concat(
    [customer_history, merchant_history],
    ignore_index=True
).drop_duplicates(subset="source_row_id")

# Every selected row must be strictly historical.
assert (context["step"] < CURRENT_STEP).all()

# Create unique temporary transaction identifiers.
context = context.reset_index(drop=True)

context["transaction_id"] = [
    f"ANOMALY_CTX_{i:06d}"
    for i in range(len(context))
]

# Keep only fields required by the API's historical feature service.
context_output = context[
    [
        "transaction_id",
        "customer",
        "merchant",
        "step",
        "amount",
        "age",
        "gender",
        "category"
    ]
].rename(
    columns={
        "customer": "customer_id",
        "merchant": "merchant_id"
    }
)

context_output.to_csv(OUTPUT_PATH, index=False)

print("\nCONTEXT DATASET")
print("-" * 70)
print("Unique historical transactions:", len(context_output))
print("Expected unique transactions:", 1574)
print("Earliest step:", context_output["step"].min())
print("Latest step:", context_output["step"].max())
print("Output:", OUTPUT_PATH)

assert len(context_output) == 1574

print("\nHISTORICAL RECONSTRUCTION PASSED")
