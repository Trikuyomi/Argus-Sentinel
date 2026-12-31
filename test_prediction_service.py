
import numpy as np
import pandas as pd

from backend.services.prediction_service import (
    predict_from_features
)


# ============================================================
# 1. LOAD VALIDATION DATA
# ============================================================

raw = pd.read_csv(
    "data/processed/transactions_validation.csv"
)

xgb_saved = pd.read_csv(
    "outputs/reports/xgboost_default_validation_predictions.csv"
)

if_saved = pd.read_csv(
    "outputs/reports/isolation_forest_validation_predictions.csv"
)


# ============================================================
# 2. SELECT VALIDATION TRANSACTION
# ============================================================

row_index = 79870

feature_columns = [
    "step",
    "amount",
    "customer_previous_txn_count",
    "customer_previous_avg_amount",
    "customer_previous_max_amount",
    "merchant_previous_txn_count",
    "merchant_previous_avg_amount",
    "customer_merchant_previous_txn_count",
    "customer_merchant_previous_avg_amount",
    "amount_vs_customer_previous_avg",
    "amount_vs_merchant_previous_avg",
    "age",
    "gender",
    "category"
]

row = raw.iloc[row_index]

feature_data = {
    column: row[column]
    for column in feature_columns
}


# ============================================================
# 3. RUN PREDICTION SERVICE
# ============================================================

print("\nRUNNING PREDICTION SERVICE")
print("=" * 65)

result = predict_from_features(feature_data)

for key, value in result.items():
    print(f"{key}: {value}")


# ============================================================
# 4. LOAD ORIGINAL VALIDATION SCORES
# ============================================================

expected_fraud_score = float(
    xgb_saved.iloc[row_index]["fraud_probability"]
)

expected_anomaly_score = float(
    if_saved.iloc[row_index]["anomaly_score"]
)


# ============================================================
# 5. COMPARE PREDICTIONS
# ============================================================

print("\nCOMPARING WITH ORIGINAL VALIDATION RESULTS")
print("-" * 65)

print(
    "New XGBoost score:",
    result["fraud_probability"]
)

print(
    "Saved XGBoost score:",
    expected_fraud_score
)

print(
    "New Isolation Forest score:",
    result["anomaly_score"]
)

print(
    "Saved Isolation Forest score:",
    expected_anomaly_score
)


xgb_match = np.isclose(
    result["fraud_probability"],
    expected_fraud_score,
    atol=1e-5
)

if_match = np.isclose(
    result["anomaly_score"],
    expected_anomaly_score,
    atol=1e-5
)


# ============================================================
# 6. FINAL VALIDATION
# ============================================================

print("\nFINAL VALIDATION")
print("-" * 65)

print("XGBoost score match:", xgb_match)
print("Isolation Forest score match:", if_match)

if not xgb_match or not if_match:
    raise AssertionError(
        "New inference results do not match "
        "the original validation results."
    )

print("\nMODEL INFERENCE VALIDATION PASSED")
