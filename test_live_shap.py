import numpy as np

from backend.services.prediction_service import (
    load_models,
    predict_from_features,
    generate_shap_explanations,
    validate_feature_data,
    FEATURE_COLUMNS
)

from scipy.sparse import csr_matrix
import pandas as pd


# Same transaction used in the earlier live API test.
transaction = {
    "transaction_id": "SHAP_TEST_001",
    "customer_id": "C001",
    "merchant_id": "M001",
    "step": 147,
    "amount": 2697.17,
    "age": "2",
    "gender": "M",
    "category": "es_travel",

    # No historical transactions in the test database.
    "customer_previous_txn_count": 0,
    "customer_previous_avg_amount": 0,
    "customer_previous_max_amount": 0,
    "merchant_previous_txn_count": 0,
    "merchant_previous_avg_amount": 0,
    "customer_merchant_previous_txn_count": 0,
    "customer_merchant_previous_avg_amount": 0,
    "amount_vs_customer_previous_avg": 0,
    "amount_vs_merchant_previous_avg": 0
}


print("\nLIVE SHAP VALIDATION")
print("=" * 65)

# 1. Load models.
models = load_models()

# 2. Validate features.
validated = validate_feature_data(transaction)

# 3. Transform input.
input_df = pd.DataFrame(
    [validated],
    columns=FEATURE_COLUMNS
)

X = csr_matrix(
    models["preprocessor"].transform(input_df)
)

# 4. Calculate fraud probability.
probability = models["xgboost"].predict_proba(X)[0][
    list(models["xgboost"].classes_).index(1)
]

# 5. Calculate raw model output.
raw_output = models["xgboost"].get_booster().predict(
    __import__("xgboost").DMatrix(X),
    output_margin=True
)[0]

# 6. Calculate SHAP values.
shap_values = models["shap_explainer"].shap_values(X)

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[0, :, 0]
else:
    shap_values = shap_values[0]

base_value = float(
    np.asarray(models["shap_explainer"].expected_value).flatten()[0]
)

shap_sum = base_value + float(np.sum(shap_values))

# 7. Generate readable explanations.
explanations = generate_shap_explanations(
    transformed_input=X,
    feature_data=validated,
    models=models,
    top_n=5
)

# 8. Display results.
print(f"\nFraud probability: {probability:.8f}")
print(f"Raw model output:  {raw_output:.8f}")
print(f"SHAP reconstruction: {shap_sum:.8f}")
print(f"Additivity difference: {abs(raw_output - shap_sum):.8f}")

print("\nTOP SHAP EXPLANATIONS")
print("-" * 65)

for index, explanation in enumerate(explanations, start=1):
    print(f"{index}. {explanation}")

# 9. Validation.
assert len(explanations) > 0, "No SHAP explanations generated."

assert abs(raw_output - shap_sum) < 0.001, (
    "SHAP additivity validation failed."
)

print("\nLIVE SHAP VALIDATION PASSED")