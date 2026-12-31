
import joblib
import shap
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

# ============================================================
# 1. LOAD MODEL AND VALIDATION DATA
# ============================================================

print("\nVALIDATING SHAP EXPLANATIONS")
print("=" * 75)

model = joblib.load("models/xgboost_default.joblib")

X_validation = load_npz(
    "data/processed/X_validation_processed.npz"
)

risk_df = pd.read_csv(
    "outputs/reports/fraud_risk_scored_validation.csv"
)

# ============================================================
# 2. RECREATE THE SAME TWO TRANSACTIONS
# ============================================================

critical_fraud = risk_df[
    (risk_df["risk_level"] == "Critical") &
    (risk_df["actual_fraud"] == 1)
].sort_values("fraud_probability")

low_legitimate = risk_df[
    (risk_df["risk_level"] == "Low") &
    (risk_df["actual_fraud"] == 0)
].sort_values("fraud_probability")

selected_indices = [
    critical_fraud.index[len(critical_fraud) // 2],
    low_legitimate.index[len(low_legitimate) // 2]
]

X_selected = X_validation[
    selected_indices
].toarray()

# ============================================================
# 3. CALCULATE SHAP VALUES
# ============================================================

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_selected)

if isinstance(shap_values, list):
    shap_values = shap_values[-1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, -1]

base_value = np.asarray(
    explainer.expected_value
).reshape(-1)[-1]

# ============================================================
# 4. RECONSTRUCT RAW MODEL OUTPUT
# ============================================================

reconstructed_outputs = (
    base_value + shap_values.sum(axis=1)
)

actual_raw_outputs = model.predict(
    X_selected,
    output_margin=True
)

# ============================================================
# 5. COMPARE RESULTS
# ============================================================

results = []

case_names = [
    "Critical fraud",
    "Low legitimate"
]

for i, case_name in enumerate(case_names):

    reconstructed = reconstructed_outputs[i]
    actual = actual_raw_outputs[i]

    difference = abs(reconstructed - actual)

    results.append({
        "case": case_name,
        "base_value": base_value,
        "sum_shap_values": shap_values[i].sum(),
        "reconstructed_raw_output": reconstructed,
        "model_raw_output": actual,
        "absolute_difference": difference,
        "validation_passed": difference < 1e-4
    })

results_df = pd.DataFrame(results)

print("\nSHAP ADDITIVITY VALIDATION")
print("-" * 75)

print(results_df.to_string(index=False))

# ============================================================
# 6. VALIDATE
# ============================================================

if not results_df["validation_passed"].all():
    raise ValueError(
        "SHAP additivity validation failed."
    )

print("\nALL SHAP ADDITIVITY CHECKS PASSED")

# ============================================================
# 7. SAVE REPORT
# ============================================================

output_path = (
    "outputs/reports/"
    "shap_additivity_validation.csv"
)

results_df.to_csv(output_path, index=False)

print("\nValidation report saved:", output_path)

print("\nSHAP VALIDATION COMPLETED SUCCESSFULLY")
