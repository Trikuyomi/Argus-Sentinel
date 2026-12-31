
import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "models/xgboost_default.joblib"

X_VALIDATION_PATH = (
    "data/processed/X_validation_processed.npz"
)

FEATURE_NAMES_PATH = (
    "data/processed/processed_feature_names.csv"
)

RISK_DATA_PATH = (
    "outputs/reports/fraud_risk_scored_validation.csv"
)

OUTPUT_DIR = "outputs/figures/shap"
REPORT_DIR = "outputs/reports"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD MODEL AND DATA
# ============================================================

print("\nLOADING MODEL AND VALIDATION DATA")
print("=" * 75)

model = joblib.load(MODEL_PATH)

X_validation = load_npz(X_VALIDATION_PATH)

feature_names = pd.read_csv(
    FEATURE_NAMES_PATH
)["feature_name"].tolist()

risk_df = pd.read_csv(RISK_DATA_PATH)

if X_validation.shape[0] != len(risk_df):
    raise ValueError("Validation row alignment mismatch.")

if X_validation.shape[1] != len(feature_names):
    raise ValueError("Feature count mismatch.")

if not np.array_equal(
    risk_df.index.to_numpy(),
    np.arange(X_validation.shape[0])
):
    raise ValueError("Unexpected validation row indexing.")

print("Validation transactions:", len(risk_df))
print("Model features:", len(feature_names))

# ============================================================
# 3. SELECT REPRESENTATIVE TRANSACTIONS
# ============================================================

print("\nSELECTING REPRESENTATIVE TRANSACTIONS")
print("=" * 75)

# Select a median-score fraudulent transaction from Critical.
critical_fraud = risk_df[
    (risk_df["risk_level"] == "Critical") &
    (risk_df["actual_fraud"] == 1)
].sort_values("fraud_probability")

# Select a median-score legitimate transaction from Low.
low_legitimate = risk_df[
    (risk_df["risk_level"] == "Low") &
    (risk_df["actual_fraud"] == 0)
].sort_values("fraud_probability")

if critical_fraud.empty or low_legitimate.empty:
    raise ValueError("Required representative transactions unavailable.")

critical_index = critical_fraud.index[
    len(critical_fraud) // 2
]

low_index = low_legitimate.index[
    len(low_legitimate) // 2
]

selected_cases = {
    "critical_fraud": critical_index,
    "low_legitimate": low_index
}

for case_name, index in selected_cases.items():
    row = risk_df.loc[index]

    print(f"\n{case_name.upper()}")
    print("Validation row:", index)
    print("Actual fraud:", row["actual_fraud"])
    print("Fraud score:", row["fraud_probability"])
    print("Risk level:", row["risk_level"])

# ============================================================
# 4. EXTRACT TRANSACTIONS
# ============================================================

selected_indices = list(selected_cases.values())

X_selected = X_validation[
    selected_indices
].toarray()

X_selected_df = pd.DataFrame(
    X_selected,
    columns=feature_names
)

# ============================================================
# 5. INITIALISE SHAP EXPLAINER
# ============================================================

print("\nINITIALISING SHAP EXPLAINER")
print("=" * 75)

explainer = shap.TreeExplainer(model)

# Calculate SHAP values for both transactions.
shap_values = explainer.shap_values(X_selected_df)

if isinstance(shap_values, list):
    shap_values = shap_values[-1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, -1]

if shap_values.shape != X_selected_df.shape:
    raise ValueError("Unexpected local SHAP value dimensions.")

base_value = np.asarray(
    explainer.expected_value
).reshape(-1)[-1]

# ============================================================
# 6. GENERATE WATERFALL PLOTS AND REPORTS
# ============================================================

print("\nGENERATING LOCAL SHAP EXPLANATIONS")
print("=" * 75)

local_reports = []

for position, (case_name, index) in enumerate(
    selected_cases.items()
):

    row = risk_df.loc[index]

    case_shap = shap_values[position]

    explanation = shap.Explanation(
        values=case_shap,
        base_values=base_value,
        data=X_selected_df.iloc[position].values,
        feature_names=feature_names
    )

    # Generate waterfall plot.
    plt.figure(figsize=(12, 9))

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(
        f"SHAP Explanation - {case_name.replace('_', ' ').title()}",
        fontsize=14
    )

    plt.tight_layout()

    plot_path = (
        f"{OUTPUT_DIR}/shap_waterfall_{case_name}.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Store individual feature contributions.
    for feature, value, shap_value in zip(
        feature_names,
        X_selected_df.iloc[position].values,
        case_shap
    ):
        local_reports.append({
            "case": case_name,
            "validation_row": index,
            "actual_fraud": row["actual_fraud"],
            "fraud_probability": row["fraud_probability"],
            "risk_level": row["risk_level"],
            "feature_name": feature,
            "feature_value": value,
            "shap_value": shap_value
        })

    print(f"\n{case_name.upper()}")
    print("Waterfall plot:", plot_path)

    contributions = pd.DataFrame({
        "feature_name": feature_names,
        "feature_value": X_selected_df.iloc[position].values,
        "shap_value": case_shap
    })

    contributions["absolute_shap"] = (
        contributions["shap_value"].abs()
    )

    contributions = contributions.sort_values(
        "absolute_shap",
        ascending=False
    )

    print("\nTOP 10 FEATURE CONTRIBUTIONS")
    print(
        contributions.head(10).to_string(index=False)
    )

# ============================================================
# 7. SAVE LOCAL EXPLANATION REPORT
# ============================================================

local_df = pd.DataFrame(local_reports)

output_path = (
    f"{REPORT_DIR}/shap_local_explanations.csv"
)

local_df.to_csv(
    output_path,
    index=False
)

print("\nLOCAL EXPLANATION REPORT SAVED")
print(output_path)

print("\nLOCAL SHAP EXPLAINABILITY COMPLETED SUCCESSFULLY")
