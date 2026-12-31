
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from scipy.sparse import load_npz


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_default.joblib"

VALIDATION_MATRIX_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "X_validation_processed.npz"
)

RAW_VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "transactions_validation.csv"
)

FEATURE_NAMES_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "processed_feature_names.csv"
)

RISK_REPORT_PATH = (
    PROJECT_ROOT / "outputs" / "reports" /
    "fraud_risk_scored_validation.csv"
)

COMBINED_REPORT_PATH = (
    PROJECT_ROOT / "outputs" / "reports" /
    "combined_risk_anomaly_validation.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"

FULL_REPORT_PATH = (
    OUTPUT_DIR / "shap_business_explanations.csv"
)

TOP10_REPORT_PATH = (
    OUTPUT_DIR / "shap_business_explanations_top10.csv"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

CATEGORICAL_COLUMNS = [
    "age",
    "gender",
    "category"
]


# ============================================================
# 2. LOAD INPUT DATA
# ============================================================

print("\nLOADING EXPLANATION DATA")
print("=" * 75)

required_paths = [
    MODEL_PATH,
    VALIDATION_MATRIX_PATH,
    RAW_VALIDATION_PATH,
    FEATURE_NAMES_PATH,
    RISK_REPORT_PATH,
    COMBINED_REPORT_PATH
]

for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

model = joblib.load(MODEL_PATH)

X_validation = load_npz(
    VALIDATION_MATRIX_PATH
)

raw_validation = pd.read_csv(
    RAW_VALIDATION_PATH
)

feature_names_df = pd.read_csv(
    FEATURE_NAMES_PATH
)

risk_report = pd.read_csv(
    RISK_REPORT_PATH
)

combined_report = pd.read_csv(
    COMBINED_REPORT_PATH
)

if "feature_name" not in feature_names_df.columns:
    raise ValueError(
        "Feature names CSV must contain 'feature_name'."
    )

feature_names = (
    feature_names_df["feature_name"]
    .astype(str)
    .tolist()
)

print(
    f"Validation matrix: {X_validation.shape}"
)

print(
    f"Raw validation data: {raw_validation.shape}"
)

print(
    f"Feature names: {len(feature_names)}"
)


# ============================================================
# 3. VALIDATE DATA ALIGNMENT
# ============================================================

print("\nVALIDATING DATA ALIGNMENT")
print("-" * 75)

n_rows = X_validation.shape[0]

if len(raw_validation) != n_rows:
    raise ValueError(
        "Raw validation rows do not match validation matrix."
    )

if len(risk_report) != n_rows:
    raise ValueError(
        "Risk report rows do not match validation matrix."
    )

if len(combined_report) != n_rows:
    raise ValueError(
        "Combined report rows do not match validation matrix."
    )

if X_validation.shape[1] != len(feature_names):
    raise ValueError(
        "Feature matrix columns do not match feature names."
    )

if "fraud" not in raw_validation.columns:
    raise ValueError(
        "Raw validation data does not contain fraud labels."
    )

if "actual_fraud" not in risk_report.columns:
    raise ValueError(
        "Risk report does not contain actual_fraud."
    )

if "actual_fraud" not in combined_report.columns:
    raise ValueError(
        "Combined report does not contain actual_fraud."
    )

if not np.array_equal(
    raw_validation["fraud"].to_numpy(),
    risk_report["actual_fraud"].to_numpy()
):
    raise ValueError(
        "Raw validation labels do not match risk report."
    )

if not np.array_equal(
    raw_validation["fraud"].to_numpy(),
    combined_report["actual_fraud"].to_numpy()
):
    raise ValueError(
        "Raw validation labels do not match combined report."
    )

print("Row alignment: PASSED")
print("Feature alignment: PASSED")
print("Label alignment: PASSED")


# ============================================================
# 4. SELECT REPRESENTATIVE TRANSACTIONS
# ============================================================

print("\nSELECTING REPRESENTATIVE TRANSACTIONS")
print("-" * 75)

if "risk_level" not in risk_report.columns:
    raise ValueError(
        "Risk report does not contain risk_level."
    )

if "fraud_probability" not in risk_report.columns:
    raise ValueError(
        "Risk report does not contain fraud_probability."
    )

# Critical fraudulent transaction.
critical_candidates = risk_report[
    (risk_report["risk_level"] == "Critical")
    & (risk_report["actual_fraud"] == 1)
]

if critical_candidates.empty:
    raise ValueError(
        "No critical fraudulent transaction found."
    )

critical_candidates = critical_candidates.sort_values(
    "fraud_probability"
)

critical_row = int(
    critical_candidates.index[
        len(critical_candidates) // 2
    ]
)

# Low-risk legitimate transaction.
low_candidates = risk_report[
    (risk_report["risk_level"] == "Low")
    & (risk_report["actual_fraud"] == 0)
]

if low_candidates.empty:
    raise ValueError(
        "No low-risk legitimate transaction found."
    )

low_candidates = low_candidates.sort_values(
    "fraud_probability"
)

low_row = int(
    low_candidates.index[
        len(low_candidates) // 2
    ]
)

selected_cases = [
    {
        "case": "Critical fraud",
        "row_index": critical_row
    },
    {
        "case": "Low legitimate",
        "row_index": low_row
    }
]

for case in selected_cases:
    row_index = case["row_index"]

    score = risk_report.loc[
        row_index,
        "fraud_probability"
    ]

    print(
        f'{case["case"]} | Row: {row_index} | '
        f"Fraud score: {score:.6f}"
    )


# ============================================================
# 5. CALCULATE SHAP VALUES
# ============================================================

print("\nCALCULATING SHAP VALUES")
print("-" * 75)

selected_indices = [
    case["row_index"]
    for case in selected_cases
]

X_selected_sparse = X_validation[
    selected_indices
]

X_selected_dense = X_selected_sparse.toarray()

X_selected_df = pd.DataFrame(
    X_selected_dense,
    columns=feature_names
)

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(
    X_selected_df
)

# Handle binary-class output formats.
if isinstance(shap_values, list):
    shap_values = shap_values[-1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, -1]

if shap_values.shape != X_selected_df.shape:
    raise ValueError(
        f"Unexpected SHAP shape: {shap_values.shape}"
    )

if not np.isfinite(shap_values).all():
    raise ValueError(
        "SHAP calculations contain non-finite values."
    )

print(
    f"SHAP matrix shape: {shap_values.shape}"
)

print("SHAP calculations completed.")


# ============================================================
# 6. MAP TRANSFORMED FEATURES TO ORIGINAL FEATURES
# ============================================================

print("\nMAPPING TRANSFORMED FEATURES")
print("-" * 75)


def map_feature_name(model_feature_name):
    """
    Maps a transformed feature name to its original
    dataset column and, for categorical features,
    the corresponding one-hot encoded category.

    Examples:

    numeric__amount
        -> amount, numeric, None

    categorical__category_es_travel
        -> category, categorical, es_travel

    categorical__age_0
        -> age, categorical, 0
    """

    if model_feature_name.startswith("numeric__"):

        original_name = model_feature_name.replace(
            "numeric__",
            "",
            1
        )

        return (
            original_name,
            "numeric",
            None
        )

    if model_feature_name.startswith("categorical__"):

        encoded_name = model_feature_name.replace(
            "categorical__",
            "",
            1
        )

        # Match the longest original column prefix.
        matching_columns = sorted(
            CATEGORICAL_COLUMNS,
            key=len,
            reverse=True
        )

        for column in matching_columns:

            prefix = column + "_"

            if encoded_name.startswith(prefix):

                encoded_category = encoded_name[
                    len(prefix):
                ]

                return (
                    column,
                    "categorical",
                    encoded_category
                )

        raise ValueError(
            f"Cannot map categorical feature: "
            f"{model_feature_name}"
        )

    raise ValueError(
        f"Unknown transformed feature: "
        f"{model_feature_name}"
    )


feature_mapping = {}

for feature_name in feature_names:

    feature_mapping[feature_name] = (
        map_feature_name(feature_name)
    )

if len(feature_mapping) != len(feature_names):
    raise ValueError(
        "Some transformed features were not mapped."
    )

print(
    f"All {len(feature_mapping)} model features mapped successfully."
)


# ============================================================
# 7. BUILD BUSINESS EXPLANATIONS
# ============================================================

print("\nBUILDING BUSINESS EXPLANATIONS")
print("-" * 75)

explanation_rows = []


def get_impact_direction(shap_value):

    if shap_value > 0:
        return "Increases fraud risk"

    if shap_value < 0:
        return "Decreases fraud risk"

    return "No material contribution"


for case_position, case in enumerate(selected_cases):

    row_index = case["row_index"]

    raw_row = raw_validation.iloc[row_index]

    risk_row = risk_report.iloc[row_index]

    combined_row = combined_report.iloc[row_index]

    shap_row = shap_values[case_position]

    transformed_row = X_selected_dense[
        case_position
    ]

    for feature_position, model_feature in enumerate(
        feature_names
    ):

        original_feature, feature_type, encoded_category = (
            feature_mapping[model_feature]
        )

        shap_contribution = float(
            shap_row[feature_position]
        )

        transformed_value = float(
            transformed_row[feature_position]
        )

        if original_feature not in raw_validation.columns:
            raise ValueError(
                f"Original feature missing from raw data: "
                f"{original_feature}"
            )

        original_value = raw_row[
            original_feature
        ]

        if feature_type == "numeric":

            encoded_feature_value = np.nan

            display_value = str(
                original_value
            )

        else:

            encoded_feature_value = int(
                round(transformed_value)
            )

            if encoded_feature_value not in (0, 1):
                raise ValueError(
                    f"Invalid one-hot value for "
                    f"{model_feature}: "
                    f"{encoded_feature_value}"
                )

            display_value = (
                f"Actual value: {original_value}; "
                f"indicator {original_feature}_"
                f"{encoded_category}: "
                f"{encoded_feature_value}"
            )

        explanation_rows.append({

            "case": case["case"],

            "row_index": row_index,

            "actual_fraud": int(
                raw_row["fraud"]
            ),

            "fraud_probability": float(
                risk_row["fraud_probability"]
            ),

            "risk_level": risk_row["risk_level"],

            "combined_signal": combined_row[
                "combined_signal"
            ],

            "model_feature": model_feature,

            "feature_type": feature_type,

            "original_feature": original_feature,

            "original_feature_value": original_value,

            "encoded_category": encoded_category,

            "encoded_feature_value": encoded_feature_value,

            "transformed_feature_value": transformed_value,

            "display_value": display_value,

            "shap_contribution": shap_contribution,

            "absolute_shap_contribution": abs(
                shap_contribution
            ),

            "impact_direction": get_impact_direction(
                shap_contribution
            )

        })


# ============================================================
# 8. CREATE EXPLANATION DATAFRAMES
# ============================================================

print("\nCREATING EXPLANATION REPORTS")
print("-" * 75)

explanations_df = pd.DataFrame(
    explanation_rows
)

if explanations_df.empty:
    raise ValueError(
        "No explanation rows were generated."
    )

top10_df = (
    explanations_df
    .sort_values(
        ["case", "absolute_shap_contribution"],
        ascending=[True, False]
    )
    .groupby("case", group_keys=False)
    .head(10)
    .reset_index(drop=True)
)

print(
    f"Full explanation rows: {len(explanations_df)}"
)

print(
    f"Top-10 explanation rows: {len(top10_df)}"
)


# ============================================================
# 9. VALIDATE BUSINESS EXPLANATIONS
# ============================================================

print("\nVALIDATING BUSINESS EXPLANATIONS")
print("-" * 75)

# ------------------------------------------------------------
# 9.1 Validate row counts
# ------------------------------------------------------------

expected_full_rows = (
    len(selected_cases) * len(feature_names)
)

if len(explanations_df) != expected_full_rows:
    raise ValueError(
        "Unexpected number of explanation rows."
    )

expected_top10_rows = len(selected_cases) * 10

if len(top10_df) != expected_top10_rows:
    raise ValueError(
        "Unexpected number of top-10 explanation rows."
    )


# ------------------------------------------------------------
# 9.2 Validate mandatory fields
# ------------------------------------------------------------

required_columns = [
    "case",
    "row_index",
    "actual_fraud",
    "fraud_probability",
    "risk_level",
    "combined_signal",
    "model_feature",
    "feature_type",
    "original_feature",
    "original_feature_value",
    "transformed_feature_value",
    "display_value",
    "shap_contribution",
    "absolute_shap_contribution",
    "impact_direction"
]

missing_required_columns = [
    column
    for column in required_columns
    if column not in explanations_df.columns
]

if missing_required_columns:
    raise ValueError(
        "Missing required columns: "
        f"{missing_required_columns}"
    )

missing_counts = (
    explanations_df[required_columns]
    .isnull()
    .sum()
)

if missing_counts.any():

    print("\nMISSING VALUES IN REQUIRED FIELDS:")

    print(
        missing_counts[
            missing_counts > 0
        ]
    )

    raise ValueError(
        "Unexpected missing values in required explanation fields."
    )


# ------------------------------------------------------------
# 9.3 Validate categorical-specific fields
# ------------------------------------------------------------

categorical_report = explanations_df[
    explanations_df["feature_type"] == "categorical"
]

categorical_required = [
    "encoded_category",
    "encoded_feature_value"
]

if categorical_report[
    categorical_required
].isnull().any().any():

    print(
        "\nMISSING CATEGORICAL MAPPING VALUES:"
    )

    print(
        categorical_report[
            categorical_required
        ].isnull().sum()
    )

    raise ValueError(
        "Missing categorical encoding metadata."
    )


# ------------------------------------------------------------
# 9.4 Validate numeric-specific fields
# ------------------------------------------------------------

numeric_report = explanations_df[
    explanations_df["feature_type"] == "numeric"
]

if numeric_report["encoded_category"].notna().any():

    raise ValueError(
        "Numeric features unexpectedly contain "
        "encoded categories."
    )

if numeric_report["encoded_feature_value"].notna().any():

    raise ValueError(
        "Numeric features unexpectedly contain "
        "encoded values."
    )


# ------------------------------------------------------------
# 9.5 Validate one-hot encoded values
# ------------------------------------------------------------

encoded_values = categorical_report[
    "encoded_feature_value"
].to_numpy()

if not np.isin(
    encoded_values,
    [0, 1]
).all():

    raise ValueError(
        "Categorical encoded values must be 0 or 1."
    )


# ------------------------------------------------------------
# 9.6 Validate SHAP values
# ------------------------------------------------------------

shap_array = explanations_df[
    "shap_contribution"
].to_numpy(dtype=float)

if not np.isfinite(shap_array).all():

    raise ValueError(
        "Non-finite SHAP contributions found."
    )

absolute_shap_array = explanations_df[
    "absolute_shap_contribution"
].to_numpy(dtype=float)

if not np.allclose(
    np.abs(shap_array),
    absolute_shap_array
):

    raise ValueError(
        "Absolute SHAP contributions do not match."
    )


# ------------------------------------------------------------
# 9.7 Validate top-10 reports
# ------------------------------------------------------------

top10_counts = (
    top10_df
    .groupby("case")
    .size()
)

if not (top10_counts == 10).all():

    raise ValueError(
        "Each transaction must have exactly "
        "10 top SHAP features."
    )


# ------------------------------------------------------------
# 9.8 Validate selected transaction labels
# ------------------------------------------------------------

for case in selected_cases:

    row_index = case["row_index"]

    report_row = explanations_df[
        explanations_df["row_index"] == row_index
    ]

    if report_row.empty:
        raise ValueError(
            f"No explanation rows found for {case['case']}."
        )

    actual_label = int(
        report_row["actual_fraud"].iloc[0]
    )

    if case["case"] == "Critical fraud" and actual_label != 1:
        raise ValueError(
            "Critical fraud example has an incorrect label."
        )

    if case["case"] == "Low legitimate" and actual_label != 0:
        raise ValueError(
            "Low legitimate example has an incorrect label."
        )


print("Explanation row count: PASSED")
print("Required fields: COMPLETE")
print("Categorical metadata: COMPLETE")
print("Numeric metadata: PASSED")
print("One-hot encoding values: PASSED")
print("SHAP contribution validation: PASSED")
print("Top-10 validation: PASSED")
print("Transaction label validation: PASSED")


# ============================================================
# 10. SAVE FINAL REPORTS
# ============================================================

print("\nSAVING BUSINESS EXPLANATION REPORTS")
print("-" * 75)

explanations_df.to_csv(
    FULL_REPORT_PATH,
    index=False
)

top10_df.to_csv(
    TOP10_REPORT_PATH,
    index=False
)

print(
    f"Full report saved:\n{FULL_REPORT_PATH}"
)

print(
    f"\nTop-10 report saved:\n{TOP10_REPORT_PATH}"
)


# ============================================================
# 11. DISPLAY TOP EXPLANATIONS
# ============================================================

print("\nTOP SHAP EXPLANATIONS")
print("=" * 75)

for case in selected_cases:

    print(
        f"\n{case['case'].upper()}"
    )

    print("-" * 75)

    case_top10 = top10_df[
        top10_df["case"] == case["case"]
    ]

    for _, row in case_top10.iterrows():

        print(
            f"\nFeature: {row['model_feature']}"
        )

        print(
            f"Original feature: {row['original_feature']}"
        )

        print(
            f"Display value: {row['display_value']}"
        )

        print(
            f"SHAP contribution: "
            f"{row['shap_contribution']:.6f}"
        )

        print(
            f"Impact: {row['impact_direction']}"
        )


# ============================================================
# 12. FINAL STATUS
# ============================================================

print("\n" + "=" * 75)

print(
    "SHAP BUSINESS EXPLANATIONS COMPLETED SUCCESSFULLY"
)

print("=" * 75)

print(
    f"Total explanation rows: {len(explanations_df)}"
)

print(
    f"Total top-10 rows: {len(top10_df)}"
)

print(
    "\nGenerated files:"
)

print(
    "1. outputs/reports/shap_business_explanations.csv"
)

print(
    "2. outputs/reports/shap_business_explanations_top10.csv"
)
