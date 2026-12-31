
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from scipy.sparse import csr_matrix


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"

XGBOOST_MODEL_PATH = MODEL_DIR / "xgboost_default.joblib"
ISOLATION_FOREST_PATH = MODEL_DIR / "isolation_forest.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

FRAUD_THRESHOLD = 0.456
ANOMALY_THRESHOLD = 0.571824

MODEL_VERSION = "xgboost_default_v1"


FEATURE_COLUMNS = [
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


NUMERIC_FEATURES = [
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
    "amount_vs_merchant_previous_avg"
]


CATEGORICAL_FEATURES = [
    "age",
    "gender",
    "category"
]


# ============================================================
# 3. CUSTOM EXCEPTIONS
# ============================================================

class ModelNotReadyError(Exception):
    """Raised when required model artifacts are unavailable."""
    pass


class InvalidFeatureDataError(Exception):
    """Raised when model input features are invalid."""
    pass


# ============================================================
# 4. MODEL LOADING
# ============================================================

_models = None


def get_model_status():

    artifacts = {
        "xgboost": XGBOOST_MODEL_PATH,
        "isolation_forest": ISOLATION_FOREST_PATH,
        "preprocessor": PREPROCESSOR_PATH
    }

    status = {
        name: path.exists()
        for name, path in artifacts.items()
    }

    return {
        "model_available": all(status.values()),
        "artifacts": status
    }


def load_models():

    global _models

    if _models is not None:
        return _models

    status = get_model_status()

    if not status["model_available"]:

        missing = [
            name
            for name, available in status["artifacts"].items()
            if not available
        ]

        raise ModelNotReadyError(
            f"Required model artifacts are missing: {missing}"
        )

    xgboost_model = joblib.load(XGBOOST_MODEL_PATH)

    isolation_forest = joblib.load(ISOLATION_FOREST_PATH)

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # Verify feature compatibility.
    saved_features = list(
        preprocessor.feature_names_in_
    )

    if saved_features != FEATURE_COLUMNS:
        raise ModelNotReadyError(
            "Preprocessor feature order does not match "
            "the expected training feature order."
        )

    transformed_count = len(
        preprocessor.get_feature_names_out()
    )

    if transformed_count != 38:
        raise ModelNotReadyError(
            f"Expected 38 transformed features, "
            f"received {transformed_count}."
        )

    if xgboost_model.n_features_in_ != transformed_count:
        raise ModelNotReadyError(
            "XGBoost feature count does not match preprocessor."
        )

    if isolation_forest.n_features_in_ != transformed_count:
        raise ModelNotReadyError(
            "Isolation Forest feature count does not match preprocessor."
        )

    # Initialise SHAP explainer once.
    shap_explainer = shap.TreeExplainer(
        xgboost_model,
        model_output="raw"
    )

    # Store all loaded artifacts.
    _models = {
        "xgboost": xgboost_model,
        "isolation_forest": isolation_forest,
        "preprocessor": preprocessor,
        "shap_explainer": shap_explainer
    }

    return _models


# ============================================================
# 5. FEATURE VALIDATION
# ============================================================

def validate_feature_data(feature_data: dict):

    if not isinstance(feature_data, dict):
        raise InvalidFeatureDataError(
            "Feature data must be a dictionary."
        )

    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in feature_data
    ]

    if missing_features:
        raise InvalidFeatureDataError(
            f"Missing model features: {missing_features}"
        )

    numeric_values = {}

    for feature in NUMERIC_FEATURES:

        try:
            value = float(feature_data[feature])

        except (TypeError, ValueError):
            raise InvalidFeatureDataError(
                f"Feature '{feature}' must be numeric."
            )

        if not np.isfinite(value):
            raise InvalidFeatureDataError(
                f"Feature '{feature}' must be finite."
            )

        numeric_values[feature] = value

    if numeric_values["step"] < 0:
        raise InvalidFeatureDataError(
            "Step cannot be negative."
        )

    if numeric_values["amount"] < 0:
        raise InvalidFeatureDataError(
            "Amount cannot be negative."
        )

    count_features = [
        "customer_previous_txn_count",
        "merchant_previous_txn_count",
        "customer_merchant_previous_txn_count"
    ]

    for feature in count_features:

        value = numeric_values[feature]

        if value < 0 or not value.is_integer():
            raise InvalidFeatureDataError(
                f"Feature '{feature}' must be a "
                "non-negative integer."
            )

    categorical_values = {}

    for feature in CATEGORICAL_FEATURES:

        value = feature_data[feature]

        if value is None or not str(value).strip():
            raise InvalidFeatureDataError(
                f"Feature '{feature}' cannot be empty."
            )

        categorical_values[feature] = str(value).strip()

    return {
        **numeric_values,
        **categorical_values
    }


# ============================================================
# 6. RISK LEVEL ASSIGNMENT
# ============================================================

def assign_risk_level(fraud_probability: float) -> str:

    if fraud_probability < 0.01:
        return "Low"

    if fraud_probability < 0.10:
        return "Medium"

    if fraud_probability < FRAUD_THRESHOLD:
        return "High"

    return "Critical"


# ============================================================
# 7. SHAP BUSINESS EXPLANATIONS
# ============================================================

def generate_shap_explanations(
    transformed_input,
    feature_data: dict,
    models: dict,
    top_n: int = 5
):
    """
    Generate human-readable explanations from SHAP values.

    Positive contributions push the raw model output
    towards fraud. Negative contributions push it away.

    SHAP values represent raw XGBoost output (log-odds),
    not direct probability changes.
    """

    explainer = models["shap_explainer"]

    shap_values = explainer.shap_values(
        transformed_input
    )

    shap_values = np.asarray(shap_values)

    # Normalise output dimensions.
    if shap_values.ndim == 3:
        shap_values = shap_values[0, :, 0]

    elif shap_values.ndim == 2:
        shap_values = shap_values[0]

    if shap_values.shape[0] != 38:
        raise ValueError(
            f"Expected 38 SHAP values, "
            f"received {shap_values.shape[0]}."
        )

    feature_names = (
        models["preprocessor"].get_feature_names_out()
    )

    explanations = []

    for index, contribution in enumerate(shap_values):

        feature_name = str(feature_names[index])

        contribution = float(contribution)

        if abs(contribution) < 0.0001:
            continue

        # Numeric features.
        if feature_name.startswith("numeric__"):

            original_name = feature_name.replace(
                "numeric__", "", 1
            )

            readable_name = (
                original_name
                .replace("_", " ")
                .title()
            )

            original_value = feature_data[original_name]

            description = (
                f"{readable_name}: {original_value}"
            )

        # Categorical one-hot encoded features.
        elif feature_name.startswith("categorical__"):

            original_name = feature_name.replace(
                "categorical__", "", 1
            )

            parts = original_name.split("_", 1)

            if len(parts) == 2:

                category_feature, category_value = parts

                original_value = str(
                    feature_data[category_feature]
                )

                is_matching_category = (
                    original_value == category_value
                )

                if category_feature == "category":
                    label = "Transaction category"

                elif category_feature == "age":
                    label = "Customer age category"

                elif category_feature == "gender":
                    label = "Customer gender"

                else:
                    label = category_feature.replace(
                        "_", " "
                    ).title()

                if is_matching_category:
                    description = (
                        f"{label} is {category_value}"
                    )
                else:
                    description = (
                        f"{label} is not {category_value}"
                    )

            else:
                description = original_name

        else:
            description = feature_name

        direction = (
            "increased"
            if contribution > 0
            else "decreased"
        )

        explanations.append({
            "description": description,
            "contribution": contribution,
            "direction": direction
        })

    explanations.sort(
        key=lambda item: abs(item["contribution"]),
        reverse=True
    )

    top_explanations = explanations[:top_n]

    readable_explanations = []

    for item in top_explanations:

        readable_explanations.append(
            f"{item['description']} "
            f"{item['direction']} the model's fraud score "
            f"(SHAP contribution: "
            f"{item['contribution']:+.4f})."
        )

    return readable_explanations


# ============================================================
# 8. TRANSACTION PREDICTION
# ============================================================

def predict_from_features(feature_data: dict):

    validated_data = validate_feature_data(
        feature_data
    )

    models = load_models()

    input_df = pd.DataFrame(
        [validated_data],
        columns=FEATURE_COLUMNS
    )

    # Preserve CSR sparse inference.
    transformed_input = csr_matrix(
        models["preprocessor"].transform(input_df)
    )

    if transformed_input.shape != (1, 38):
        raise ValueError(
            "Unexpected transformed input shape: "
            f"{transformed_input.shape}"
        )

    # XGBoost fraud prediction.
    fraud_probabilities = (
        models["xgboost"].predict_proba(
            transformed_input
        )
    )

    classes = list(
        models["xgboost"].classes_
    )

    if 1 not in classes:
        raise ValueError(
            "XGBoost model does not contain fraud class 1."
        )

    fraud_class_index = classes.index(1)

    fraud_probability = float(
        fraud_probabilities[0][fraud_class_index]
    )

    is_fraud = (
        fraud_probability >= FRAUD_THRESHOLD
    )

    # Isolation Forest anomaly detection.
    anomaly_score = float(
        -models["isolation_forest"].score_samples(
            transformed_input
        )[0]
    )

    is_anomaly = (
        anomaly_score >= ANOMALY_THRESHOLD
    )

    # Live SHAP explanations.
    explanation = generate_shap_explanations(
        transformed_input=transformed_input,
        feature_data=validated_data,
        models=models,
        top_n=5
    )

    # Operational risk assignment.
    risk_level = assign_risk_level(
        fraud_probability
    )

    return {
        "fraud_probability": fraud_probability,
        "anomaly_score": anomaly_score,
        "is_fraud": bool(is_fraud),
        "is_anomaly": bool(is_anomaly),
        "risk_level": risk_level,
        "classification_threshold": FRAUD_THRESHOLD,
        "anomaly_threshold": ANOMALY_THRESHOLD,
        "model_version": MODEL_VERSION,
        "explanation": explanation
    }


# ============================================================
# 9. PUBLIC PREDICTION FUNCTION
# ============================================================

def predict_transaction(transaction_data: dict):
    """
    Public prediction-service entry point.
    """

    return predict_from_features(
        transaction_data
    )
