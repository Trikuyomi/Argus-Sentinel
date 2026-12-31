
import uuid

import streamlit as st

from api_client import (
    APIClientError,
    get_model_status,
    predict_transaction
)


# ============================================================
# BANKSIM CATEGORICAL VALUES
# ============================================================

AGE_CATEGORIES = [
    "0", "1", "2", "3", "4", "5", "6", "U"
]

GENDER_CATEGORIES = [
    "F", "M", "E", "U"
]

TRANSACTION_CATEGORIES = [
    "es_barsandrestaurants",
    "es_contents",
    "es_fashion",
    "es_food",
    "es_health",
    "es_home",
    "es_hotelservices",
    "es_hyper",
    "es_leisure",
    "es_otherservices",
    "es_sportsandtoys",
    "es_tech",
    "es_transportation",
    "es_travel",
    "es_wellnessandbeauty"
]


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Bank Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

if "transaction_id" not in st.session_state:
    st.session_state["transaction_id"] = (
        f"TXN_{uuid.uuid4().hex[:12].upper()}"
    )

if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None


# ============================================================
# DASHBOARD HEADER
# ============================================================

st.title("🛡️ Bank Fraud Detection System")

st.markdown(
    """
    An intelligent transaction monitoring platform combining
    supervised fraud detection, anomaly detection and risk scoring.
    """
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("Navigation")

    st.markdown("### Dashboard")

    st.caption("Bank Fraud Detection System")

    st.divider()

    st.markdown("**System Information**")

    st.caption("Backend: FastAPI")
    st.caption("Database: MySQL")
    st.caption("Primary Model: XGBoost")
    st.caption("Anomaly Model: Isolation Forest")


# ============================================================
# SYSTEM HEALTH
# ============================================================

st.subheader("System Health")


def refresh_model_status():

    try:

        status = get_model_status()

        st.session_state["model_status"] = status

        st.session_state.pop(
            "model_status_error",
            None
        )

    except APIClientError as error:

        st.session_state["model_status_error"] = str(error)

        st.session_state.pop(
            "model_status",
            None
        )


if st.button("🔄 Refresh System Status"):

    refresh_model_status()


if (
    "model_status" not in st.session_state
    and "model_status_error" not in st.session_state
):

    refresh_model_status()


if "model_status" in st.session_state:

    status = st.session_state["model_status"]

    if status["model_available"]:

        st.success(
            "Backend connected — all required ML models are ready."
        )

    else:

        st.error(
            "One or more model artifacts are missing."
        )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Backend Status",
            status["status"].upper()
        )

    with col2:

        st.metric(
            "Model Availability",
            "READY" if status["model_available"] else "NOT READY"
        )

    st.markdown("### Model Artifacts")

    artifacts = status.get("artifacts", {})

    artifact_names = {
        "xgboost": "XGBoost",
        "isolation_forest": "Isolation Forest",
        "preprocessor": "Preprocessor"
    }

    artifact_columns = st.columns(3)

    for column, (key, display_name) in zip(
        artifact_columns,
        artifact_names.items()
    ):

        with column:

            available = artifacts.get(key, False)

            st.metric(
                label=display_name,
                value="Available" if available else "Missing"
            )

            if available:

                st.success("Ready")

            else:

                st.error("Unavailable")


elif "model_status_error" in st.session_state:

    st.error("Backend connection unavailable.")

    st.warning(
        st.session_state["model_status_error"]
    )

    st.info(
        "Start FastAPI and refresh the system status."
    )


# ============================================================
# TRANSACTION INPUT
# ============================================================

st.divider()

st.header("🔍 Transaction Fraud Detection")

st.write(
    "Enter transaction details below to analyse a transaction "
    "using the trained machine learning models."
)


with st.form("transaction_prediction_form"):

    st.subheader("Transaction Information")

    col1, col2 = st.columns(2)

    with col1:

        transaction_id = st.text_input(
            "Transaction ID",
            value=st.session_state["transaction_id"]
        )

        customer_id = st.text_input(
            "Customer ID",
            value="C001"
        )

        merchant_id = st.text_input(
            "Merchant ID",
            value="M001"
        )

        step = st.number_input(
            "Transaction Step",
            min_value=0,
            max_value=179,
            value=147,
            step=1
        )

    with col2:

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=2697.17,
            step=10.0,
            format="%.2f"
        )

        age = st.selectbox(
            "Customer Age Category",
            options=AGE_CATEGORIES,
            index=AGE_CATEGORIES.index("2")
        )

        gender = st.selectbox(
            "Gender",
            options=GENDER_CATEGORIES,
            index=GENDER_CATEGORIES.index("M")
        )

        category = st.selectbox(
            "Merchant Category",
            options=TRANSACTION_CATEGORIES,
            index=TRANSACTION_CATEGORIES.index("es_travel")
        )

    st.info(
        "Select categorical values from the BankSim dataset. "
        "Age, gender and merchant category are restricted "
        "to the available dataset categories."
    )

    submitted = st.form_submit_button(
        "🔍 Analyse Transaction",
        use_container_width=True
    )


# ============================================================
# CALL FASTAPI PREDICTION ENDPOINT
# ============================================================

if submitted:

    st.success(
        "Transaction submitted successfully. Preparing analysis..."
    )

    transaction_data = {
        "transaction_id": transaction_id.strip(),
        "customer_id": customer_id.strip(),
        "merchant_id": merchant_id.strip(),
        "step": int(step),
        "amount": float(amount),
        "age": age,
        "gender": gender,
        "category": category
    }

    # --------------------------------------------------------
    # FRONTEND VALIDATION
    # --------------------------------------------------------

    validation_errors = []

    if not transaction_data["transaction_id"]:
        validation_errors.append("Transaction ID is required.")

    if not transaction_data["customer_id"]:
        validation_errors.append("Customer ID is required.")

    if not transaction_data["merchant_id"]:
        validation_errors.append("Merchant ID is required.")

    if transaction_data["amount"] < 0:
        validation_errors.append(
            "Transaction amount cannot be negative."
        )

    if transaction_data["age"] not in AGE_CATEGORIES:
        validation_errors.append("Invalid age category.")

    if transaction_data["gender"] not in GENDER_CATEGORIES:
        validation_errors.append("Invalid gender category.")

    if transaction_data["category"] not in TRANSACTION_CATEGORIES:
        validation_errors.append("Invalid merchant category.")

    if validation_errors:

        for error in validation_errors:
            st.error(error)

    else:

        try:

            with st.spinner(
                "Analysing transaction using machine learning models..."
            ):

                prediction = predict_transaction(
                    transaction_data
                )

            st.session_state["prediction_result"] = prediction

            st.session_state.pop(
                "prediction_error",
                None
            )

            st.success(
                "Transaction analysis completed successfully."
            )

        except APIClientError as error:

            st.session_state["prediction_error"] = str(error)

            st.session_state["prediction_result"] = None

        except Exception as error:

            st.session_state["prediction_error"] = (
                "An unexpected error occurred while analysing "
                "the transaction. Check the Streamlit terminal "
                "for technical details."
            )

            st.session_state["prediction_result"] = None

            print(f"Unexpected prediction error: {error}")


# ============================================================
# DISPLAY PREDICTION ERRORS
# ============================================================

if "prediction_error" in st.session_state:

    st.error(
        st.session_state["prediction_error"]
    )


# ============================================================
# DISPLAY PREDICTION RESULTS
# ============================================================

if st.session_state["prediction_result"] is not None:

    result = st.session_state["prediction_result"]

    st.divider()

    st.header("📊 Prediction Results")

    st.caption(
        f"Transaction ID: {result['transaction_id']}"
    )

    # --------------------------------------------------------
    # MAIN METRICS
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Fraud Probability",
            f"{result['fraud_probability'] * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Anomaly Score",
            f"{result['anomaly_score']:.6f}"
        )

    with col3:

        st.metric(
            "Risk Level",
            result["risk_level"]
        )

    # --------------------------------------------------------
    # FRAUD CLASSIFICATION
    # --------------------------------------------------------

    st.subheader("Fraud Classification")

    if result["is_fraud"]:

        st.error(
            "⚠️ Transaction flagged as potentially fraudulent."
        )

    else:

        st.success(
            "Transaction not flagged as fraudulent."
        )

    # --------------------------------------------------------
    # ANOMALY CLASSIFICATION
    # --------------------------------------------------------

    st.subheader("Anomaly Detection")

    if result["is_anomaly"]:

        st.warning(
            "Unusual transaction behaviour detected."
        )

    else:

        st.success(
            "No anomaly detected by Isolation Forest."
        )

    # --------------------------------------------------------
    # MODEL THRESHOLDS
    # --------------------------------------------------------

    st.subheader("Model Thresholds")

    threshold_col1, threshold_col2 = st.columns(2)

    with threshold_col1:

        st.metric(
            "Fraud Classification Threshold",
            f"{result['classification_threshold']:.6f}"
        )

    with threshold_col2:

        st.metric(
            "Anomaly Detection Threshold",
            f"{result['anomaly_threshold']:.6f}"
        )

    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    st.caption(
        f"Model Version: {result['model_version']}"
    )

    # --------------------------------------------------------
    # SHAP EXPLANATIONS
    # --------------------------------------------------------

    st.subheader("Prediction Explanation")

    explanations = result.get("explanation", [])

    if explanations:

        for index, explanation in enumerate(
            explanations,
            start=1
        ):

            st.markdown(
                f"**{index}.** {explanation}"
            )

    else:

        st.info(
            "SHAP explanations are currently unavailable "
            "for this prediction."
        )


# ============================================================
# PLATFORM OVERVIEW
# ============================================================

st.divider()

st.subheader("Platform Modules")

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("### 🔍")

    st.markdown("**Fraud Detection**")

    st.caption(
        "Analyse transactions using the trained XGBoost classifier."
    )

with col2:

    st.markdown("### 📊")

    st.markdown("**Anomaly Detection**")

    st.caption(
        "Identify unusual transaction behaviour using Isolation Forest."
    )

with col3:

    st.markdown("### ⚠️")

    st.markdown("**Risk Assessment**")

    st.caption(
        "Evaluate fraud probability and assign transaction risk levels."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Bank Transaction Fraud Detection System | "
    "Powered by Python, Streamlit, FastAPI and Machine Learning"
)
