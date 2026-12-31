
from fastapi import APIRouter, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from src.database.connection import engine

from backend.schemas.transaction import (
    TransactionRequest,
    PredictionResponse
)

from backend.services.prediction_service import (
    get_model_status,
    predict_from_features,
    ModelNotReadyError,
    InvalidFeatureDataError
)

from backend.services.historical_feature_service import (
    calculate_historical_features
)


router = APIRouter(
    prefix="/api/v1/predictions",
    tags=["Fraud Predictions"]
)


# ============================================================
# 1. MODEL STATUS
# ============================================================

@router.get("/model-status")
def model_status():
    """Check availability of all required model artifacts."""

    status = get_model_status()

    return {
        "status": (
            "ready"
            if status["model_available"]
            else "not_ready"
        ),
        "model_available": status["model_available"],
        "artifacts": status["artifacts"],
        "message": (
            "All required model artifacts are available."
            if status["model_available"]
            else "One or more model artifacts are missing."
        )
    }


# ============================================================
# 2. TRANSACTION VALIDATION
# ============================================================

@router.post("/validate")
def validate_transaction(transaction: TransactionRequest):
    """Validate incoming transaction data."""

    return {
        "status": "success",
        "message": "Transaction data validated successfully.",
        "transaction": transaction.model_dump(mode="json")
    }


# ============================================================
# 3. FRAUD PREDICTION
# ============================================================

@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_transaction(transaction: TransactionRequest):
    """
    Generate a fraud prediction for an incoming transaction.

    Workflow:
    1. Validate request through Pydantic.
    2. Calculate historical features from MySQL.
    3. Generate fraud and anomaly predictions.
    4. Generate live SHAP explanations.
    5. Save transaction and prediction atomically.
    6. Return prediction results and explanations.
    """

    transaction_data = transaction.model_dump(
        mode="python"
    )

    transaction_insert = text("""
        INSERT INTO transactions (
            transaction_id,
            customer_id,
            merchant_id,
            step,
            amount,
            age,
            gender,
            category
        )
        VALUES (
            :transaction_id,
            :customer_id,
            :merchant_id,
            :step,
            :amount,
            :age,
            :gender,
            :category
        )
    """)

    prediction_insert = text("""
        INSERT INTO prediction_results (
            transaction_id,
            fraud_probability,
            anomaly_score,
            is_fraud,
            is_anomaly,
            risk_level,
            classification_threshold,
            anomaly_threshold,
            model_version
        )
        VALUES (
            :transaction_id,
            :fraud_probability,
            :anomaly_score,
            :is_fraud,
            :is_anomaly,
            :risk_level,
            :classification_threshold,
            :anomaly_threshold,
            :model_version
        )
    """)

    try:

        with engine.begin() as connection:

            # ------------------------------------------------
            # STEP 1: Calculate historical features
            # ------------------------------------------------

            historical_features = calculate_historical_features(
                transaction_data,
                connection=connection
            )

            feature_data = {
                **transaction_data,
                **historical_features
            }

            # ------------------------------------------------
            # STEP 2: Generate predictions and explanations
            # ------------------------------------------------

            prediction = predict_from_features(
                feature_data
            )

            # ------------------------------------------------
            # STEP 3: Save original transaction
            # ------------------------------------------------

            connection.execute(
                transaction_insert,
                transaction_data
            )

            # ------------------------------------------------
            # STEP 4: Prepare database prediction parameters
            # ------------------------------------------------

            # SHAP explanations are returned through the API.
            # They are not columns in prediction_results.
            prediction_for_db = {
                key: value
                for key, value in prediction.items()
                if key != "explanation"
            }

            prediction_data = {
                "transaction_id": transaction_data["transaction_id"],
                **prediction_for_db
            }

            connection.execute(
                prediction_insert,
                prediction_data
            )

        # Database transaction commits successfully here.

        # ----------------------------------------------------
        # STEP 5: Return prediction with SHAP explanations
        # ----------------------------------------------------

        return {
            "transaction_id": transaction_data["transaction_id"],
            **prediction
        }

    except IntegrityError as error:

        raise HTTPException(
            status_code=409,
            detail=(
                "Transaction could not be saved. "
                "The transaction ID may already exist."
            )
        ) from error

    except ModelNotReadyError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error

    except InvalidFeatureDataError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except SQLAlchemyError as error:

        raise HTTPException(
            status_code=500,
            detail=(
                "A database error occurred while "
                "processing the transaction."
            )
        ) from error
