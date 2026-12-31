
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.database.connection import engine
from backend.services.historical_feature_service import calculate_historical_features
from backend.services.prediction_service import predict_from_features


TEST_TRANSACTION_ID = "ROLLBACK_ATOMIC_001"
EXISTING_TRANSACTION_ID = "LIVE_TEST_001"


transaction_data = {
    "transaction_id": TEST_TRANSACTION_ID,
    "customer_id": "ROLLBACK_CUSTOMER_001",
    "merchant_id": "ROLLBACK_MERCHANT_001",
    "step": 147,
    "amount": 2697.17,
    "age": "2",
    "gender": "M",
    "category": "es_travel"
}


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


print("\nDATABASE ATOMIC ROLLBACK TEST")
print("=" * 65)

try:
    with engine.connect() as connection:
        test_count = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM transactions
                WHERE transaction_id = :transaction_id
            """),
            {"transaction_id": TEST_TRANSACTION_ID}
        ).scalar_one()

        existing_prediction_count = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM prediction_results
                WHERE transaction_id = :transaction_id
            """),
            {"transaction_id": EXISTING_TRANSACTION_ID}
        ).scalar_one()

    if test_count != 0:
        raise RuntimeError(
            "Test transaction ID already exists. Choose a new test ID."
        )

    if existing_prediction_count != 1:
        raise RuntimeError(
            "LIVE_TEST_001 must have exactly one existing prediction. "
            "Verify the earlier database test first."
        )

    print("\n1. PRECONDITIONS PASSED")
    print("   Test transaction does not exist.")
    print("   Existing prediction is available for duplicate-key testing.")

    try:
        with engine.begin() as connection:

            print("\n2. CALCULATING HISTORICAL FEATURES")

            historical_features = calculate_historical_features(
                transaction_data,
                connection=connection
            )

            feature_data = {
                **transaction_data,
                **historical_features
            }

            print("   Historical features calculated.")

            print("\n3. RUNNING MODEL INFERENCE")

            prediction = predict_from_features(feature_data)

            print("   Model inference successful.")
            print("   Fraud probability:", prediction["fraud_probability"])

            print("\n4. INSERTING TRANSACTION")

            connection.execute(
                transaction_insert,
                transaction_data
            )

            print("   Transaction inserted inside active DB transaction.")

            print("\n5. INTENTIONALLY TRIGGERING DATABASE ERROR")

            # Deliberately reuse an existing prediction transaction ID.
            # The UNIQUE constraint on prediction_results.transaction_id
            # should reject this insert.

            prediction_data = {
                **prediction,
                "transaction_id": EXISTING_TRANSACTION_ID
            }

            connection.execute(
                prediction_insert,
                prediction_data
            )

            # This should never execute.
            raise RuntimeError(
                "Expected duplicate-key database error did not occur."
            )

    except IntegrityError:
        print("\n6. EXPECTED DATABASE ERROR CAUGHT")
        print("   Duplicate prediction transaction ID rejected.")
        print("   SQLAlchemy should have rolled back the transaction.")

    with engine.connect() as connection:

        transaction_count = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM transactions
                WHERE transaction_id = :transaction_id
            """),
            {"transaction_id": TEST_TRANSACTION_ID}
        ).scalar_one()

        prediction_count = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM prediction_results
                WHERE transaction_id = :transaction_id
            """),
            {"transaction_id": TEST_TRANSACTION_ID}
        ).scalar_one()

        original_prediction_count = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM prediction_results
                WHERE transaction_id = :transaction_id
            """),
            {"transaction_id": EXISTING_TRANSACTION_ID}
        ).scalar_one()

    print("\n7. VERIFYING DATABASE STATE")
    print("-" * 65)
    print("Test transaction rows:", transaction_count)
    print("Test prediction rows:", prediction_count)
    print("Original prediction rows:", original_prediction_count)

    if (
        transaction_count == 0
        and prediction_count == 0
        and original_prediction_count == 1
    ):
        print("\n" + "=" * 65)
        print("DATABASE ATOMIC ROLLBACK VALIDATION PASSED")
        print("=" * 65)
    else:
        raise RuntimeError(
            "Rollback validation failed. Inspect the database state."
        )

except Exception as error:
    print("\nROLLBACK TEST FAILED")
    print("Error:", str(error))
    raise
