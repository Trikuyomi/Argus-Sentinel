
import uuid

from sqlalchemy import text

from src.database.connection import engine
from backend.services.historical_feature_service import (
    calculate_historical_features
)


def run_test():

    print("\nHISTORICAL FEATURE SERVICE VALIDATION")
    print("=" * 65)

    # Unique IDs prevent collisions with existing transactions.
    test_id = uuid.uuid4().hex[:12].upper()
    customer_id = f"TEST_C_{test_id}"
    merchant_id = f"TEST_M_{test_id}"

    # Two historical transactions, one same-step transaction,
    # and one future transaction.
    test_transactions = [
        {
            "transaction_id": f"HT1_{test_id}",
            "customer_id": customer_id,
            "merchant_id": merchant_id,
            "step": 10,
            "amount": 100.0,
            "age": "2",
            "gender": "M",
            "category": "es_travel"
        },
        {
            "transaction_id": f"HT2_{test_id}",
            "customer_id": customer_id,
            "merchant_id": merchant_id,
            "step": 15,
            "amount": 300.0,
            "age": "2",
            "gender": "M",
            "category": "es_food"
        },
        {
            "transaction_id": f"HT3_{test_id}",
            "customer_id": customer_id,
            "merchant_id": merchant_id,
            "step": 20,
            "amount": 500.0,
            "age": "2",
            "gender": "M",
            "category": "es_travel"
        },
        {
            "transaction_id": f"HT4_{test_id}",
            "customer_id": customer_id,
            "merchant_id": merchant_id,
            "step": 30,
            "amount": 900.0,
            "age": "2",
            "gender": "M",
            "category": "es_food"
        }
    ]

    insert_query = text("""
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

    with engine.connect() as connection:

        transaction = connection.begin()

        try:
            # Insert temporary historical records.
            connection.execute(
                insert_query,
                test_transactions
            )

            # Incoming transaction is at step 20.
            incoming_transaction = {
                "transaction_id": f"INCOMING_{test_id}",
                "customer_id": customer_id,
                "merchant_id": merchant_id,
                "step": 20,
                "amount": 400.0,
                "age": "2",
                "gender": "M",
                "category": "es_travel"
            }

            features = calculate_historical_features(
                incoming_transaction,
                connection=connection
            )

            print("\n1. CALCULATED FEATURES")
            print("-" * 65)

            for name, value in features.items():
                print(f"{name}: {value}")

            # Expected values use only steps 10 and 15.
            expected = {
                "customer_previous_txn_count": 2,
                "customer_previous_avg_amount": 200.0,
                "customer_previous_max_amount": 300.0,
                "merchant_previous_txn_count": 2,
                "merchant_previous_avg_amount": 200.0,
                "customer_merchant_previous_txn_count": 2,
                "customer_merchant_previous_avg_amount": 200.0,
                "amount_vs_customer_previous_avg": 2.0,
                "amount_vs_merchant_previous_avg": 2.0
            }

            print("\n2. VALIDATING EXPECTED RESULTS")
            print("-" * 65)

            for feature, expected_value in expected.items():
                actual_value = features[feature]

                passed = abs(
                    actual_value - expected_value
                ) < 1e-9

                print(
                    f"{feature}: "
                    f"{'PASS' if passed else 'FAIL'}"
                )

                if not passed:
                    raise AssertionError(
                        f"{feature}: expected {expected_value}, "
                        f"got {actual_value}"
                    )

            print("\n3. SAME-STEP AND FUTURE-STEP CHECK")
            print("-" * 65)

            # Step 20 and step 30 records must not be counted.
            assert features["customer_previous_txn_count"] == 2
            assert features["merchant_previous_txn_count"] == 2

            print("Same-step transactions excluded: PASS")
            print("Future transactions excluded: PASS")

        finally:
            # Remove all temporary records.
            transaction.rollback()

    print("\nTemporary database records rolled back.")

    print("\n" + "=" * 65)
    print("HISTORICAL FEATURE SERVICE VALIDATION PASSED")


if __name__ == "__main__":
    run_test()
