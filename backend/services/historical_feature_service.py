
from sqlalchemy import text

from src.database.connection import engine


def calculate_historical_features(transaction_data, connection=None):
    """
    Calculate the nine historical features using only transactions
    whose step is strictly earlier than the incoming transaction.

    The current transaction must not be inserted into the database
    before this function is called.
    """

    customer_id = transaction_data["customer_id"]
    merchant_id = transaction_data["merchant_id"]
    current_step = int(transaction_data["step"])
    amount = float(transaction_data["amount"])

    if current_step < 0:
        raise ValueError("Transaction step cannot be negative.")

    if amount < 0:
        raise ValueError("Transaction amount cannot be negative.")

    customer_query = text("""
        SELECT
            COUNT(*) AS previous_txn_count,
            COALESCE(AVG(amount), 0) AS previous_avg_amount,
            COALESCE(MAX(amount), 0) AS previous_max_amount
        FROM transactions
        WHERE customer_id = :customer_id
          AND step < :current_step
    """)

    merchant_query = text("""
        SELECT
            COUNT(*) AS previous_txn_count,
            COALESCE(AVG(amount), 0) AS previous_avg_amount
        FROM transactions
        WHERE merchant_id = :merchant_id
          AND step < :current_step
    """)

    customer_merchant_query = text("""
        SELECT
            COUNT(*) AS previous_txn_count,
            COALESCE(AVG(amount), 0) AS previous_avg_amount
        FROM transactions
        WHERE customer_id = :customer_id
          AND merchant_id = :merchant_id
          AND step < :current_step
    """)

    def execute_queries(conn):
        customer_result = conn.execute(
            customer_query,
            {
                "customer_id": customer_id,
                "current_step": current_step
            }
        ).mappings().one()

        merchant_result = conn.execute(
            merchant_query,
            {
                "merchant_id": merchant_id,
                "current_step": current_step
            }
        ).mappings().one()

        pair_result = conn.execute(
            customer_merchant_query,
            {
                "customer_id": customer_id,
                "merchant_id": merchant_id,
                "current_step": current_step
            }
        ).mappings().one()

        customer_avg = float(
            customer_result["previous_avg_amount"]
        )

        merchant_avg = float(
            merchant_result["previous_avg_amount"]
        )

        features = {
            "customer_previous_txn_count": int(
                customer_result["previous_txn_count"]
            ),

            "customer_previous_avg_amount": customer_avg,

            "customer_previous_max_amount": float(
                customer_result["previous_max_amount"]
            ),

            "merchant_previous_txn_count": int(
                merchant_result["previous_txn_count"]
            ),

            "merchant_previous_avg_amount": merchant_avg,

            "customer_merchant_previous_txn_count": int(
                pair_result["previous_txn_count"]
            ),

            "customer_merchant_previous_avg_amount": float(
                pair_result["previous_avg_amount"]
            ),

            "amount_vs_customer_previous_avg": (
                amount / customer_avg
                if customer_avg > 0
                else 0.0
            ),

            "amount_vs_merchant_previous_avg": (
                amount / merchant_avg
                if merchant_avg > 0
                else 0.0
            )
        }

        return features

    if connection is not None:
        return execute_queries(connection)

    with engine.connect() as conn:
        return execute_queries(conn)


if __name__ == "__main__":
    sample_transaction = {
        "transaction_id": "TEST001",
        "customer_id": "C001",
        "merchant_id": "M001",
        "step": 147,
        "amount": 2697.17,
        "age": "2",
        "gender": "M",
        "category": "es_travel"
    }

    print("\nHISTORICAL FEATURE SERVICE TEST")
    print("=" * 65)

    historical_features = calculate_historical_features(
        sample_transaction
    )

    for feature, value in historical_features.items():
        print(f"{feature}: {value}")

    print("\nHISTORICAL FEATURE CALCULATION COMPLETED.")
