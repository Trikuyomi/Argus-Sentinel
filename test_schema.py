
from backend.schemas.transaction import TransactionRequest

sample_transaction = {
    "transaction_id": "TXN1001",
    "customer_id": "CUST501",
    "amount": 25000.50,
    "currency": "INR",
    "transaction_type": "online_purchase",
    "merchant_category": "electronics",
    "channel": "online",
    "transaction_timestamp": "2026-12-28T15:30:00"
}

try:
    transaction = TransactionRequest(**sample_transaction)

    print("TRANSACTION SCHEMA TEST")
    print("-----------------------")
    print("Validation: SUCCESS")
    print("Transaction ID:", transaction.transaction_id)
    print("Customer ID:", transaction.customer_id)
    print("Amount:", transaction.amount)
    print("Transaction Type:", transaction.transaction_type)

except Exception as error:
    print("Validation: FAILED")
    print(error)
