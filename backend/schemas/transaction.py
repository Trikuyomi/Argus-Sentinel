
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TransactionRequest(BaseModel):
    """
    Validates incoming transaction details.

    Historical behavioural features are intentionally
    excluded because the backend will calculate them
    using previously stored transactions.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    transaction_id: str = Field(
        ...,
        min_length=1,
        description="Unique transaction identifier"
    )

    customer_id: str = Field(
        ...,
        min_length=1,
        description="Customer identifier"
    )

    merchant_id: str = Field(
        ...,
        min_length=1,
        description="Merchant identifier"
    )

    step: int = Field(
        ...,
        ge=0,
        le=179,
        description="BankSim transaction time step"
    )

    amount: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Transaction amount in the dataset's units"
    )

    age: str = Field(
        ...,
        min_length=1,
        description="BankSim customer age category"
    )

    gender: str = Field(
        ...,
        min_length=1,
        description="BankSim customer gender category"
    )

    category: str = Field(
        ...,
        min_length=1,
        description="BankSim merchant category"
    )


class PredictionResponse(BaseModel):
    """
    Defines the complete fraud prediction response.
    """

    transaction_id: str

    fraud_probability: float = Field(
        ...,
        ge=0,
        le=1
    )

    anomaly_score: float

    is_fraud: bool

    is_anomaly: bool

    risk_level: Literal[
        "Low",
        "Medium",
        "High",
        "Critical"
    ]

    classification_threshold: float

    anomaly_threshold: float

    model_version: str

    explanation: list[str] = Field(
        default_factory=list
    )
