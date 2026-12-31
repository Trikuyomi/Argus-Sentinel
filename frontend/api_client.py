
import os

import requests


# ============================================================
# API CONFIGURATION
# ============================================================

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

MODEL_STATUS_ENDPOINT = (
    f"{API_BASE_URL}/api/v1/predictions/model-status"
)

PREDICTION_ENDPOINT = (
    f"{API_BASE_URL}/api/v1/predictions/predict"
)


# ============================================================
# CUSTOM API ERROR
# ============================================================

class APIClientError(Exception):
    """Raised when communication with the FastAPI backend fails."""
    pass


# ============================================================
# ERROR MESSAGE EXTRACTION
# ============================================================

def extract_error_message(response):

    try:
        error_data = response.json()

        detail = error_data.get("detail")

        if isinstance(detail, str):
            return detail

        if isinstance(detail, list):
            messages = []

            for error in detail:
                location = " -> ".join(
                    str(item) for item in error.get("loc", [])
                )

                message = error.get("msg", "Invalid input")

                messages.append(f"{location}: {message}")

            return "\n".join(messages)

        return str(error_data)

    except (ValueError, AttributeError):
        return response.text or "Unknown API error."


# ============================================================
# CHECK MODEL STATUS
# ============================================================

def get_model_status():

    try:
        response = requests.get(
            MODEL_STATUS_ENDPOINT,
            timeout=10
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout as error:
        raise APIClientError(
            "The backend took too long to respond."
        ) from error

    except requests.exceptions.ConnectionError as error:
        raise APIClientError(
            "Cannot connect to FastAPI. Make sure the backend server is running."
        ) from error

    except requests.exceptions.HTTPError as error:
        message = extract_error_message(response)

        raise APIClientError(
            f"Model status request failed: {message}"
        ) from error

    except requests.exceptions.RequestException as error:
        raise APIClientError(
            f"API communication error: {str(error)}"
        ) from error


# ============================================================
# SEND TRANSACTION FOR FRAUD PREDICTION
# ============================================================

def predict_transaction(transaction_data):

    try:
        response = requests.post(
            PREDICTION_ENDPOINT,
            json=transaction_data,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json"
            },
            timeout=30
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.Timeout as error:
        raise APIClientError(
            "Prediction request timed out. Please try again."
        ) from error

    except requests.exceptions.ConnectionError as error:
        raise APIClientError(
            "Cannot connect to FastAPI. Make sure the backend server is running."
        ) from error

    except requests.exceptions.HTTPError as error:
        message = extract_error_message(response)

        raise APIClientError(
            f"Prediction failed (HTTP {response.status_code}): {message}"
        ) from error

    except requests.exceptions.RequestException as error:
        raise APIClientError(
            f"API communication error: {str(error)}"
        ) from error
