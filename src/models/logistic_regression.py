
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD PREPROCESSED DATA
# --------------------------------------------------

def load_data():

    print("\nLOADING PREPROCESSED DATA")
    print("=" * 65)

    X_train = load_npz(
        DATA_DIR / "X_train_processed.npz"
    )

    X_validation = load_npz(
        DATA_DIR / "X_validation_processed.npz"
    )

    y_train = np.load(
        DATA_DIR / "y_train.npy"
    )

    y_validation = np.load(
        DATA_DIR / "y_validation.npy"
    )

    print(f"Training features:   {X_train.shape}")
    print(f"Training target:     {y_train.shape}")

    print(f"Validation features: {X_validation.shape}")
    print(f"Validation target:   {y_validation.shape}")

    print("\nTraining fraud distribution:")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nValidation fraud distribution:")
    print(pd.Series(y_validation).value_counts().sort_index())

    return X_train, y_train, X_validation, y_validation


# --------------------------------------------------
# 3. TRAIN LOGISTIC REGRESSION MODELS
# --------------------------------------------------

def train_models(X_train, y_train):

    print("\nTRAINING LOGISTIC REGRESSION MODELS")
    print("=" * 65)

    models = {

        "default": LogisticRegression(
            class_weight=None,
            max_iter=1000,
            solver="lbfgs",
            random_state=42
        ),

        "balanced": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=42
        )

    }

    for model_name, model in models.items():

        print(f"\nTraining model: {model_name}")

        model.fit(X_train, y_train)

        print(f"{model_name} training completed.")

        model_path = (
            MODEL_DIR
            / f"logistic_regression_{model_name}.joblib"
        )

        joblib.dump(model, model_path)

        print(f"Model saved: {model_path.name}")

    return models


# --------------------------------------------------
# 4. EVALUATE MODEL ON VALIDATION DATA
# --------------------------------------------------

def evaluate_model(
    model_name,
    model,
    X_validation,
    y_validation
):

    print(f"\nEVALUATING MODEL: {model_name.upper()}")
    print("=" * 65)

    # Fraud probabilities
    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    # Initial classification threshold
    threshold = 0.50

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    ).ravel()

    # Evaluation metrics
    precision = precision_score(
        y_validation,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        predictions,
        zero_division=0
    )

    pr_auc = average_precision_score(
        y_validation,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_validation,
        probabilities
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0
    )

    print(f"Threshold:           {threshold:.2f}")
    print(f"Precision:           {precision:.4f}")
    print(f"Recall:              {recall:.4f}")
    print(f"F1 Score:            {f1:.4f}")
    print(f"PR-AUC:              {pr_auc:.4f}")
    print(f"ROC-AUC:             {roc_auc:.4f}")
    print(f"False Positive Rate: {false_positive_rate:.4f}")

    print("\nCONFUSION MATRIX")
    print("-" * 65)

    print(f"True Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives:  {tp}")

    print("\nCLASSIFICATION REPORT")
    print("-" * 65)

    print(
        classification_report(
            y_validation,
            predictions,
            labels=[0, 1],
            target_names=["Legitimate", "Fraud"],
            zero_division=0
        )
    )

    # Save validation predictions
    predictions_df = pd.DataFrame({

        "actual_fraud": y_validation,
        "fraud_probability": probabilities,
        "predicted_fraud": predictions,
        "threshold": threshold

    })

    predictions_path = (
        REPORT_DIR
        / f"logistic_regression_{model_name}_validation_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print(f"Predictions saved: {predictions_path.name}")

    return {

        "model": model_name,
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "false_positive_rate": false_positive_rate,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)

    }


# --------------------------------------------------
# 5. COMPARE MODELS
# --------------------------------------------------

def compare_models(results):

    print("\nMODEL COMPARISON")
    print("=" * 85)

    results_df = pd.DataFrame(results)

    comparison_columns = [
        "model",
        "precision",
        "recall",
        "f1_score",
        "pr_auc",
        "roc_auc",
        "false_positive_rate"
    ]

    comparison_df = results_df[comparison_columns].copy()

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    comparison_path = (
        REPORT_DIR
        / "logistic_regression_comparison.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False
    )

    print(
        f"\nComparison saved: {comparison_path.name}"
    )


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

def main():

    X_train, y_train, X_validation, y_validation = load_data()

    models = train_models(
        X_train,
        y_train
    )

    results = []

    for model_name, model in models.items():

        result = evaluate_model(
            model_name,
            model,
            X_validation,
            y_validation
        )

        results.append(result)

    compare_models(results)

    print("\nLOGISTIC REGRESSION EXPERIMENT COMPLETED.")
    print("The test dataset has NOT been used.")


if __name__ == "__main__":
    main()
