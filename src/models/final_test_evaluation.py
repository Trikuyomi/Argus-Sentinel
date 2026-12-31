
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    accuracy_score
)


# ============================================================
# 1. PATHS AND FINAL MODEL CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

MODEL_PATH = MODEL_DIR / "xgboost_default.joblib"

THRESHOLD = 0.456


# ============================================================
# 2. LOAD TEST DATA
# ============================================================

def load_test_data():

    print("\nLOADING UNTOUCHED TEST DATA")
    print("=" * 75)

    X_test_path = DATA_DIR / "X_test_processed.npz"
    y_test_path = DATA_DIR / "y_test.npy"

    if not X_test_path.exists():
        raise FileNotFoundError(X_test_path)

    if not y_test_path.exists():
        raise FileNotFoundError(y_test_path)

    X_test = load_npz(X_test_path)
    y_test = np.load(y_test_path)

    print(f"Test feature shape: {X_test.shape}")
    print(f"Test target shape:  {y_test.shape}")

    print("\nTest class distribution:")
    print(pd.Series(y_test).value_counts().sort_index())

    if X_test.shape[0] != len(y_test):
        raise ValueError(
            "Test feature and target row counts do not match."
    )

    if set(np.unique(y_test)) != {0, 1}:
        raise ValueError(
            "Test target must contain both classes: 0 and 1."
        )

    return X_test, y_test


# ============================================================
# 3. LOAD FINAL MODEL
# ============================================================

def load_final_model():

    print("\nLOADING SELECTED MODEL")
    print("=" * 75)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = joblib.load(MODEL_PATH)

    print(f"Model loaded: {MODEL_PATH.name}")
    print(f"Selected threshold: {THRESHOLD}")

    return model


# ============================================================
# 4. FINAL TEST EVALUATION
# ============================================================

def evaluate_final_model(model, X_test, y_test):

    print("\nRUNNING FINAL TEST PREDICTIONS")
    print("=" * 75)

    probabilities = model.predict_proba(X_test)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Model generated non-finite probabilities."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Predicted probabilities are outside [0, 1]."
        )

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # Classification metrics
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    # Ranking metrics
    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    print("\nFINAL TEST RESULTS")
    print("=" * 75)

    print(f"Model:       XGBoost Default")
    print(f"Threshold:   {THRESHOLD:.3f}")

    print("\nCLASSIFICATION METRICS")
    print("-" * 75)
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"F1-score:    {f1:.4f}")
    print(f"Specificity: {specificity:.4f}")

    print("\nRANKING METRICS")
    print("-" * 75)
    print(f"PR-AUC:      {pr_auc:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")

    print("\nCONFUSION MATRIX COUNTS")
    print("-" * 75)
    print(f"True Negatives:  {tn:,}")
    print(f"False Positives: {fp:,}")
    print(f"False Negatives: {fn:,}")
    print(f"True Positives:  {tp:,}")

    print(f"\nFalse Positive Rate: {fpr:.4%}")

    # Save metrics.
    metrics = {
        "model": "XGBoost Default",
        "threshold": THRESHOLD,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "false_positive_rate": fpr,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }

    metrics_df = pd.DataFrame([metrics])

    metrics_path = (
        REPORT_DIR / "final_test_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    # Save test predictions.
    predictions_df = pd.DataFrame({
        "actual_fraud": y_test,
        "fraud_probability": probabilities,
        "predicted_fraud": predictions
    })

    predictions_path = (
        REPORT_DIR / "final_test_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print("\nFILES SAVED")
    print("-" * 75)
    print(metrics_path)
    print(predictions_path)

    print("\nFINAL TEST EVALUATION COMPLETED.")


# ============================================================
# 5. MAIN
# ============================================================

def main():

    X_test, y_test = load_test_data()

    model = load_final_model()

    if X_test.shape[1] != model.n_features_in_:
        raise ValueError(
            f"Feature mismatch: test has {X_test.shape[1]} "
            f"features, model expects {model.n_features_in_}."
        )

    evaluate_final_model(
        model,
        X_test,
        y_test
    )


if __name__ == "__main__":
    main()
