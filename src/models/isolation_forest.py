
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

MODEL_PATH = MODEL_DIR / "isolation_forest.joblib"

VALIDATION_PREDICTIONS_PATH = (
    REPORT_DIR / "isolation_forest_validation_predictions.csv"
)

VALIDATION_METRICS_PATH = (
    REPORT_DIR / "isolation_forest_validation_metrics.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING PREPROCESSED DATA")
    print("=" * 75)

    X_train = load_npz(DATA_DIR / "X_train_processed.npz")

    X_validation = load_npz(
        DATA_DIR / "X_validation_processed.npz"
    )

    y_validation = np.load(
        DATA_DIR / "y_validation.npy"
    )

    print(f"Training feature shape:   {X_train.shape}")
    print(f"Validation feature shape: {X_validation.shape}")
    print(f"Validation target shape:  {y_validation.shape}")

    if X_train.shape[1] != X_validation.shape[1]:
        raise ValueError("Training and validation feature dimensions differ.")

    if X_validation.shape[0] != len(y_validation):
        raise ValueError("Validation feature and target row counts differ.")

    print("\nValidation class distribution:")
    print(pd.Series(y_validation).value_counts().sort_index())

    return X_train, X_validation, y_validation


# ============================================================
# TRAIN ISOLATION FOREST
# ============================================================

def train_model(X_train):

    print("\nTRAINING ISOLATION FOREST")
    print("=" * 75)

    model = IsolationForest(
        n_estimators=300,
        max_samples="auto",
        contamination="auto",
        max_features=1.0,
        bootstrap=False,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    print("Model configuration:")
    print(model)

    print("\nFitting model on training transactions...")

    # IMPORTANT:
    # No fraud labels are passed to the model.
    model.fit(X_train)

    print("\nTraining completed.")

    joblib.dump(model, MODEL_PATH)

    print(f"Model saved: {MODEL_PATH}")

    return model


# ============================================================
# GENERATE ANOMALY SCORES
# ============================================================

def generate_anomaly_scores(model, X_validation):

    print("\nGENERATING VALIDATION ANOMALY SCORES")
    print("=" * 75)

    # Isolation Forest score_samples:
    # Lower values indicate more anomalous observations.
    #
    # We reverse the sign so that:
    # Higher scores = more anomalous transactions.

    anomaly_scores = -model.score_samples(X_validation)

    if not np.isfinite(anomaly_scores).all():
        raise ValueError("Anomaly scores contain non-finite values.")

    print(f"Minimum anomaly score: {anomaly_scores.min():.6f}")
    print(f"Maximum anomaly score: {anomaly_scores.max():.6f}")
    print(f"Mean anomaly score:    {anomaly_scores.mean():.6f}")
    print(f"Median anomaly score:  {np.median(anomaly_scores):.6f}")

    return anomaly_scores


# ============================================================
# FIND BEST VALIDATION THRESHOLD
# ============================================================

def optimize_threshold(y_true, anomaly_scores):

    print("\nOPTIMIZING VALIDATION THRESHOLD")
    print("=" * 75)

    # Candidate thresholds from score quantiles.
    # This avoids evaluating every individual transaction score.

    quantiles = np.linspace(0.50, 0.999, 1000)

    thresholds = np.unique(
        np.quantile(anomaly_scores, quantiles)
    )

    results = []

    for threshold in thresholds:

        predictions = (
            anomaly_scores >= threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

        results.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "false_positive_rate": fpr,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn
        })

    results_df = pd.DataFrame(results)

    best_result = results_df.loc[
        results_df["f1_score"].idxmax()
    ]

    print("\nBEST VALIDATION THRESHOLD")
    print("-" * 75)

    print(f"Threshold:  {best_result['threshold']:.6f}")
    print(f"Precision:  {best_result['precision']:.4f}")
    print(f"Recall:     {best_result['recall']:.4f}")
    print(f"F1-score:   {best_result['f1_score']:.4f}")
    print(f"FPR:        {best_result['false_positive_rate']:.6f}")

    results_df.to_csv(
        REPORT_DIR / "isolation_forest_threshold_evaluation.csv",
        index=False
    )

    return best_result


# ============================================================
# EVALUATE VALIDATION PERFORMANCE
# ============================================================

def evaluate_model(y_true, anomaly_scores, threshold):

    print("\nISOLATION FOREST VALIDATION RESULTS")
    print("=" * 75)

    predictions = (
        anomaly_scores >= threshold
    ).astype(int)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    pr_auc = average_precision_score(
        y_true,
        anomaly_scores
    )

    roc_auc = roc_auc_score(
        y_true,
        anomaly_scores
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp)

    fpr = fp / (fp + tn)

    print(f"Threshold:   {threshold:.6f}")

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

    metrics = {
        "model": "Isolation Forest",
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "false_positive_rate": fpr,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }

    pd.DataFrame([metrics]).to_csv(
        VALIDATION_METRICS_PATH,
        index=False
    )

    predictions_df = pd.DataFrame({
        "actual_fraud": y_true,
        "anomaly_score": anomaly_scores,
        "predicted_fraud": predictions
    })

    predictions_df.to_csv(
        VALIDATION_PREDICTIONS_PATH,
        index=False
    )

    print("\nFILES SAVED")
    print("-" * 75)

    print(VALIDATION_METRICS_PATH)
    print(VALIDATION_PREDICTIONS_PATH)

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nISOLATION FOREST FRAUD DETECTION")
    print("=" * 75)

    X_train, X_validation, y_validation = load_data()

    model = train_model(X_train)

    anomaly_scores = generate_anomaly_scores(
        model,
        X_validation
    )

    best_result = optimize_threshold(
        y_validation,
        anomaly_scores
    )

    evaluate_model(
        y_validation,
        anomaly_scores,
        best_result["threshold"]
    )

    print("\nISOLATION FOREST EXPERIMENT COMPLETED.")
    print("=" * 75)


if __name__ == "__main__":
    main()
