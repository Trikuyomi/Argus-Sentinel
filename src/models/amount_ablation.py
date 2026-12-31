
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)
from xgboost import XGBClassifier


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FEATURE CONFIGURATION
# ============================================================

# Deliberately excluded:
# amount
# amount_vs_customer_previous_avg
# amount_vs_merchant_previous_avg

NUMERIC_FEATURES = [
    "step",
    "customer_previous_txn_count",
    "customer_previous_avg_amount",
    "customer_previous_max_amount",
    "merchant_previous_txn_count",
    "merchant_previous_avg_amount",
    "customer_merchant_previous_txn_count",
    "customer_merchant_previous_avg_amount"
]

CATEGORICAL_FEATURES = [
    "age",
    "gender",
    "category"
]

TARGET = "fraud"
THRESHOLD = 0.50


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING TEMPORAL DATASETS")
    print("=" * 75)

    train_df = pd.read_csv(
        DATA_DIR / "transactions_train.csv"
    )

    validation_df = pd.read_csv(
        DATA_DIR / "transactions_validation.csv"
    )

    print(f"Training rows:   {len(train_df):,}")
    print(f"Validation rows: {len(validation_df):,}")

    return train_df, validation_df


# ============================================================
# 4. PREPROCESSING
# ============================================================

def prepare_features(train_df, validation_df):

    selected_features = (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    required_columns = selected_features + [TARGET]

    for column in required_columns:

        if column not in train_df.columns:
            raise ValueError(
                f"Missing training column: {column}"
            )

        if column not in validation_df.columns:
            raise ValueError(
                f"Missing validation column: {column}"
            )

    X_train = train_df[selected_features].copy()
    X_validation = validation_df[selected_features].copy()

    y_train = train_df[TARGET].astype(int).to_numpy()
    y_validation = validation_df[TARGET].astype(int).to_numpy()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            )
        ]
    )

    # Fit on training data only.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform validation using the fitted preprocessor.
    X_validation_processed = preprocessor.transform(X_validation)

    X_train_processed = csr_matrix(X_train_processed)
    X_validation_processed = csr_matrix(X_validation_processed)

    feature_names = preprocessor.get_feature_names_out()

    print("\nFEATURE CONFIGURATION")
    print("-" * 75)
    print(f"Numeric features:     {len(NUMERIC_FEATURES)}")
    print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")
    print(f"Total input features: {len(selected_features)}")
    print(f"Processed train shape: {X_train_processed.shape}")
    print(f"Processed validation shape: {X_validation_processed.shape}")

    return (
        X_train_processed,
        X_validation_processed,
        y_train,
        y_validation,
        preprocessor,
        feature_names,
        selected_features
    )


# ============================================================
# 5. MODELS
# ============================================================

def create_models():

    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=None,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_lambda=1,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        )
    }


# ============================================================
# 6. EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_validation,
    y_validation,
    model_name
):

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1]
    ).ravel()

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

    fpr = fp / (fp + tn) if (fp + tn) else 0

    print(f"\n{model_name}")
    print("-" * 65)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"FPR:       {fpr:.4%}")
    print(f"TP: {tp:,} | FP: {fp:,} | FN: {fn:,} | TN: {tn:,}")

    result = {
        "model": model_name,
        "feature_set": "Without Amount and Amount Ratios",
        "threshold": THRESHOLD,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "false_positive_rate": fpr,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn)
    }

    return result, probabilities, predictions


# ============================================================
# 7. MAIN EXPERIMENT
# ============================================================

def main():

    train_df, validation_df = load_data()

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        preprocessor,
        feature_names,
        selected_features
    ) = prepare_features(
        train_df,
        validation_df
    )

    models = create_models()

    results = []

    for model_name, model in models.items():

        print("\n" + "=" * 75)
        print(f"TRAINING {model_name.upper()}")
        print("=" * 75)

        model.fit(X_train, y_train)

        result, probabilities, predictions = evaluate_model(
            model,
            X_validation,
            y_validation,
            model_name
        )

        results.append(result)

        safe_name = model_name.lower().replace(" ", "_")

        # Save model together with its preprocessing configuration.
        artifact = {
            "model": model,
            "preprocessor": preprocessor,
            "selected_features": selected_features,
            "feature_names": feature_names.tolist(),
            "threshold": THRESHOLD,
            "feature_set": "Without Amount and Amount Ratios",
            "model_name": model_name
        }

        model_path = (
            MODEL_DIR /
            f"ablation_{safe_name}_without_amount.joblib"
        )

        joblib.dump(artifact, model_path)

        # Save validation predictions.
        prediction_df = pd.DataFrame({
            "actual_fraud": y_validation,
            "fraud_probability": probabilities,
            "predicted_fraud": predictions
        })

        prediction_df.to_csv(
            REPORT_DIR /
            f"ablation_{safe_name}_without_amount_predictions.csv",
            index=False
        )

        # Save feature importance.
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": model.feature_importances_
        }).sort_values(
            "importance",
            ascending=False
        )

        importance_df.to_csv(
            REPORT_DIR /
            f"ablation_{safe_name}_without_amount_importance.csv",
            index=False
        )

        print(f"\nModel saved: {model_path.name}")

    # ========================================================
    # 8. SAVE COMPARISON
    # ========================================================

    results_df = pd.DataFrame(results)

    results_path = (
        REPORT_DIR / "amount_ablation_comparison.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n\nAMOUNT ABLATION COMPARISON")
    print("=" * 110)

    display_columns = [
        "model",
        "precision",
        "recall",
        "f1_score",
        "pr_auc",
        "roc_auc",
        "false_positive_rate"
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nResults saved:")
    print(results_path)

    print("\nAMOUNT ABLATION EXPERIMENT COMPLETED.")


if __name__ == "__main__":
    main()
