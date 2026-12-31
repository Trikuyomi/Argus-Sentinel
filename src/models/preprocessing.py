
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, save_npz
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. FEATURE DEFINITIONS
# --------------------------------------------------

NUMERIC_FEATURES = [
    "step",
    "amount",
    "customer_previous_txn_count",
    "customer_previous_avg_amount",
    "customer_previous_max_amount",
    "merchant_previous_txn_count",
    "merchant_previous_avg_amount",
    "customer_merchant_previous_txn_count",
    "customer_merchant_previous_avg_amount",
    "amount_vs_customer_previous_avg",
    "amount_vs_merchant_previous_avg"
]

CATEGORICAL_FEATURES = [
    "age",
    "gender",
    "category"
]

TARGET_COLUMN = "fraud"

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------
# 3. LOAD DATASETS
# --------------------------------------------------

def load_datasets():

    print("\nLOADING TEMPORAL DATASETS")
    print("=" * 60)

    train_path = DATA_DIR / "transactions_train.csv"
    validation_path = DATA_DIR / "transactions_validation.csv"
    test_path = DATA_DIR / "transactions_test.csv"

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    print(f"Training dataset:   {train_df.shape}")
    print(f"Validation dataset: {validation_df.shape}")
    print(f"Test dataset:       {test_df.shape}")

    return train_df, validation_df, test_df


# --------------------------------------------------
# 4. VALIDATE INPUT FEATURES
# --------------------------------------------------

def validate_features(train_df, validation_df, test_df):

    print("\nVALIDATING INPUT FEATURES")
    print("=" * 60)

    for dataset_name, df in [
        ("Training", train_df),
        ("Validation", validation_df),
        ("Test", test_df)
    ]:

        missing_features = [
            feature
            for feature in ALL_FEATURES + [TARGET_COLUMN]
            if feature not in df.columns
        ]

        if missing_features:
            raise ValueError(
                f"{dataset_name} dataset is missing columns: "
                f"{missing_features}"
            )

        missing_values = df[ALL_FEATURES].isnull().sum().sum()

        if missing_values > 0:
            raise ValueError(
                f"{dataset_name} dataset contains "
                f"{missing_values} missing feature values."
            )

        print(
            f"{dataset_name} dataset: "
            "all required features present, no missing values."
        )


# --------------------------------------------------
# 5. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

def separate_features(train_df, validation_df, test_df):

    X_train = train_df[ALL_FEATURES].copy()
    y_train = train_df[TARGET_COLUMN].copy()

    X_validation = validation_df[ALL_FEATURES].copy()
    y_validation = validation_df[TARGET_COLUMN].copy()

    X_test = test_df[ALL_FEATURES].copy()
    y_test = test_df[TARGET_COLUMN].copy()

    print("\nFEATURE AND TARGET SEPARATION")
    print("=" * 60)

    print(f"Training features:   {X_train.shape}")
    print(f"Training target:     {y_train.shape}")

    print(f"Validation features: {X_validation.shape}")
    print(f"Validation target:   {y_validation.shape}")

    print(f"Test features:       {X_test.shape}")
    print(f"Test target:         {y_test.shape}")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    )


# --------------------------------------------------
# 6. CREATE PREPROCESSING PIPELINE
# --------------------------------------------------

def create_preprocessor():

    numeric_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


# --------------------------------------------------
# 7. FIT ON TRAINING DATA AND TRANSFORM ALL SETS
# --------------------------------------------------

def transform_datasets(
    preprocessor,
    X_train,
    X_validation,
    X_test
):

    print("\nFITTING PREPROCESSING PIPELINE")
    print("=" * 60)

    # Fit ONLY on training data.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the already-fitted transformer to other datasets.
    X_validation_processed = preprocessor.transform(X_validation)
    X_test_processed = preprocessor.transform(X_test)

    print("Preprocessing fitted on training data only.")
    print("Validation and test data transformed successfully.")

    # Convert dense arrays to CSR sparse matrices.
    # This ensures compatibility with scipy.sparse.save_npz().
    X_train_processed = csr_matrix(X_train_processed)
    X_validation_processed = csr_matrix(X_validation_processed)
    X_test_processed = csr_matrix(X_test_processed)

    print("\nTRANSFORMED DATASET SHAPES")
    print("=" * 60)

    print(f"Training:   {X_train_processed.shape}")
    print(f"Validation: {X_validation_processed.shape}")
    print(f"Test:       {X_test_processed.shape}")

    return (
        X_train_processed,
        X_validation_processed,
        X_test_processed
    )


# --------------------------------------------------
# 8. SAVE TRANSFORMED DATASETS
# --------------------------------------------------

def save_processed_data(
    X_train_processed,
    y_train,
    X_validation_processed,
    y_validation,
    X_test_processed,
    y_test,
    preprocessor
):

    print("\nSAVING PREPROCESSED DATA")
    print("=" * 60)

    # Save feature matrices.
    save_npz(
        DATA_DIR / "X_train_processed.npz",
        X_train_processed
    )

    save_npz(
        DATA_DIR / "X_validation_processed.npz",
        X_validation_processed
    )

    save_npz(
        DATA_DIR / "X_test_processed.npz",
        X_test_processed
    )

    # Save target arrays.
    np.save(
        DATA_DIR / "y_train.npy",
        y_train.to_numpy()
    )

    np.save(
        DATA_DIR / "y_validation.npy",
        y_validation.to_numpy()
    )

    np.save(
        DATA_DIR / "y_test.npy",
        y_test.to_numpy()
    )

    # Save fitted preprocessing pipeline.
    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib"
    )

    # Retrieve transformed feature names.
    feature_names = preprocessor.get_feature_names_out()

    feature_names_df = pd.DataFrame({
        "feature_name": feature_names
    })

    feature_names_df.to_csv(
        DATA_DIR / "processed_feature_names.csv",
        index=False
    )

    print("Saved all transformed feature matrices.")
    print("Saved all target arrays.")
    print("Saved fitted preprocessing pipeline.")
    print("Saved transformed feature names.")


# --------------------------------------------------
# 9. VERIFY SAVED DATA
# --------------------------------------------------

def verify_saved_data():

    print("\nVERIFYING SAVED DATA")
    print("=" * 60)

    from scipy.sparse import load_npz

    X_train = load_npz(
        DATA_DIR / "X_train_processed.npz"
    )

    X_validation = load_npz(
        DATA_DIR / "X_validation_processed.npz"
    )

    X_test = load_npz(
        DATA_DIR / "X_test_processed.npz"
    )

    y_train = np.load(DATA_DIR / "y_train.npy")
    y_validation = np.load(DATA_DIR / "y_validation.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    expected_shapes = {
        "Training": (392733, 38),
        "Validation": (101793, 38),
        "Test": (100117, 38)
    }

    actual_shapes = {
        "Training": X_train.shape,
        "Validation": X_validation.shape,
        "Test": X_test.shape
    }

    for dataset_name, expected_shape in expected_shapes.items():

        actual_shape = actual_shapes[dataset_name]

        if actual_shape != expected_shape:
            raise ValueError(
                f"{dataset_name} shape mismatch. "
                f"Expected {expected_shape}, got {actual_shape}"
            )

        print(
            f"{dataset_name}: {actual_shape} - PASSED"
        )

    if len(y_train) != X_train.shape[0]:
        raise ValueError("Training target length mismatch.")

    if len(y_validation) != X_validation.shape[0]:
        raise ValueError("Validation target length mismatch.")

    if len(y_test) != X_test.shape[0]:
        raise ValueError("Test target length mismatch.")

    print("\nTARGET ARRAY VERIFICATION")
    print("-" * 60)

    print(f"Training targets:   {y_train.shape}")
    print(f"Validation targets: {y_validation.shape}")
    print(f"Test targets:       {y_test.shape}")

    print("\nALL PREPROCESSING VALIDATION CHECKS PASSED.")


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    train_df, validation_df, test_df = load_datasets()

    validate_features(
        train_df,
        validation_df,
        test_df
    )

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test
    ) = separate_features(
        train_df,
        validation_df,
        test_df
    )

    preprocessor = create_preprocessor()

    (
        X_train_processed,
        X_validation_processed,
        X_test_processed
    ) = transform_datasets(
        preprocessor,
        X_train,
        X_validation,
        X_test
    )

    save_processed_data(
        X_train_processed,
        y_train,
        X_validation_processed,
        y_validation,
        X_test_processed,
        y_test,
        preprocessor
    )

    verify_saved_data()


if __name__ == "__main__":
    main()
