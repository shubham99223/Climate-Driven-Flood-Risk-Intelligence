from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = Path(
    "data/modeling/tx_2024_severity_modeling.parquet"
)

OUTPUT_DIR = Path(
    "outputs/checkpoint2/severity_log"
)

MODEL_DIR = Path(
    "outputs/checkpoint2/models"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    df = pd.read_parquet(
        DATA_FILE
    )

    print("=" * 72)
    print("CHECKPOINT 2 — LOG SEVERITY EXPERIMENT")
    print("=" * 72)

    print(
        f"\nDataset rows:    {len(df):,}"
    )

    print(
        f"Dataset columns: {len(df.columns):,}"
    )

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df):

    target = "totalClaimPayment"

    high_missingness = [
        "baseFloodElevation",
        "elevationDifference",
        "lowestFloorElevation",
        "lowestAdjacentGrade",
        "crsClassCode",
    ]

    existing_drop = [
        col
        for col in high_missingness
        if col in df.columns
    ]

    df = df.drop(
        columns=existing_drop
    )

    X = df.drop(
        columns=[target]
    )

    # Original dollar target
    y_original = (
        df[target]
        .astype(float)
    )

    # Log-transformed training target
    y_log = np.log1p(
        y_original
    )

    categorical_features = (
        X.select_dtypes(
            include=[
                "object",
                "string",
                "category",
            ]
        )
        .columns
        .tolist()
    )

    numeric_features = [
        col
        for col in X.columns
        if col not in categorical_features
    ]

    print(
        f"\nFeatures used:       "
        f"{X.shape[1]}"
    )

    print(
        f"Categorical features:"
        f" {len(categorical_features)}"
    )

    print(
        f"Numeric features:    "
        f"{len(numeric_features)}"
    )

    print(
        "\nTarget transformation:"
    )

    print(
        "log1p(totalClaimPayment)"
    )

    print(
        f"\nOriginal target mean:   "
        f"${y_original.mean():,.2f}"
    )

    print(
        f"Original target median: "
        f"${y_original.median():,.2f}"
    )

    return (
        X,
        y_original,
        y_log,
        categorical_features,
        numeric_features,
    )


# ============================================================
# SPLIT
# ============================================================

def create_split(
    X,
    y_original,
    y_log,
):

    # Use exactly the same deterministic
    # shuffled indices as the previous experiment.

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    indices = np.arange(
        len(X)
    )

    rng.shuffle(
        indices
    )

    split_index = int(
        len(indices) * 0.80
    )

    train_idx = indices[
        :split_index
    ]

    test_idx = indices[
        split_index:
    ]

    X_train = X.iloc[
        train_idx
    ].copy()

    X_test = X.iloc[
        test_idx
    ].copy()

    y_train_log = y_log.iloc[
        train_idx
    ].copy()

    y_test_log = y_log.iloc[
        test_idx
    ].copy()

    y_test_original = (
        y_original.iloc[
            test_idx
        ].copy()
    )

    print("\n" + "=" * 72)
    print("TRAIN / TEST SPLIT")
    print("=" * 72)

    print(
        f"Training rows: {len(X_train):,}"
    )

    print(
        f"Testing rows:  {len(X_test):,}"
    )

    print(
        "Same deterministic 80/20 split "
        "as original-target experiment."
    )

    return (
        X_train,
        X_test,
        y_train_log,
        y_test_log,
        y_test_original,
    )


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor(
    categorical_features,
    numeric_features,
):

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    name,
    pipeline,
    X_test,
    y_test_original,
):

    # Model predicts log dollars.
    predictions_log = (
        pipeline.predict(
            X_test
        )
    )

    # Convert back to dollars.
    predictions = np.expm1(
        predictions_log
    )

    # Negative dollar predictions are
    # not meaningful.
    predictions = np.clip(
        predictions,
        0,
        None,
    )

    mae = mean_absolute_error(
        y_test_original,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test_original,
            predictions,
        )
    )

    r2 = r2_score(
        y_test_original,
        predictions,
    )

    print("\n" + "-" * 72)
    print(name)
    print("-" * 72)

    print(
        f"MAE:  ${mae:,.2f}"
    )

    print(
        f"RMSE: ${rmse:,.2f}"
    )

    print(
        f"R²:    {r2:.4f}"
    )

    result = {
        "model": name,
        "target": "log1p",
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }

    predictions_df = pd.DataFrame(
        {
            "actual": (
                y_test_original.values
            ),
            "predicted": predictions,
            "absolute_error": np.abs(
                y_test_original.values
                - predictions
            ),
        }
    )

    return (
        result,
        predictions_df,
    )


# ============================================================
# RANDOM FOREST LOG MODEL
# ============================================================

def train_random_forest(
    preprocessor,
    X_train,
    y_train_log,
):

    print("\n" + "=" * 72)
    print("TRAINING RANDOM FOREST — LOG TARGET")
    print("=" * 72)

    regressor = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                regressor,
            ),
        ]
    )

    pipeline.fit(
        X_train,
        y_train_log,
    )

    return pipeline


# ============================================================
# XGBOOST LOG MODEL
# ============================================================

def train_xgboost(
    preprocessor,
    X_train,
    y_train_log,
):

    print("\n" + "=" * 72)
    print("TRAINING XGBOOST — LOG TARGET")
    print("=" * 72)

    regressor = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=5,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                regressor,
            ),
        ]
    )

    pipeline.fit(
        X_train,
        y_train_log,
    )

    return pipeline


# ============================================================
# SAVE
# ============================================================

def save_results(
    results,
    predictions,
    models,
):

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        "MAE"
    )

    print("\n" + "=" * 72)
    print("LOG-TARGET MODEL COMPARISON")
    print("=" * 72)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "MAE": lambda x:
                    f"${x:,.2f}",
                "RMSE": lambda x:
                    f"${x:,.2f}",
                "R2": lambda x:
                    f"{x:.4f}",
            },
        )
    )

    results_file = (
        OUTPUT_DIR
        / "severity_log_model_comparison.csv"
    )

    results_df.to_csv(
        results_file,
        index=False,
    )

    for name, pred_df in predictions.items():

        safe_name = (
            name.lower()
            .replace(" ", "_")
        )

        pred_df.to_csv(
            OUTPUT_DIR
            / f"{safe_name}_predictions.csv",
            index=False,
        )

    for name, model in models.items():

        safe_name = (
            name.lower()
            .replace(" ", "_")
        )

        model_file = (
            MODEL_DIR
            / f"{safe_name}_severity_log.joblib"
        )

        joblib.dump(
            model,
            model_file,
        )

        print(
            f"Saved model → {model_file}"
        )

    with open(
        OUTPUT_DIR
        / "severity_log_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    df = load_data()

    (
        X,
        y_original,
        y_log,
        categorical_features,
        numeric_features,
    ) = prepare_features(
        df
    )

    (
        X_train,
        X_test,
        y_train_log,
        y_test_log,
        y_test_original,
    ) = create_split(
        X,
        y_original,
        y_log,
    )

    rf_preprocessor = build_preprocessor(
        categorical_features,
        numeric_features,
    )

    xgb_preprocessor = build_preprocessor(
        categorical_features,
        numeric_features,
    )

    # Random Forest
    rf_model = train_random_forest(
        rf_preprocessor,
        X_train,
        y_train_log,
    )

    (
        rf_result,
        rf_predictions,
    ) = evaluate(
        "Random Forest",
        rf_model,
        X_test,
        y_test_original,
    )

    # XGBoost
    xgb_model = train_xgboost(
        xgb_preprocessor,
        X_train,
        y_train_log,
    )

    (
        xgb_result,
        xgb_predictions,
    ) = evaluate(
        "XGBoost",
        xgb_model,
        X_test,
        y_test_original,
    )

    save_results(
        results=[
            rf_result,
            xgb_result,
        ],
        predictions={
            "Random Forest":
                rf_predictions,
            "XGBoost":
                xgb_predictions,
        },
        models={
            "Random Forest":
                rf_model,
            "XGBoost":
                xgb_model,
        },
    )

    print(
        "\n✓ Log-target severity experiment complete."
    )

    print(
        "\nCompare these dollar-scale metrics "
        "with the original-target models."
    )