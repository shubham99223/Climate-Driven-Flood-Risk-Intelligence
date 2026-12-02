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
    "outputs/checkpoint2/severity"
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
    print("CHECKPOINT 2 — CLAIM SEVERITY MODEL")
    print("=" * 72)

    print(
        f"\nDataset rows:     {len(df):,}"
    )

    print(
        f"Dataset columns:  {len(df.columns):,}"
    )

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df):

    target = "totalClaimPayment"

    # --------------------------------------------------------
    # Remove fields with very high missingness
    # --------------------------------------------------------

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

    print("\nDropped high-missingness fields:")

    for col in existing_drop:
        print(
            f"  - {col}"
        )

    # --------------------------------------------------------
    # Separate target
    # --------------------------------------------------------

    X = df.drop(
        columns=[target]
    )

    y = df[target].astype(float)

    # --------------------------------------------------------
    # Identify categorical / numeric columns
    # --------------------------------------------------------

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
        f"\nFinal raw features: "
        f"{X.shape[1]}"
    )

    print(
        f"Categorical features: "
        f"{len(categorical_features)}"
    )

    print(
        f"Numeric features: "
        f"{len(numeric_features)}"
    )

    print("\nCategorical:")
    for col in categorical_features:
        print(
            f"  - {col}"
        )

    print("\nNumeric:")
    for col in numeric_features:
        print(
            f"  - {col}"
        )

    return (
        X,
        y,
        categorical_features,
        numeric_features,
    )


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

def create_split(X, y):

    """
    Checkpoint 2 baseline split.

    The current modeling dataset contains Texas 2024 claims
    only, so a true time-based train/test split is not yet
    possible.

    We therefore use a deterministic holdout split for this
    prototype and explicitly document this limitation.

    The final project will use multi-year data and strict
    time-based validation.
    """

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

    y_train = y.iloc[
        train_idx
    ].copy()

    y_test = y.iloc[
        test_idx
    ].copy()

    print("\n" + "=" * 72)
    print("TRAIN / TEST SPLIT")
    print("=" * 72)

    print(
        f"Training rows: "
        f"{len(X_train):,}"
    )

    print(
        f"Testing rows:  "
        f"{len(X_test):,}"
    )

    print(
        "Split:         80% / 20%"
    )

    print(
        "Validation:    Deterministic holdout "
        "(Checkpoint 2 prototype)"
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
    )


# ============================================================
# PREPROCESSOR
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

    preprocessor = ColumnTransformer(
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

    return preprocessor


# ============================================================
# METRICS
# ============================================================

def evaluate_model(
    name,
    model,
    X_test,
    y_test,
):

    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions,
        )
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    print("\n" + "-" * 72)

    print(
        f"{name}"
    )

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

    results = {
        "model": name,
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }

    prediction_df = pd.DataFrame(
        {
            "actual": y_test.values,
            "predicted": predictions,
            "absolute_error": np.abs(
                y_test.values
                - predictions
            ),
        }
    )

    return (
        results,
        prediction_df,
    )


# ============================================================
# RANDOM FOREST BASELINE
# ============================================================

def train_random_forest(
    preprocessor,
    X_train,
    y_train,
):

    print("\n" + "=" * 72)
    print("TRAINING RANDOM FOREST BASELINE")
    print("=" * 72)

    model = RandomForestRegressor(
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
                model,
            ),
        ]
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    print(
        "Random Forest training complete."
    )

    return pipeline


# ============================================================
# XGBOOST
# ============================================================

def train_xgboost(
    preprocessor,
    X_train,
    y_train,
):

    print("\n" + "=" * 72)
    print("TRAINING XGBOOST")
    print("=" * 72)

    model = XGBRegressor(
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
                model,
            ),
        ]
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    print(
        "XGBoost training complete."
    )

    return pipeline


# ============================================================
# SAVE RESULTS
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
    print("MODEL COMPARISON")
    print("=" * 72)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "MAE": lambda x: (
                    f"${x:,.2f}"
                ),
                "RMSE": lambda x: (
                    f"${x:,.2f}"
                ),
                "R2": lambda x: (
                    f"{x:.4f}"
                ),
            },
        )
    )

    results_file = (
        OUTPUT_DIR
        / "severity_model_comparison.csv"
    )

    results_df.to_csv(
        results_file,
        index=False,
    )

    print(
        f"\nSaved comparison → "
        f"{results_file}"
    )

    # --------------------------------------------------------
    # Save prediction files
    # --------------------------------------------------------

    for name, prediction_df in predictions.items():

        safe_name = (
            name.lower()
            .replace(" ", "_")
        )

        file = (
            OUTPUT_DIR
            / f"{safe_name}_predictions.csv"
        )

        prediction_df.to_csv(
            file,
            index=False,
        )

    # --------------------------------------------------------
    # Save models
    # --------------------------------------------------------

    for name, model in models.items():

        safe_name = (
            name.lower()
            .replace(" ", "_")
        )

        model_file = (
            MODEL_DIR
            / f"{safe_name}_severity.joblib"
        )

        joblib.dump(
            model,
            model_file,
        )

        print(
            f"Saved model → "
            f"{model_file}"
        )

    # --------------------------------------------------------
    # Save metrics JSON
    # --------------------------------------------------------

    metrics_file = (
        OUTPUT_DIR
        / "severity_metrics.json"
    )

    with open(
        metrics_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )

    print(
        f"Saved metrics → "
        f"{metrics_file}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    df = load_data()

    (
        X,
        y,
        categorical_features,
        numeric_features,
    ) = prepare_features(
        df
    )

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = create_split(
        X,
        y,
    )

    # Separate preprocessors so each fitted pipeline
    # owns its own preprocessing state.

    rf_preprocessor = build_preprocessor(
        categorical_features,
        numeric_features,
    )

    xgb_preprocessor = build_preprocessor(
        categorical_features,
        numeric_features,
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    rf_model = train_random_forest(
        rf_preprocessor,
        X_train,
        y_train,
    )

    (
        rf_results,
        rf_predictions,
    ) = evaluate_model(
        "Random Forest",
        rf_model,
        X_test,
        y_test,
    )

    # --------------------------------------------------------
    # XGBoost
    # --------------------------------------------------------

    xgb_model = train_xgboost(
        xgb_preprocessor,
        X_train,
        y_train,
    )

    (
        xgb_results,
        xgb_predictions,
    ) = evaluate_model(
        "XGBoost",
        xgb_model,
        X_test,
        y_test,
    )

    # --------------------------------------------------------
    # Save everything
    # --------------------------------------------------------

    save_results(
        results=[
            rf_results,
            xgb_results,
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
        "\n✓ Severity modeling complete."
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "These are Checkpoint 2 prototype results "
        "using a within-2024 holdout."
    )

    print(
        "The final project will replace this with "
        "strict multi-year time-based validation."
    )