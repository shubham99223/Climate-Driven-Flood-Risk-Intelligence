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
from xgboost import XGBRegressor


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_FILE = Path(
    "data/modeling/tx_2020_2023_train.parquet"
)

TEST_FILE = Path(
    "data/modeling/tx_2024_test.parquet"
)

OUTPUT_DIR = Path(
    "outputs/final/temporal_severity"
)

MODEL_DIR = Path(
    "outputs/final/models"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    train = pd.read_parquet(TRAIN_FILE)
    test = pd.read_parquet(TEST_FILE)

    print("=" * 72)
    print("FINAL — TEMPORAL CLAIM SEVERITY MODEL")
    print("=" * 72)

    print(f"\nTraining county-years: {len(train):,}")
    print(f"Testing county-years:  {len(test):,}")

    print(
        f"Training years: "
        f"{train['year'].min()}-{train['year'].max()}"
    )

    print(
        f"Testing year:   "
        f"{test['year'].min()}"
    )

    if train["year"].max() >= test["year"].min():
        raise ValueError("Temporal leakage detected.")

    print("Temporal leakage check: PASS")

    return train, test


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_data(train, test):

    target = "average_claim_payment"

    # Only county-years with known severity can be used.
    train = train.dropna(
        subset=[target]
    ).copy()

    test = test.dropna(
        subset=[target]
    ).copy()

    # --------------------------------------------------------
    # IMPORTANT:
    # Exclude fields that directly encode the target or
    # information only known after claims occur.
    # --------------------------------------------------------

    leakage_columns = [
        "total_claim_payment",
        "average_claim_payment",
        "median_claim_payment",
        "max_claim_payment",
        "payment_known_claims",
        "payment_known_rate",
        "log_average_claim_payment",

        # Claim count is an outcome for the same year.
        # Do not use it to predict same-year severity.
        "claim_count",
    ]

    # Magnitudes were already removed earlier, but this
    # keeps the script safe if they reappear.
    leakage_columns += [
        "mean_event_magnitude",
        "max_event_magnitude",
    ]

    feature_columns = [
        column
        for column in train.columns
        if column not in leakage_columns
    ]

    X_train = train[
        feature_columns
    ].copy()

    X_test = test[
        feature_columns
    ].copy()

    y_train = (
        train[target]
        .astype(float)
    )

    y_test = (
        test[target]
        .astype(float)
    )

    # Train XGBoost on log severity because loss
    # distributions are strongly right-skewed.
    y_train_log = np.log1p(
        y_train.clip(lower=0)
    )

    categorical_features = (
        X_train.select_dtypes(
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
        column
        for column in X_train.columns
        if column not in categorical_features
    ]

    print("\n" + "=" * 72)
    print("MODELING DATA")
    print("=" * 72)

    print(
        f"Usable training rows: "
        f"{len(X_train):,}"
    )

    print(
        f"Usable 2024 test rows: "
        f"{len(X_test):,}"
    )

    print(
        f"Features:             "
        f"{len(feature_columns):,}"
    )

    print(
        f"Categorical:          "
        f"{len(categorical_features):,}"
    )

    print(
        f"Numeric:              "
        f"{len(numeric_features):,}"
    )

    print("\nFeatures used:")

    for feature in feature_columns:
        print(f"  - {feature}")

    return (
        X_train,
        X_test,
        y_train,
        y_train_log,
        y_test,
        categorical_features,
        numeric_features,
        test,
    )


# ============================================================
# BASELINE
# ============================================================

def evaluate_baseline(
    y_train,
    y_test,
):

    # Predict every 2024 county with the median
    # historical county-year severity.
    baseline_prediction = float(
        y_train.median()
    )

    predictions = np.full(
        len(y_test),
        baseline_prediction,
    )

    metrics = calculate_metrics(
        y_test,
        predictions,
    )

    print("\n" + "=" * 72)
    print("HISTORICAL MEDIAN BASELINE")
    print("=" * 72)

    print(
        f"Prediction for every county: "
        f"${baseline_prediction:,.2f}"
    )

    print_metrics(metrics)

    return (
        metrics,
        predictions,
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
# XGBOOST
# ============================================================

def train_xgboost(
    preprocessor,
    X_train,
    y_train_log,
):

    print("\n" + "=" * 72)
    print("TRAINING TEMPORAL LOG-XGBOOST")
    print("=" * 72)

    regressor = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=400,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=4,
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

    print("Training complete.")

    return pipeline


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    actual,
    predicted,
):

    mae = mean_absolute_error(
        actual,
        predicted,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted,
        )
    )

    r2 = r2_score(
        actual,
        predicted,
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }


def print_metrics(metrics):

    print(
        f"MAE:  "
        f"${metrics['MAE']:,.2f}"
    )

    print(
        f"RMSE: "
        f"${metrics['RMSE']:,.2f}"
    )

    print(
        f"R²:    "
        f"{metrics['R2']:.4f}"
    )


# ============================================================
# EVALUATE XGBOOST
# ============================================================

def evaluate_xgboost(
    model,
    X_test,
    y_test,
):

    prediction_log = model.predict(
        X_test
    )

    predictions = np.expm1(
        prediction_log
    )

    predictions = np.clip(
        predictions,
        0,
        None,
    )

    metrics = calculate_metrics(
        y_test,
        predictions,
    )

    print("\n" + "=" * 72)
    print("2024 OUT-OF-TIME XGBOOST RESULTS")
    print("=" * 72)

    print_metrics(metrics)

    return (
        metrics,
        predictions,
    )


# ============================================================
# COMPARISON
# ============================================================

def compare_models(
    baseline_metrics,
    model_metrics,
):

    comparison = pd.DataFrame(
        [
            {
                "model":
                    "Historical Median Baseline",

                **baseline_metrics,
            },
            {
                "model":
                    "Temporal NOAA Log-XGBoost",

                **model_metrics,
            },
        ]
    )

    print("\n" + "=" * 72)
    print("FINAL TEMPORAL MODEL COMPARISON")
    print("=" * 72)

    print(
        comparison.to_string(
            index=False,
            formatters={
                "MAE":
                    lambda value:
                    f"${value:,.2f}",

                "RMSE":
                    lambda value:
                    f"${value:,.2f}",

                "R2":
                    lambda value:
                    f"{value:.4f}",
            },
        )
    )

    mae_improvement = (
        baseline_metrics["MAE"]
        - model_metrics["MAE"]
    )

    mae_pct = (
        mae_improvement
        / baseline_metrics["MAE"]
        * 100
    )

    print(
        f"\nMAE improvement over baseline: "
        f"${mae_improvement:,.2f} "
        f"({mae_pct:.2f}%)"
    )

    if mae_improvement > 0:

        print(
            "✓ Temporal XGBoost beats "
            "the historical-median baseline."
        )

    else:

        print(
            "✗ Temporal XGBoost does not "
            "beat the baseline on MAE."
        )

    comparison.to_csv(
        OUTPUT_DIR
        / "temporal_model_comparison.csv",
        index=False,
    )

    return comparison


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    model,
    test_df,
    y_test,
    baseline_predictions,
    model_predictions,
    baseline_metrics,
    model_metrics,
):

    predictions = pd.DataFrame(
        {
            "countyCode":
                test_df[
                    "countyCode"
                ].values,

            "year":
                test_df[
                    "year"
                ].values,

            "actual_severity":
                y_test.values,

            "baseline_prediction":
                baseline_predictions,

            "model_prediction":
                model_predictions,
        }
    )

    predictions[
        "model_absolute_error"
    ] = np.abs(
        predictions[
            "actual_severity"
        ]
        -
        predictions[
            "model_prediction"
        ]
    )

    predictions.to_csv(
        OUTPUT_DIR
        / "temporal_2024_predictions.csv",
        index=False,
    )

    model_file = (
        MODEL_DIR
        / "temporal_noaa_severity_xgboost.joblib"
    )

    joblib.dump(
        model,
        model_file,
    )

    metrics = {
        "training_period":
            "2020-2023",

        "testing_period":
            "2024",

        "baseline":
            baseline_metrics,

        "temporal_xgboost":
            model_metrics,
    }

    with open(
        OUTPUT_DIR
        / "temporal_severity_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2,
        )

    print("\nSaved:")

    print(
        f"  Model       → {model_file}"
    )

    print(
        f"  Predictions → "
        f"{OUTPUT_DIR / 'temporal_2024_predictions.csv'}"
    )

    print(
        f"  Metrics     → "
        f"{OUTPUT_DIR / 'temporal_severity_metrics.json'}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    train, test = load_data()

    (
        X_train,
        X_test,
        y_train,
        y_train_log,
        y_test,
        categorical_features,
        numeric_features,
        test_filtered,
    ) = prepare_data(
        train,
        test,
    )

    (
        baseline_metrics,
        baseline_predictions,
    ) = evaluate_baseline(
        y_train,
        y_test,
    )

    preprocessor = build_preprocessor(
        categorical_features,
        numeric_features,
    )

    model = train_xgboost(
        preprocessor,
        X_train,
        y_train_log,
    )

    (
        model_metrics,
        model_predictions,
    ) = evaluate_xgboost(
        model,
        X_test,
        y_test,
    )

    compare_models(
        baseline_metrics,
        model_metrics,
    )

    save_outputs(
        model,
        test_filtered,
        y_test,
        baseline_predictions,
        model_predictions,
        baseline_metrics,
        model_metrics,
    )

    print("\n" + "=" * 72)
    print("FINAL TEMPORAL SEVERITY EXPERIMENT COMPLETE")
    print("=" * 72)

    print(
        "\n✓ Training used only 2020-2023."
    )

    print(
        "✓ Evaluation used only unseen 2024 data."
    )

    print(
        "✓ Same-year claim outcomes were excluded "
        "from predictors."
    )

    print(
        "✓ Final model and predictions saved."
    )