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

DATA_FILE = Path(
    "data/modeling/tx_2024_severity_noaa_modeling.parquet"
)

OUTPUT_DIR = Path(
    "outputs/checkpoint2/severity_noaa"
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


# Previous model result for direct comparison
BASELINE_MAE = 35144.91
BASELINE_RMSE = 72877.10
BASELINE_R2 = 0.2055


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    df = pd.read_parquet(
        DATA_FILE
    )

    print("=" * 72)
    print("CHECKPOINT 2 — NOAA-ENHANCED SEVERITY MODEL")
    print("=" * 72)

    print(
        f"\nRows:    {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns):,}"
    )

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df):

    target = "totalClaimPayment"

    # Same high-missingness fields removed
    # in the previous severity experiments.
    high_missingness = [
        "baseFloodElevation",
        "elevationDifference",
        "lowestFloorElevation",
        "lowestAdjacentGrade",
        "crsClassCode",
    ]

    df = df.drop(
        columns=[
            col
            for col in high_missingness
            if col in df.columns
        ]
    )

    X = df.drop(
        columns=[target]
    )

    y_original = (
        df[target]
        .astype(float)
    )

    # Same log target as previous
    # MAE-focused XGBoost model.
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

    noaa_features = [
        col
        for col in X.columns
        if (
            col.startswith("noaa_")
            or col.endswith("_count")
            or col in [
                "unique_event_types",
                "flood_event_count",
                "flash_flood_count",
                "heavy_rain_count",
                "thunderstorm_count",
                "hail_count",
                "tornado_count",
                "tropical_event_count",
            ]
        )
    ]

    print(
        f"\nTotal raw features: "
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

    print(
        f"NOAA-derived features: "
        f"{len(noaa_features)}"
    )

    print("\nNOAA features:")

    for col in noaa_features:
        print(
            f"  ✓ {col}"
        )

    return (
        X,
        y_original,
        y_log,
        categorical_features,
        numeric_features,
    )


# ============================================================
# SAME SPLIT AS PREVIOUS EXPERIMENTS
# ============================================================

def create_split(
    X,
    y_original,
    y_log,
):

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

    y_test_original = (
        y_original.iloc[
            test_idx
        ].copy()
    )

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
        "Split: Same deterministic "
        "80/20 split as previous models"
    )

    return (
        X_train,
        X_test,
        y_train_log,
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
# TRAIN XGBOOST
# ============================================================

def train_model(
    preprocessor,
    X_train,
    y_train_log,
):

    print("\n" + "=" * 72)
    print("TRAINING NOAA + XGBOOST — LOG TARGET")
    print("=" * 72)

    regressor = XGBRegressor(
        objective="reg:squarederror",

        # Same hyperparameters as previous
        # log-XGBoost experiment.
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

    print(
        "Training complete."
    )

    return pipeline


# ============================================================
# EVALUATE
# ============================================================

def evaluate(
    pipeline,
    X_test,
    y_test_original,
):

    predictions_log = (
        pipeline.predict(
            X_test
        )
    )

    predictions = np.expm1(
        predictions_log
    )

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

    print("\n" + "=" * 72)
    print("NOAA-ENHANCED MODEL RESULTS")
    print("=" * 72)

    print(
        f"MAE:  ${mae:,.2f}"
    )

    print(
        f"RMSE: ${rmse:,.2f}"
    )

    print(
        f"R²:    {r2:.4f}"
    )

    prediction_df = pd.DataFrame(
        {
            "actual":
                y_test_original.values,

            "predicted":
                predictions,

            "absolute_error":
                np.abs(
                    y_test_original.values
                    - predictions
                ),
        }
    )

    metrics = {
        "model":
            "NOAA + Log-XGBoost",

        "MAE":
            float(mae),

        "RMSE":
            float(rmse),

        "R2":
            float(r2),
    }

    return (
        metrics,
        prediction_df,
    )


# ============================================================
# COMPARE WITH PREVIOUS MODEL
# ============================================================

def compare_models(
    metrics,
):

    new_mae = metrics[
        "MAE"
    ]

    new_rmse = metrics[
        "RMSE"
    ]

    new_r2 = metrics[
        "R2"
    ]

    mae_change = (
        BASELINE_MAE
        - new_mae
    )

    mae_pct = (
        mae_change
        / BASELINE_MAE
        * 100
    )

    rmse_change = (
        BASELINE_RMSE
        - new_rmse
    )

    r2_change = (
        new_r2
        - BASELINE_R2
    )

    print("\n" + "=" * 72)
    print("COMPARISON WITH PREVIOUS LOG-XGBOOST")
    print("=" * 72)

    print(
        f"{'Metric':<15}"
        f"{'Without NOAA':>18}"
        f"{'With NOAA':>18}"
        f"{'Change':>18}"
    )

    print("-" * 72)

    print(
        f"{'MAE':<15}"
        f"${BASELINE_MAE:>17,.2f}"
        f"${new_mae:>17,.2f}"
        f"${mae_change:>17,.2f}"
    )

    print(
        f"{'RMSE':<15}"
        f"${BASELINE_RMSE:>17,.2f}"
        f"${new_rmse:>17,.2f}"
        f"${rmse_change:>17,.2f}"
    )

    print(
        f"{'R²':<15}"
        f"{BASELINE_R2:>18.4f}"
        f"{new_r2:>18.4f}"
        f"{r2_change:>18.4f}"
    )

    print(
        f"\nMAE improvement: "
        f"{mae_pct:.2f}%"
    )

    if mae_change > 0:

        print(
            "✓ NOAA features improved MAE."
        )

    else:

        print(
            "✗ NOAA features did not "
            "improve MAE."
        )

    if new_r2 > BASELINE_R2:

        print(
            "✓ NOAA features improved R²."
        )

    else:

        print(
            "✗ NOAA features did not "
            "improve R²."
        )

    comparison = pd.DataFrame(
        [
            {
                "model":
                    "Log-XGBoost without NOAA",
                "MAE":
                    BASELINE_MAE,
                "RMSE":
                    BASELINE_RMSE,
                "R2":
                    BASELINE_R2,
            },
            {
                "model":
                    "Log-XGBoost with NOAA",
                "MAE":
                    new_mae,
                "RMSE":
                    new_rmse,
                "R2":
                    new_r2,
            },
        ]
    )

    comparison.to_csv(
        OUTPUT_DIR
        / "noaa_model_comparison.csv",
        index=False,
    )


# ============================================================
# SAVE
# ============================================================

def save_outputs(
    pipeline,
    metrics,
    predictions,
):

    model_file = (
        MODEL_DIR
        / "xgboost_severity_noaa_log.joblib"
    )

    joblib.dump(
        pipeline,
        model_file,
    )

    predictions.to_csv(
        OUTPUT_DIR
        / "xgboost_noaa_predictions.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR
        / "xgboost_noaa_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2,
        )

    print(
        f"\nSaved model → "
        f"{model_file}"
    )

    print(
        f"Saved metrics → "
        f"{OUTPUT_DIR / 'xgboost_noaa_metrics.json'}"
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
        y_test_original,
    ) = create_split(
        X,
        y_original,
        y_log,
    )

    preprocessor = build_preprocessor(
        categorical_features,
        numeric_features,
    )

    model = train_model(
        preprocessor,
        X_train,
        y_train_log,
    )

    (
        metrics,
        predictions,
    ) = evaluate(
        model,
        X_test,
        y_test_original,
    )

    compare_models(
        metrics
    )

    save_outputs(
        model,
        metrics,
        predictions,
    )

    print(
        "\n✓ NOAA-enhanced severity experiment complete."
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "This experiment tests whether county-level "
        "2024 NOAA hazard context improves severity "
        "prediction under the same prototype holdout."
    )