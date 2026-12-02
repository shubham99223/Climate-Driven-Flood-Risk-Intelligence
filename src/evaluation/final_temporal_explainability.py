from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_FILE = Path(
    "data/modeling/tx_2020_2023_train.parquet"
)

TEST_FILE = Path(
    "data/modeling/tx_2024_test.parquet"
)

MODEL_FILE = Path(
    "outputs/final/models/temporal_noaa_severity_xgboost.joblib"
)

PREDICTIONS_FILE = Path(
    "outputs/final/temporal_severity/temporal_2024_predictions.csv"
)

OUTPUT_DIR = Path(
    "outputs/final/explainability"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD MODELING DATA
# ============================================================

def load_data():

    train = pd.read_parquet(
        TRAIN_FILE
    )

    test = pd.read_parquet(
        TEST_FILE
    )

    print("=" * 72)
    print("FINAL — TEMPORAL MODEL EXPLAINABILITY")
    print("=" * 72)

    print(
        f"\nTraining county-years: "
        f"{len(train):,}"
    )

    print(
        f"2024 county-years:     "
        f"{len(test):,}"
    )

    return train, test


# ============================================================
# RECREATE MODEL FEATURES
# ============================================================

def prepare_test_features(
    train,
    test,
):

    target = "average_claim_payment"

    # Must exactly match the exclusions used
    # during temporal model training.
    leakage_columns = [
        "total_claim_payment",
        "average_claim_payment",
        "median_claim_payment",
        "max_claim_payment",
        "payment_known_claims",
        "payment_known_rate",
        "log_average_claim_payment",
        "claim_count",
        "mean_event_magnitude",
        "max_event_magnitude",
    ]

    # Same filtering used during training.
    train = train.dropna(
        subset=[target]
    ).copy()

    test = test.dropna(
        subset=[target]
    ).copy()

    feature_columns = [
        column
        for column in train.columns
        if column not in leakage_columns
    ]

    X_test = test[
        feature_columns
    ].copy()

    print(
        f"Usable 2024 rows:      "
        f"{len(X_test):,}"
    )

    print(
        f"Raw model features:    "
        f"{len(feature_columns):,}"
    )

    return (
        X_test,
        test,
    )


# ============================================================
# SHAP
# ============================================================

def calculate_shap(
    X_test,
):

    pipeline = joblib.load(
        MODEL_FILE
    )

    preprocessor = (
        pipeline.named_steps[
            "preprocessor"
        ]
    )

    model = (
        pipeline.named_steps[
            "model"
        ]
    )

    X_transformed = (
        preprocessor.transform(
            X_test
        )
    )

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    print(
        f"Transformed features:  "
        f"{len(feature_names):,}"
    )

    explainer = shap.TreeExplainer(
        model
    )

    shap_values = explainer(
        X_transformed
    )

    importance = pd.DataFrame(
        {
            "feature":
                feature_names,

            "mean_abs_shap":
                np.abs(
                    shap_values.values
                ).mean(axis=0),
        }
    )

    importance = (
        importance.sort_values(
            "mean_abs_shap",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    return (
        shap_values,
        X_transformed,
        feature_names,
        importance,
    )


# ============================================================
# SHAP SUMMARY
# ============================================================

def summarize_shap(
    importance,
):

    print("\n" + "=" * 72)
    print("FINAL TEMPORAL SHAP DRIVERS")
    print("=" * 72)

    print(
        importance
        .head(15)
        .to_string(
            index=False
        )
    )

    importance.to_csv(
        OUTPUT_DIR
        / "temporal_shap_importance.csv",
        index=False,
    )


# ============================================================
# SHAP PLOTS
# ============================================================

def create_shap_plots(
    shap_values,
    X_transformed,
    feature_names,
    importance,
):

    # Full SHAP summary
    plt.figure()

    shap.summary_plot(
        shap_values.values,
        X_transformed,
        feature_names=feature_names,
        max_display=15,
        show=False,
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "temporal_shap_summary.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"\nSaved → {output}"
    )

    # Top feature importance
    top = (
        importance
        .head(12)
        .sort_values(
            "mean_abs_shap"
        )
    )

    plt.figure(
        figsize=(10, 7)
    )

    plt.barh(
        top["feature"],
        top["mean_abs_shap"],
    )

    plt.xlabel(
        "Mean |SHAP value|"
    )

    plt.title(
        "Final Temporal Model — Top SHAP Drivers"
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "temporal_shap_top12.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved → {output}"
    )


# ============================================================
# ERROR / UNCERTAINTY ANALYSIS
# ============================================================

def analyze_prediction_errors():

    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        dtype={
            "countyCode": str,
        },
    )

    predictions[
        "countyCode"
    ] = (
        predictions[
            "countyCode"
        ]
        .astype(str)
        .str.zfill(5)
    )

    predictions[
        "signed_error"
    ] = (
        predictions[
            "model_prediction"
        ]
        -
        predictions[
            "actual_severity"
        ]
    )

    predictions[
        "absolute_error"
    ] = np.abs(
        predictions[
            "signed_error"
        ]
    )

    predictions[
        "absolute_percentage_error"
    ] = (
        predictions[
            "absolute_error"
        ]
        /
        predictions[
            "actual_severity"
        ].replace(
            0,
            np.nan,
        )
        * 100
    )

    absolute_errors = (
        predictions[
            "absolute_error"
        ]
        .dropna()
    )

    error_summary = {
        "n_test_counties":
            int(
                len(predictions)
            ),

        "median_absolute_error":
            float(
                absolute_errors.median()
            ),

        "p75_absolute_error":
            float(
                absolute_errors.quantile(
                    0.75
                )
            ),

        "p90_absolute_error":
            float(
                absolute_errors.quantile(
                    0.90
                )
            ),

        "p95_absolute_error":
            float(
                absolute_errors.quantile(
                    0.95
                )
            ),

        "mean_signed_error":
            float(
                predictions[
                    "signed_error"
                ].mean()
            ),
    }

    print("\n" + "=" * 72)
    print("2024 OUT-OF-TIME ERROR DISTRIBUTION")
    print("=" * 72)

    print(
        f"Test counties:            "
        f"{error_summary['n_test_counties']:,}"
    )

    print(
        f"Median absolute error:    "
        f"${error_summary['median_absolute_error']:,.2f}"
    )

    print(
        f"75th percentile error:    "
        f"${error_summary['p75_absolute_error']:,.2f}"
    )

    print(
        f"90th percentile error:    "
        f"${error_summary['p90_absolute_error']:,.2f}"
    )

    print(
        f"95th percentile error:    "
        f"${error_summary['p95_absolute_error']:,.2f}"
    )

    print(
        f"Mean signed error:        "
        f"${error_summary['mean_signed_error']:,.2f}"
    )

    print(
        "\nNOTE:"
    )

    print(
        "These values describe empirical errors on the "
        "held-out 2024 test set."
    )

    print(
        "They are not formal predictive confidence intervals."
    )

    predictions.to_csv(
        OUTPUT_DIR
        / "temporal_2024_error_analysis.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR
        / "temporal_error_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            error_summary,
            file,
            indent=2,
        )

    return (
        predictions,
        error_summary,
    )


# ============================================================
# ERROR PLOT
# ============================================================

def create_error_plot(
    predictions,
):

    errors = (
        predictions[
            "absolute_error"
        ]
        .dropna()
    )

    plt.figure(
        figsize=(9, 6)
    )

    plt.hist(
        errors,
        bins=20,
    )

    plt.xlabel(
        "Absolute Prediction Error ($)"
    )

    plt.ylabel(
        "Number of 2024 County-Years"
    )

    plt.title(
        "Out-of-Time Severity Prediction Errors — 2024"
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "temporal_error_distribution.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"\nSaved → {output}"
    )


# ============================================================
# LARGEST ERRORS
# ============================================================

def show_largest_errors(
    predictions,
):

    largest = (
        predictions.sort_values(
            "absolute_error",
            ascending=False,
        )
        .head(10)
    )

    print("\n" + "=" * 72)
    print("LARGEST 2024 SEVERITY ERRORS")
    print("=" * 72)

    print(
        largest[
            [
                "countyCode",
                "actual_severity",
                "model_prediction",
                "absolute_error",
            ]
        ].to_string(
            index=False,
            formatters={
                "actual_severity":
                    lambda x:
                    f"${x:,.2f}",

                "model_prediction":
                    lambda x:
                    f"${x:,.2f}",

                "absolute_error":
                    lambda x:
                    f"${x:,.2f}",
            },
        )
    )

    largest.to_csv(
        OUTPUT_DIR
        / "largest_temporal_errors.csv",
        index=False,
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    train, test = load_data()

    (
        X_test,
        test_filtered,
    ) = prepare_test_features(
        train,
        test,
    )

    (
        shap_values,
        X_transformed,
        feature_names,
        importance,
    ) = calculate_shap(
        X_test
    )

    summarize_shap(
        importance
    )

    create_shap_plots(
        shap_values,
        X_transformed,
        feature_names,
        importance,
    )

    (
        predictions,
        error_summary,
    ) = analyze_prediction_errors()

    create_error_plot(
        predictions
    )

    show_largest_errors(
        predictions
    )

    print("\n" + "=" * 72)
    print("FINAL EXPLAINABILITY ANALYSIS COMPLETE")
    print("=" * 72)

    print(
        "\n✓ SHAP calculated on unseen 2024 data."
    )

    print(
        "✓ Out-of-time error distribution quantified."
    )

    print(
        "✓ Largest model errors identified."
    )

    print(
        "✓ No 2024 data used for model fitting."
    )