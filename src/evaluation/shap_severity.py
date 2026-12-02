from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


DATA_FILE = Path(
    "data/modeling/tx_2024_severity_modeling.parquet"
)

MODEL_FILE = Path(
    "outputs/checkpoint2/models/xgboost_severity_log.joblib"
)

OUTPUT_DIR = Path(
    "outputs/checkpoint2/shap"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RANDOM_STATE = 42


def load_data():

    df = pd.read_parquet(DATA_FILE)

    high_missingness = [
        "baseFloodElevation",
        "elevationDifference",
        "lowestFloorElevation",
        "lowestAdjacentGrade",
        "crsClassCode",
    ]

    df = df.drop(
        columns=[
            c for c in high_missingness
            if c in df.columns
        ]
    )

    X = df.drop(
        columns=["totalClaimPayment"]
    )

    print("=" * 70)
    print("CHECKPOINT 2 — SHAP SEVERITY EXPLANATION")
    print("=" * 70)

    print(f"Rows:     {len(X):,}")
    print(f"Features: {X.shape[1]}")

    return X


def recreate_test_split(X):

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    indices = np.arange(len(X))

    rng.shuffle(indices)

    split_index = int(
        len(indices) * 0.80
    )

    test_idx = indices[
        split_index:
    ]

    X_test = X.iloc[
        test_idx
    ].copy()

    print(
        f"Test rows: {len(X_test):,}"
    )

    return X_test


def calculate_shap(X_test):

    pipeline = joblib.load(
        MODEL_FILE
    )

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps[
        "model"
    ]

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
        f"Transformed features: "
        f"{len(feature_names):,}"
    )

    explainer = shap.TreeExplainer(
        model
    )

    shap_values = explainer(
        X_transformed
    )

    return (
        shap_values,
        X_transformed,
        feature_names,
    )


def feature_importance(
    shap_values,
    feature_names,
):

    mean_abs_shap = np.abs(
        shap_values.values
    ).mean(axis=0)

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
        }
    )

    importance = importance.sort_values(
        "mean_abs_shap",
        ascending=False,
    )

    output = (
        OUTPUT_DIR /
        "severity_shap_importance.csv"
    )

    importance.to_csv(
        output,
        index=False,
    )

    print("\n" + "=" * 70)
    print("TOP SHAP DRIVERS")
    print("=" * 70)

    print(
        importance
        .head(15)
        .to_string(
            index=False
        )
    )

    return importance


def create_summary_plot(
    shap_values,
    X_transformed,
    feature_names,
):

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
        OUTPUT_DIR /
        "severity_shap_summary.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"\nSaved SHAP summary → {output}"
    )


def create_importance_plot(
    importance,
):

    top = (
        importance
        .head(10)
        .sort_values(
            "mean_abs_shap"
        )
    )

    plt.figure(
        figsize=(9, 6)
    )

    plt.barh(
        top["feature"],
        top["mean_abs_shap"],
    )

    plt.xlabel(
        "Mean |SHAP value|"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        "Top Drivers of Claim Severity — XGBoost"
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR /
        "severity_shap_top10.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved importance plot → {output}"
    )


if __name__ == "__main__":

    X = load_data()

    X_test = recreate_test_split(
        X
    )

    (
        shap_values,
        X_transformed,
        feature_names,
    ) = calculate_shap(
        X_test
    )

    importance = feature_importance(
        shap_values,
        feature_names,
    )

    create_summary_plot(
        shap_values,
        X_transformed,
        feature_names,
    )

    create_importance_plot(
        importance
    )

    print(
        "\n✓ SHAP severity analysis complete."
    )