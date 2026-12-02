from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = Path(
    "data/modeling/tx_2024_severity_noaa_modeling.parquet"
)

MODEL_FILE = Path(
    "outputs/checkpoint2/models/xgboost_severity_noaa_log.joblib"
)

OUTPUT_DIR = Path(
    "outputs/checkpoint2/shap_noaa"
)

OUTPUT_DIR.mkdir(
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

    # Same fields removed during model training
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
        columns=["totalClaimPayment"]
    )

    print("=" * 72)
    print("CHECKPOINT 2 — NOAA + XGBOOST SHAP")
    print("=" * 72)

    print(
        f"\nRows:     {len(X):,}"
    )

    print(
        f"Features: {X.shape[1]}"
    )

    return X


# ============================================================
# RECREATE SAME TEST SPLIT
# ============================================================

def recreate_test_split(X):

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


# ============================================================
# CALCULATE SHAP
# ============================================================

def calculate_shap(X_test):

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


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def feature_importance(
    shap_values,
    feature_names,
):

    mean_abs_shap = np.abs(
        shap_values.values
    ).mean(axis=0)

    importance = pd.DataFrame(
        {
            "feature":
                feature_names,

            "mean_abs_shap":
                mean_abs_shap,
        }
    )

    importance = (
        importance.sort_values(
            "mean_abs_shap",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    output = (
        OUTPUT_DIR
        / "severity_noaa_shap_importance.csv"
    )

    importance.to_csv(
        output,
        index=False,
    )

    print("\n" + "=" * 72)
    print("TOP SHAP DRIVERS — NOAA MODEL")
    print("=" * 72)

    print(
        importance
        .head(20)
        .to_string(
            index=False
        )
    )

    return importance


# ============================================================
# IDENTIFY NOAA DRIVERS
# ============================================================

def analyze_noaa_features(
    importance,
):

    noaa_terms = [
        "noaa_",
        "unique_event_types",
        "flood_event_count",
        "flash_flood_count",
        "heavy_rain_count",
        "thunderstorm_count",
        "hail_count",
        "tornado_count",
        "tropical_event_count",
    ]

    mask = importance[
        "feature"
    ].apply(
        lambda feature:
        any(
            term in feature
            for term in noaa_terms
        )
    )

    noaa_importance = (
        importance[
            mask
        ]
        .copy()
        .reset_index(drop=True)
    )

    output = (
        OUTPUT_DIR
        / "noaa_feature_shap_importance.csv"
    )

    noaa_importance.to_csv(
        output,
        index=False,
    )

    print("\n" + "=" * 72)
    print("NOAA-SPECIFIC SHAP DRIVERS")
    print("=" * 72)

    if noaa_importance.empty:

        print(
            "No NOAA features found."
        )

    else:

        print(
            noaa_importance
            .head(15)
            .to_string(
                index=False
            )
        )

        top_noaa = (
            noaa_importance.iloc[0]
        )

        overall_rank = (
            importance.index[
                importance["feature"]
                == top_noaa["feature"]
            ][0]
            + 1
        )

        print(
            f"\nTop NOAA feature: "
            f"{top_noaa['feature']}"
        )

        print(
            f"Overall SHAP rank: "
            f"{overall_rank}"
        )

        print(
            f"Mean |SHAP|: "
            f"{top_noaa['mean_abs_shap']:.4f}"
        )

    return noaa_importance


# ============================================================
# SHAP SUMMARY PLOT
# ============================================================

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
        max_display=20,
        show=False,
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "severity_noaa_shap_summary.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"\nSaved SHAP summary → "
        f"{output}"
    )


# ============================================================
# TOP-15 IMPORTANCE PLOT
# ============================================================

def create_importance_plot(
    importance,
):

    top = (
        importance
        .head(15)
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

    plt.ylabel(
        "Feature"
    )

    plt.title(
        "Top Drivers of Claim Severity — NOAA + XGBoost"
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "severity_noaa_shap_top15.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved importance plot → "
        f"{output}"
    )


# ============================================================
# NOAA-ONLY PLOT
# ============================================================

def create_noaa_plot(
    noaa_importance,
):

    if noaa_importance.empty:
        return

    top = (
        noaa_importance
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
        "NOAA Feature"
    )

    plt.title(
        "NOAA Hazard Feature Importance"
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "noaa_shap_top10.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved NOAA plot → "
        f"{output}"
    )


# ============================================================
# MAIN
# ============================================================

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

    noaa_importance = (
        analyze_noaa_features(
            importance
        )
    )

    create_summary_plot(
        shap_values,
        X_transformed,
        feature_names,
    )

    create_importance_plot(
        importance
    )

    create_noaa_plot(
        noaa_importance
    )

    print(
        "\n✓ NOAA-enhanced SHAP analysis complete."
    )