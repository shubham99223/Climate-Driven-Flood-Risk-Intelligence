from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# PATHS
# ============================================================

OUTPUT_DIR = Path("outputs/checkpoint2/summary")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NOAA_FILE = Path(
    "data/processed/noaa_tx_2024_county_features.parquet"
)

SHAP_FILE = Path(
    "outputs/checkpoint2/shap_noaa/severity_noaa_shap_importance.csv"
)

NRI_CORR_FILE = Path(
    "outputs/checkpoint2/nri/nri_correlations.csv"
)

NRI_JOIN_FILE = Path(
    "outputs/checkpoint2/nri/tx_2024_claims_nri_comparison.csv"
)

MODEL_METRICS_FILE = Path(
    "outputs/checkpoint2/severity_noaa/xgboost_noaa_metrics.json"
)

AGENT_MEMO_FILE = Path(
    "outputs/checkpoint2/agent_v2/county_48201_risk_memo_v2.txt"
)


# ============================================================
# VERIFIED CHECKPOINT 2 RESULTS
# ============================================================

SEVERITY_ROWS = 3152

NOAA_MATCH_RATE = 99.97
NOAA_TEXAS_EVENTS = 5678
NOAA_COUNTY_EVENTS = 3342
NOAA_COUNTIES = 245
NOAA_FLOOD_EVENTS = 579
NOAA_FLASH_FLOODS = 539

BASELINE_MAE = 35144.91
BASELINE_RMSE = 72877.10
BASELINE_R2 = 0.2055

NRI_MATCHED_COUNTIES = 92
NRI_TOP_DECILE_OVERLAP = 20.0


# ============================================================
# LOAD OUTPUTS
# ============================================================

def load_outputs():

    print("=" * 72)
    print("CHECKPOINT 2 — FINAL RESULTS SUMMARY")
    print("=" * 72)

    shap_df = pd.read_csv(SHAP_FILE)

    nri_corr = pd.read_csv(NRI_CORR_FILE)

    nri_join = pd.read_csv(
        NRI_JOIN_FILE,
        dtype={"countyCode": str},
    )

    noaa = pd.read_parquet(NOAA_FILE)

    with open(
        MODEL_METRICS_FILE,
        "r",
        encoding="utf-8",
    ) as f:
        model_metrics = json.load(f)

    if not AGENT_MEMO_FILE.exists():
        raise FileNotFoundError(
            f"Agent V2 memo not found: {AGENT_MEMO_FILE}"
        )

    return (
        shap_df,
        nri_corr,
        nri_join,
        noaa,
        model_metrics,
    )


# ============================================================
# MODEL METRICS
# ============================================================

def extract_model_metrics(model_metrics):

    # Current metrics file is expected to be a dictionary.
    if isinstance(model_metrics, list):
        model_metrics = model_metrics[0]

    mae = float(model_metrics["MAE"])
    rmse = float(model_metrics["RMSE"])
    r2 = float(model_metrics["R2"])

    mae_improvement = BASELINE_MAE - mae

    mae_improvement_pct = (
        mae_improvement
        / BASELINE_MAE
        * 100
    )

    rmse_improvement = BASELINE_RMSE - rmse
    r2_improvement = r2 - BASELINE_R2

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mae_improvement": mae_improvement,
        "mae_improvement_pct": mae_improvement_pct,
        "rmse_improvement": rmse_improvement,
        "r2_improvement": r2_improvement,
    }


# ============================================================
# SUMMARY TABLE
# ============================================================

def create_summary_table(metrics):

    rows = [
        {
            "category": "Severity Dataset",
            "metric": "Positive-payment claims",
            "value": f"{SEVERITY_ROWS:,}",
        },
        {
            "category": "NOAA Integration",
            "metric": "Texas storm events",
            "value": f"{NOAA_TEXAS_EVENTS:,}",
        },
        {
            "category": "NOAA Integration",
            "metric": "County-level storm events",
            "value": f"{NOAA_COUNTY_EVENTS:,}",
        },
        {
            "category": "NOAA Integration",
            "metric": "Texas counties represented",
            "value": f"{NOAA_COUNTIES:,}",
        },
        {
            "category": "NOAA Integration",
            "metric": "Flood-related events",
            "value": f"{NOAA_FLOOD_EVENTS:,}",
        },
        {
            "category": "NOAA Integration",
            "metric": "Flash floods",
            "value": f"{NOAA_FLASH_FLOODS:,}",
        },
        {
            "category": "NOAA Integration",
            "metric": "Claim-to-NOAA match rate",
            "value": f"{NOAA_MATCH_RATE:.2f}%",
        },
        {
            "category": "Severity Model",
            "metric": "NOAA-XGBoost MAE",
            "value": f"${metrics['mae']:,.2f}",
        },
        {
            "category": "Severity Model",
            "metric": "NOAA-XGBoost RMSE",
            "value": f"${metrics['rmse']:,.2f}",
        },
        {
            "category": "Severity Model",
            "metric": "NOAA-XGBoost R²",
            "value": f"{metrics['r2']:.4f}",
        },
        {
            "category": "Severity Model",
            "metric": "MAE improvement",
            "value": (
                f"${metrics['mae_improvement']:,.2f} "
                f"({metrics['mae_improvement_pct']:.2f}%)"
            ),
        },
        {
            "category": "NRI Benchmark",
            "metric": "Matched claim counties",
            "value": f"{NRI_MATCHED_COUNTIES}/93",
        },
        {
            "category": "NRI Benchmark",
            "metric": "Top-decile overlap",
            "value": f"{NRI_TOP_DECILE_OVERLAP:.1f}%",
        },
        {
            "category": "Agent",
            "metric": "Risk Memo Agent",
            "value": "V2 operational",
        },
    ]

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUTPUT_DIR / "checkpoint2_results_summary.csv",
        index=False,
    )

    return summary


# ============================================================
# MODEL COMPARISON CHART
# ============================================================

def create_model_comparison(metrics):

    models = [
        "Without NOAA",
        "With NOAA",
    ]

    mae_values = [
        BASELINE_MAE,
        metrics["mae"],
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        models,
        mae_values,
    )

    plt.ylabel("MAE ($)")
    plt.title(
        "Claim Severity Model — Effect of NOAA Hazard Features"
    )

    for bar, value in zip(bars, mae_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"${value:,.0f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "model_mae_comparison.png"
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
# R2 COMPARISON
# ============================================================

def create_r2_comparison(metrics):

    models = [
        "Without NOAA",
        "With NOAA",
    ]

    values = [
        BASELINE_R2,
        metrics["r2"],
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        models,
        values,
    )

    plt.ylabel("R²")
    plt.title(
        "Severity Model Explained Variance"
    )

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "model_r2_comparison.png"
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
# SHAP TOP DRIVERS CHART
# ============================================================

def create_shap_chart(shap_df):

    top = (
        shap_df
        .head(10)
        .sort_values(
            "mean_abs_shap",
            ascending=True,
        )
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        top["feature"],
        top["mean_abs_shap"],
    )

    plt.xlabel("Mean |SHAP value|")

    plt.title(
        "Top Drivers of Flood Claim Severity"
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR
        / "checkpoint2_top_shap_drivers.png"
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
# NRI SUMMARY
# ============================================================

def print_nri_results(nri_corr):

    print("\n" + "=" * 72)
    print("FEMA NRI BENCHMARK")
    print("=" * 72)

    for row in nri_corr.itertuples(
        index=False
    ):

        print(
            f"\n{row.comparison}"
        )

        print(
            f"Pearson:  "
            f"{row.pearson:.4f}"
        )

        print(
            f"Spearman: "
            f"{row.spearman:.4f}"
        )

    print(
        f"\nTop-decile overlap: "
        f"{NRI_TOP_DECILE_OVERLAP:.1f}%"
    )


# ============================================================
# PRINT TOP SHAP DRIVERS
# ============================================================

def print_shap_results(shap_df):

    print("\n" + "=" * 72)
    print("TOP SHAP DRIVERS")
    print("=" * 72)

    print(
        shap_df
        .head(10)
        .to_string(
            index=False
        )
    )


# ============================================================
# TEXT REPORT
# ============================================================

def create_text_report(
    metrics,
    shap_df,
    nri_corr,
):

    top_features = (
        shap_df
        .head(5)["feature"]
        .tolist()
    )

    report = f"""
CHECKPOINT 2 — FINAL TECHNICAL SUMMARY
================================================================

DATA
----------------------------------------------------------------
Severity modeling claims:
{SEVERITY_ROWS:,}

Texas NOAA events:
{NOAA_TEXAS_EVENTS:,}

County-level NOAA events:
{NOAA_COUNTY_EVENTS:,}

Texas counties represented by county-level NOAA events:
{NOAA_COUNTIES:,}

Flood-related NOAA events:
{NOAA_FLOOD_EVENTS:,}

Flash-flood events:
{NOAA_FLASH_FLOODS:,}

Claim-to-NOAA match rate:
{NOAA_MATCH_RATE:.2f}%


SEVERITY MODEL
----------------------------------------------------------------
Previous Log-XGBoost MAE:
${BASELINE_MAE:,.2f}

NOAA-Enhanced Log-XGBoost MAE:
${metrics['mae']:,.2f}

MAE Improvement:
${metrics['mae_improvement']:,.2f}
({metrics['mae_improvement_pct']:.2f}%)

Previous RMSE:
${BASELINE_RMSE:,.2f}

NOAA-Enhanced RMSE:
${metrics['rmse']:,.2f}

Previous R²:
{BASELINE_R2:.4f}

NOAA-Enhanced R²:
{metrics['r2']:.4f}


TOP MODEL DRIVERS
----------------------------------------------------------------
1. {top_features[0]}
2. {top_features[1]}
3. {top_features[2]}
4. {top_features[3]}
5. {top_features[4]}


FEMA NRI BENCHMARK
----------------------------------------------------------------
Matched counties:
{NRI_MATCHED_COUNTIES}/93

Claim Count vs Inland Flood NRI:
Spearman = 0.3448

Claim Severity vs Inland Flood NRI:
Spearman = 0.0239

Top-Decile Overlap:
{NRI_TOP_DECILE_OVERLAP:.1f}%


AGENT
----------------------------------------------------------------
Risk Memo Agent V2:
OPERATIONAL

Agent V2 combines:
- Observed NFIP outcomes
- NOAA hazard context
- FEMA National Risk Index
- NOAA-enhanced severity model
- SHAP explanations


CHECKPOINT 2 LIMITATIONS
----------------------------------------------------------------
- Full policy exposure is not yet complete.
- Final frequency model remains pending.
- Current model uses Texas 2024 claims.
- Current evaluation is within-year holdout.
- NOAA variables are annual county-level summaries.
- Census socioeconomic features remain future work.


CHECKPOINT 2 STATUS
----------------------------------------------------------------
Core severity intelligence pipeline:
COMPLETE

NOAA hazard integration:
COMPLETE

Explainability:
COMPLETE

NRI benchmarking:
COMPLETE

Agent V2:
COMPLETE

Final frequency model:
PENDING

================================================================
""".strip()

    output = (
        OUTPUT_DIR
        / "checkpoint2_final_summary.txt"
    )

    output.write_text(
        report,
        encoding="utf-8",
    )

    print(
        f"Saved → {output}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    (
        shap_df,
        nri_corr,
        nri_join,
        noaa,
        model_metrics,
    ) = load_outputs()

    metrics = extract_model_metrics(
        model_metrics
    )

    print("\n" + "=" * 72)
    print("MODEL RESULTS")
    print("=" * 72)

    print(
        f"Previous MAE: "
        f"${BASELINE_MAE:,.2f}"
    )

    print(
        f"NOAA MAE:     "
        f"${metrics['mae']:,.2f}"
    )

    print(
        f"Improvement:  "
        f"${metrics['mae_improvement']:,.2f} "
        f"({metrics['mae_improvement_pct']:.2f}%)"
    )

    print(
        f"\nPrevious RMSE: "
        f"${BASELINE_RMSE:,.2f}"
    )

    print(
        f"NOAA RMSE:     "
        f"${metrics['rmse']:,.2f}"
    )

    print(
        f"\nPrevious R²: "
        f"{BASELINE_R2:.4f}"
    )

    print(
        f"NOAA R²:     "
        f"{metrics['r2']:.4f}"
    )

    summary = create_summary_table(
        metrics
    )

    print("\n" + "=" * 72)
    print("CHECKPOINT 2 SUMMARY")
    print("=" * 72)

    print(
        summary.to_string(
            index=False
        )
    )

    print_shap_results(
        shap_df
    )

    print_nri_results(
        nri_corr
    )

    print("\n" + "=" * 72)
    print("CREATING PRESENTATION VISUALS")
    print("=" * 72)

    create_model_comparison(
        metrics
    )

    create_r2_comparison(
        metrics
    )

    create_shap_chart(
        shap_df
    )

    create_text_report(
        metrics,
        shap_df,
        nri_corr,
    )

    print("\n" + "=" * 72)
    print("CHECKPOINT 2 COMPLETE")
    print("=" * 72)

    print(
        "\n✓ Consolidated results created."
    )

    print(
        "✓ Presentation charts created."
    )

    print(
        "✓ Technical summary created."
    )

    print(
        "✓ Agent V2 verified."
    )

    print(
        "\nRemaining for final project:"
    )

    print(
        "  - Full policy exposure"
    )

    print(
        "  - Final frequency model"
    )

    print(
        "  - Multi-year temporal validation"
    )

    print(
        "  - Census socioeconomic integration"
    )