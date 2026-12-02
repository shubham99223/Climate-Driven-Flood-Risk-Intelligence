from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


# ============================================================
# PATHS
# ============================================================

TEMPORAL_PREDICTIONS = Path(
    "outputs/final/temporal_severity/temporal_2024_predictions.csv"
)

TEMPORAL_METRICS = Path(
    "outputs/final/temporal_severity/temporal_severity_metrics.json"
)

SHAP_FILE = Path(
    "outputs/final/explainability/temporal_shap_importance.csv"
)

ERROR_FILE = Path(
    "outputs/final/explainability/temporal_error_summary.json"
)

NOAA_FILE = Path(
    "data/processed/noaa_tx_2020_2024_county_year_features.parquet"
)

CLAIMS_FILE = Path(
    "data/processed/nfip_claims_county_year_tx_2020_2024.parquet"
)

NRI_FILE = Path(
    "outputs/checkpoint2/nri/tx_2024_claims_nri_comparison.csv"
)

OUTPUT_DIR = Path(
    "outputs/final/agent_v3"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# HELPERS
# ============================================================

def normalize_fips(series):

    return (
        series.astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(5)
    )


def safe_float(value):

    if pd.isna(value):
        return None

    return float(value)


def safe_int(value):

    if pd.isna(value):
        return None

    return int(value)


# ============================================================
# AGENT
# ============================================================

class RiskMemoAgentV3:

    def __init__(
        self,
        predictions,
        claims,
        noaa,
        nri,
        shap,
        metrics,
        error_summary,
    ):

        self.predictions = predictions.copy()
        self.claims = claims.copy()
        self.noaa = noaa.copy()
        self.nri = nri.copy()
        self.shap = shap.copy()

        self.metrics = metrics
        self.error_summary = error_summary

        for df in [
            self.predictions,
            self.claims,
            self.noaa,
            self.nri,
        ]:

            if "countyCode" in df.columns:

                df["countyCode"] = normalize_fips(
                    df["countyCode"]
                )


    # ========================================================
    # TEMPORAL PREDICTION
    # ========================================================

    def get_prediction(
        self,
        county_code,
    ):

        county_code = str(
            county_code
        ).zfill(5)

        row = self.predictions[
            self.predictions["countyCode"]
            == county_code
        ]

        if row.empty:
            return None

        row = row.iloc[0]

        return {
            "predicted_severity":
                safe_float(
                    row.get(
                        "model_prediction"
                    )
                ),

            "actual_severity":
                safe_float(
                    row.get(
                        "actual_severity"
                    )
                ),

            "absolute_error":
                safe_float(
                    row.get(
                        "model_absolute_error"
                    )
                ),
        }


    # ========================================================
    # OBSERVED CLAIMS
    # ========================================================

    def get_claims(
        self,
        county_code,
    ):

        county_code = str(
            county_code
        ).zfill(5)

        rows = self.claims[
            (
                self.claims["countyCode"]
                == county_code
            )
            &
            (
                self.claims["yearOfLoss"]
                == 2024
            )
        ]

        if rows.empty:
            return None

        row = rows.iloc[0]

        return {
            "claim_count":
                safe_int(
                    row.get(
                        "claim_count"
                    )
                ),

            "payment_known_claims":
                safe_int(
                    row.get(
                        "payment_known_claims"
                    )
                ),

            "total_claim_payment":
                safe_float(
                    row.get(
                        "total_claim_payment"
                    )
                ),

            "average_claim_payment":
                safe_float(
                    row.get(
                        "average_claim_payment"
                    )
                ),
        }


    # ========================================================
    # NOAA
    # ========================================================

    def get_noaa(
        self,
        county_code,
    ):

        county_code = str(
            county_code
        ).zfill(5)

        rows = self.noaa[
            (
                self.noaa["countyCode"]
                == county_code
            )
            &
            (
                self.noaa["year"]
                == 2024
            )
        ]

        if rows.empty:
            return None

        row = rows.iloc[0]

        return {
            "event_count":
                safe_int(
                    row.get(
                        "noaa_event_count"
                    )
                ),

            "flood_events":
                safe_int(
                    row.get(
                        "flood_event_count"
                    )
                ),

            "flash_floods":
                safe_int(
                    row.get(
                        "flash_flood_count"
                    )
                ),

            "thunderstorms":
                safe_int(
                    row.get(
                        "thunderstorm_count"
                    )
                ),

            "hail_events":
                safe_int(
                    row.get(
                        "hail_count"
                    )
                ),

            "tornadoes":
                safe_int(
                    row.get(
                        "tornado_count"
                    )
                ),

            "property_damage":
                safe_float(
                    row.get(
                        "noaa_property_damage"
                    )
                ),
        }


    # ========================================================
    # FEMA NRI
    # ========================================================

    def get_nri(
        self,
        county_code,
    ):

        county_code = str(
            county_code
        ).zfill(5)

        rows = self.nri[
            self.nri["countyCode"]
            == county_code
        ]

        if rows.empty:
            return None

        row = rows.iloc[0]

        return {
            "county_name":
                row.get(
                    "COUNTY",
                    "Unknown",
                ),

            "overall_score":
                safe_float(
                    row.get(
                        "RISK_SCORE"
                    )
                ),

            "overall_rating":
                row.get(
                    "RISK_RATNG"
                ),

            "inland_flood_score":
                safe_float(
                    row.get(
                        "IFLD_RISKS"
                    )
                ),

            "inland_flood_rating":
                row.get(
                    "IFLD_RISKR"
                ),

            "claim_rank":
                safe_int(
                    row.get(
                        "claim_count_rank"
                    )
                ),

            "nri_rank":
                safe_int(
                    row.get(
                        "nri_inland_flood_rank"
                    )
                ),
        }


    # ========================================================
    # SHAP
    # ========================================================

    def get_shap_drivers(
        self,
        top_n=7,
    ):

        top = (
            self.shap
            .sort_values(
                "mean_abs_shap",
                ascending=False,
            )
            .head(top_n)
        )

        return [
            {
                "feature":
                    row.feature,

                "importance":
                    float(
                        row.mean_abs_shap
                    ),
            }

            for row
            in top.itertuples(
                index=False
            )
        ]


    # ========================================================
    # MODEL METRICS
    # ========================================================

    def get_model_metrics(self):

        baseline = (
            self.metrics[
                "baseline"
            ]
        )

        model = (
            self.metrics[
                "temporal_xgboost"
            ]
        )

        return {
            "training_period":
                self.metrics.get(
                    "training_period"
                ),

            "testing_period":
                self.metrics.get(
                    "testing_period"
                ),

            "baseline_mae":
                baseline["MAE"],

            "baseline_rmse":
                baseline["RMSE"],

            "baseline_r2":
                baseline["R2"],

            "model_mae":
                model["MAE"],

            "model_rmse":
                model["RMSE"],

            "model_r2":
                model["R2"],
        }


    # ========================================================
    # VALIDATE
    # ========================================================

    def validate(
        self,
        evidence,
    ):

        if evidence[
            "prediction"
        ] is None:

            raise ValueError(
                "No 2024 temporal prediction "
                "available for this county."
            )

        if evidence[
            "claims"
        ] is None:

            raise ValueError(
                "No 2024 NFIP evidence "
                "available for this county."
            )

        return True


    # ========================================================
    # BUILD EVIDENCE
    # ========================================================

    def build_evidence(
        self,
        county_code,
    ):

        county_code = str(
            county_code
        ).zfill(5)

        evidence = {
            "countyCode":
                county_code,

            "prediction":
                self.get_prediction(
                    county_code
                ),

            "claims":
                self.get_claims(
                    county_code
                ),

            "noaa":
                self.get_noaa(
                    county_code
                ),

            "nri":
                self.get_nri(
                    county_code
                ),

            "global_shap_drivers":
                self.get_shap_drivers(),

            "model_metrics":
                self.get_model_metrics(),

            "error_context":
                self.error_summary,
        }

        self.validate(
            evidence
        )

        return evidence


    # ========================================================
    # GENERATE MEMO
    # ========================================================

    def generate_memo(
        self,
        evidence,
    ):

        prediction = evidence[
            "prediction"
        ]

        claims = evidence[
            "claims"
        ]

        noaa = evidence[
            "noaa"
        ]

        nri = evidence[
            "nri"
        ]

        metrics = evidence[
            "model_metrics"
        ]

        errors = evidence[
            "error_context"
        ]

        drivers = evidence[
            "global_shap_drivers"
        ]

        county_name = (
            nri["county_name"]
            if nri
            else "Unknown"
        )

        driver_text = "\n".join(
            [
                (
                    f"{index}. "
                    f"{driver['feature']} "
                    f"(mean |SHAP| = "
                    f"{driver['importance']:.4f})"
                )

                for index, driver
                in enumerate(
                    drivers,
                    start=1,
                )
            ]
        )

        noaa_text = (
            "NOAA county-level evidence unavailable."
        )

        if noaa:

            noaa_text = f"""
Total NOAA Events:
{noaa['event_count']:,}

Flood Events:
{noaa['flood_events']:,}

Flash Floods:
{noaa['flash_floods']:,}

Thunderstorm Events:
{noaa['thunderstorms']:,}

Hail Events:
{noaa['hail_events']:,}

Tornado Events:
{noaa['tornadoes']:,}

NOAA-Reported Property Damage:
${noaa['property_damage']:,.2f}
""".strip()

        nri_text = (
            "FEMA NRI evidence unavailable."
        )

        if nri:

            nri_text = f"""
Overall NRI Score:
{nri['overall_score']:.2f}

Overall NRI Rating:
{nri['overall_rating']}

Inland Flood Risk Score:
{nri['inland_flood_score']:.2f}

Inland Flood Risk Rating:
{nri['inland_flood_rating']}

Observed Claim Rank:
{nri['claim_rank']}

NRI Inland Flood Rank:
{nri['nri_rank']}
""".strip()

        memo = f"""
FINAL REGIONAL FLOOD RISK MEMO — AGENT V3
================================================================

REGION
----------------------------------------------------------------
County:
{county_name}

County FIPS:
{evidence['countyCode']}

State:
Texas

Analysis Year:
2024


OBSERVED NFIP OUTCOMES
----------------------------------------------------------------
Observed Claims:
{claims['claim_count']:,}

Claims With Known Payment Information:
{claims['payment_known_claims']:,}

Observed Total Claim Payments:
${claims['total_claim_payment']:,.2f}

Observed Average Claim Payment:
${claims['average_claim_payment']:,.2f}


OUT-OF-TIME MODEL PREDICTION
----------------------------------------------------------------
Predicted Average Claim Severity:
${prediction['predicted_severity']:,.2f}

Observed Average Claim Severity:
${prediction['actual_severity']:,.2f}

Absolute Prediction Error:
${prediction['absolute_error']:,.2f}


TEMPORAL VALIDATION
----------------------------------------------------------------
Training Period:
{metrics['training_period']}

Held-Out Test Period:
{metrics['testing_period']}

Historical Median Baseline MAE:
${metrics['baseline_mae']:,.2f}

Temporal XGBoost MAE:
${metrics['model_mae']:,.2f}

Historical Median Baseline RMSE:
${metrics['baseline_rmse']:,.2f}

Temporal XGBoost RMSE:
${metrics['model_rmse']:,.2f}

Temporal XGBoost R²:
{metrics['model_r2']:.4f}

IMPORTANT INTERPRETATION:
The temporal XGBoost model improved RMSE relative to the
historical-median baseline but did not improve MAE.

The final system therefore treats the model as an analytical
risk signal rather than claiming superior point-prediction
performance across all metrics.


2024 EMPIRICAL ERROR CONTEXT
----------------------------------------------------------------
Median Absolute Error:
${errors['median_absolute_error']:,.2f}

75th Percentile Absolute Error:
${errors['p75_absolute_error']:,.2f}

90th Percentile Absolute Error:
${errors['p90_absolute_error']:,.2f}

95th Percentile Absolute Error:
${errors['p95_absolute_error']:,.2f}

Mean Signed Error:
${errors['mean_signed_error']:,.2f}

These are empirical held-out 2024 errors and are NOT formal
prediction intervals or confidence intervals.


NOAA HAZARD CONTEXT
----------------------------------------------------------------
{noaa_text}


FINAL TEMPORAL SHAP DRIVERS
----------------------------------------------------------------
{driver_text}

These are global model-level associations calculated using
the unseen 2024 evaluation data.

They should not be interpreted as causal effects.


FEMA NATIONAL RISK INDEX
----------------------------------------------------------------
{nri_text}


FREQUENCY / EXPECTED LOSS STATUS
----------------------------------------------------------------
A statewide exposure-normalized claim-frequency model is
not reported in the final prototype.

The available NFIP policy exposure table is based on a
controlled sample rather than the complete Texas policy
population.

Using that sample as a statewide denominator could produce
misleading frequency and expected-loss estimates.

The system therefore intentionally reports severity and
regional risk intelligence without fabricating an
unsupported statewide frequency estimate.


FINAL SYSTEM INTERPRETATION
----------------------------------------------------------------
This county memo combines:

1. Observed NFIP insurance outcomes
2. Multi-year NOAA hazard information
3. Out-of-time severity prediction
4. SHAP explainability
5. Empirical model-error context
6. FEMA National Risk Index benchmarking

The agent is used as an evidence translation layer.

It does not replace the underlying statistical models,
source datasets, or uncertainty analysis.


LIMITATIONS
----------------------------------------------------------------
1. The temporal model is trained on 2020-2023 and evaluated
   on the unusually high-loss 2024 period.

2. Model R² on the held-out year is negative, indicating
   limited generalization of county-level severity.

3. NOAA variables are annual county-level summaries rather
   than event-to-claim temporal matches.

4. The model shows systematic underprediction on the
   held-out 2024 counties.

5. Complete statewide NFIP policy exposure is unavailable.

6. Census ACS socioeconomic features were not integrated
   because the Census API required an unavailable API key.

7. SHAP values describe predictive associations rather
   than causal relationships.


DATA SOURCES
----------------------------------------------------------------
FEMA NFIP Redacted Claims v3
NOAA Storm Events
FEMA National Risk Index
Final Temporal XGBoost Model
Final SHAP Analysis

================================================================
""".strip()

        return memo


    # ========================================================
    # SAVE
    # ========================================================

    def save(
        self,
        evidence,
        memo,
    ):

        county_code = evidence[
            "countyCode"
        ]

        package = {
            **evidence,

            "generated_at":
                datetime.now(
                    timezone.utc
                ).isoformat(),
        }

        json_file = (
            OUTPUT_DIR
            / f"county_{county_code}_evidence_v3.json"
        )

        memo_file = (
            OUTPUT_DIR
            / f"county_{county_code}_risk_memo_v3.txt"
        )

        with open(
            json_file,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                package,
                file,
                indent=2,
            )

        with open(
            memo_file,
            "w",
            encoding="utf-8",
        ) as file:

            file.write(
                memo
            )

        return (
            json_file,
            memo_file,
        )


# ============================================================
# LOAD INPUTS
# ============================================================

def load_inputs():

    predictions = pd.read_csv(
        TEMPORAL_PREDICTIONS,
        dtype={
            "countyCode": str,
        },
    )

    claims = pd.read_parquet(
        CLAIMS_FILE
    )

    noaa = pd.read_parquet(
        NOAA_FILE
    )

    nri = pd.read_csv(
        NRI_FILE,
        dtype={
            "countyCode": str,
        },
    )

    shap = pd.read_csv(
        SHAP_FILE
    )

    with open(
        TEMPORAL_METRICS,
        "r",
        encoding="utf-8",
    ) as file:

        metrics = json.load(
            file
        )

    with open(
        ERROR_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        error_summary = json.load(
            file
        )

    return (
        predictions,
        claims,
        noaa,
        nri,
        shap,
        metrics,
        error_summary,
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 72)
    print("FINAL — RISK MEMO AGENT V3")
    print("=" * 72)

    (
        predictions,
        claims,
        noaa,
        nri,
        shap,
        metrics,
        error_summary,
    ) = load_inputs()

    print(
        f"\n2024 predictions: "
        f"{len(predictions):,}"
    )

    print(
        f"Multi-year NFIP rows: "
        f"{len(claims):,}"
    )

    print(
        f"Multi-year NOAA rows: "
        f"{len(noaa):,}"
    )

    print(
        f"NRI rows: "
        f"{len(nri):,}"
    )

    print(
        f"SHAP features: "
        f"{len(shap):,}"
    )

    agent = RiskMemoAgentV3(
        predictions,
        claims,
        noaa,
        nri,
        shap,
        metrics,
        error_summary,
    )

    # Harris County demonstration
    county = "48201"

    print(
        f"\nDemo county: "
        f"{county}"
    )

    evidence = (
        agent.build_evidence(
            county
        )
    )

    print(
        "Evidence package: PASS"
    )

    memo = (
        agent.generate_memo(
            evidence
        )
    )

    print("\n")
    print(memo)

    (
        json_file,
        memo_file,
    ) = agent.save(
        evidence,
        memo,
    )

    print("\nOUTPUT FILES")
    print("-" * 72)

    print(
        f"Evidence → {json_file}"
    )

    print(
        f"Memo     → {memo_file}"
    )

    print(
        "\n✓ Risk Memo Agent V3 "
        "completed successfully."
    )