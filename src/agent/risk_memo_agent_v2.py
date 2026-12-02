from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

CLAIMS_NRI_FILE = Path(
    "outputs/checkpoint2/nri/tx_2024_claims_nri_comparison.csv"
)

NOAA_FILE = Path(
    "data/processed/noaa_tx_2024_county_features.parquet"
)

SHAP_FILE = Path(
    "outputs/checkpoint2/shap_noaa/severity_noaa_shap_importance.csv"
)

OUTPUT_DIR = Path(
    "outputs/checkpoint2/agent_v2"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# NOAA-enhanced severity model
MODEL_MAE = 34898.88
MODEL_RMSE = 71117.90
MODEL_R2 = 0.2434

# Previous model without NOAA
BASELINE_MAE = 35144.91
BASELINE_RMSE = 72877.10
BASELINE_R2 = 0.2055

# NRI benchmark results
NRI_CLAIM_SPEARMAN = 0.3448
NRI_SEVERITY_SPEARMAN = 0.0239
NRI_TOP_DECILE_OVERLAP = 20.0


class RiskMemoAgentV2:

    def __init__(self, county_data, noaa_data, shap_data):

        self.county_data = county_data.copy()
        self.noaa_data = noaa_data.copy()
        self.shap_data = shap_data.copy()

        self.county_data["countyCode"] = (
            self.county_data["countyCode"]
            .astype(str)
            .str.replace(".0", "", regex=False)
            .str.zfill(5)
        )

        self.noaa_data["countyCode"] = (
            self.noaa_data["countyCode"]
            .astype(str)
            .str.replace(".0", "", regex=False)
            .str.zfill(5)
        )

    @staticmethod
    def safe_float(value):

        if pd.isna(value):
            return None

        return float(value)

    @staticmethod
    def safe_int(value):

        if pd.isna(value):
            return None

        return int(value)

    def retrieve_county_evidence(self, county_code):

        county_code = str(county_code).zfill(5)

        result = self.county_data[
            self.county_data["countyCode"] == county_code
        ]

        if result.empty:
            raise ValueError(
                f"No county evidence found for {county_code}"
            )

        row = result.iloc[0]

        return {
            "region": {
                "county_fips": county_code,
                "county_name": row.get("COUNTY", "Unknown"),
                "state": "TX",
                "year": 2024,
            },

            "observed_claims": {
                "claim_count": int(row["claim_count"]),
                "total_claim_payment": float(
                    row["total_claim_payment"]
                ),
                "average_claim_payment": float(
                    row["average_claim_payment"]
                ),
            },

            "fema_nri": {
                "overall_score": self.safe_float(
                    row.get("RISK_SCORE")
                ),
                "overall_rating": row.get("RISK_RATNG"),

                "inland_flood_score": self.safe_float(
                    row.get("IFLD_RISKS")
                ),
                "inland_flood_rating": row.get("IFLD_RISKR"),
            },

            "ranking": {
                "claim_count_rank": self.safe_int(
                    row.get("claim_count_rank")
                ),
                "nri_inland_flood_rank": self.safe_int(
                    row.get("nri_inland_flood_rank")
                ),
            },
        }

    def retrieve_noaa_evidence(self, county_code):

        county_code = str(county_code).zfill(5)

        result = self.noaa_data[
            self.noaa_data["countyCode"] == county_code
        ]

        if result.empty:

            return {
                "available": False,
                "event_count": 0,
                "flood_events": 0,
                "flash_floods": 0,
                "thunderstorms": 0,
                "tornadoes": 0,
                "property_damage": 0.0,
                "injuries": 0,
                "deaths": 0,
            }

        row = result.iloc[0]

        return {
            "available": True,

            "event_count": self.safe_int(
                row.get("noaa_event_count")
            ) or 0,

            "flood_events": self.safe_int(
                row.get("flood_event_count")
            ) or 0,

            "flash_floods": self.safe_int(
                row.get("flash_flood_count")
            ) or 0,

            "thunderstorms": self.safe_int(
                row.get("thunderstorm_count")
            ) or 0,

            "tornadoes": self.safe_int(
                row.get("tornado_count")
            ) or 0,

            "property_damage": self.safe_float(
                row.get("noaa_property_damage")
            ) or 0.0,

            "injuries": self.safe_int(
                row.get("noaa_injuries")
            ) or 0,

            "deaths": self.safe_int(
                row.get("noaa_deaths")
            ) or 0,
        }

    def retrieve_shap_drivers(self, top_n=8):

        top = (
            self.shap_data
            .sort_values(
                "mean_abs_shap",
                ascending=False
            )
            .head(top_n)
        )

        drivers = []

        for row in top.itertuples(index=False):

            drivers.append({
                "feature": row.feature,
                "importance": float(row.mean_abs_shap),
            })

        return drivers

    def interpret_nri(self, evidence):

        claim_rank = evidence[
            "ranking"
        ]["claim_count_rank"]

        nri_rank = evidence[
            "ranking"
        ]["nri_inland_flood_rank"]

        if claim_rank is None or nri_rank is None:

            return (
                "A direct ranking comparison is unavailable."
            )

        difference = claim_rank - nri_rank

        if abs(difference) <= 10:

            return (
                "Observed NFIP claim activity and FEMA "
                "inland-flood risk are broadly aligned."
            )

        if difference < 0:

            return (
                "Observed NFIP claim activity ranks materially "
                "higher than the FEMA inland-flood benchmark."
            )

        return (
            "FEMA inland-flood risk ranks materially higher "
            "than observed 2024 NFIP claim activity."
        )

    def validate(
        self,
        evidence,
        noaa,
        shap_drivers
    ):

        if evidence[
            "observed_claims"
        ]["claim_count"] < 0:

            raise ValueError(
                "Claim count cannot be negative."
            )

        if not shap_drivers:

            raise ValueError(
                "SHAP evidence is empty."
            )

        if "available" not in noaa:

            raise ValueError(
                "NOAA evidence is invalid."
            )

        return True

    def generate_memo(
        self,
        evidence,
        noaa,
        shap_drivers
    ):

        self.validate(
            evidence,
            noaa,
            shap_drivers
        )

        region = evidence["region"]
        claims = evidence["observed_claims"]
        nri = evidence["fema_nri"]
        ranking = evidence["ranking"]

        nri_interpretation = self.interpret_nri(
            evidence
        )

        shap_text = "\n".join(
            [
                (
                    f"{i}. {driver['feature']} "
                    f"(mean |SHAP| = "
                    f"{driver['importance']:.4f})"
                )
                for i, driver in enumerate(
                    shap_drivers,
                    start=1
                )
            ]
        )

        overall_score = (
            "Unavailable"
            if nri["overall_score"] is None
            else f"{nri['overall_score']:.2f}"
        )

        inland_score = (
            "Unavailable"
            if nri["inland_flood_score"] is None
            else f"{nri['inland_flood_score']:.2f}"
        )

        mae_improvement = (
            BASELINE_MAE - MODEL_MAE
        )

        mae_improvement_pct = (
            mae_improvement
            / BASELINE_MAE
            * 100
        )

        memo = f"""
REGIONAL FLOOD RISK MEMO — AGENT V2
================================================================

REGION
----------------------------------------------------------------
County: {region['county_name']}
County FIPS: {region['county_fips']}
State: {region['state']}
Analysis Year: {region['year']}


OBSERVED NFIP LOSS ACTIVITY
----------------------------------------------------------------
Observed Claims:
{claims['claim_count']:,}

Total Observed Claim Payments:
${claims['total_claim_payment']:,.2f}

Average Observed Claim Payment:
${claims['average_claim_payment']:,.2f}


NOAA HAZARD CONTEXT — 2024
----------------------------------------------------------------
County-Level NOAA Events:
{noaa['event_count']:,}

Flood Events:
{noaa['flood_events']:,}

Flash Flood Events:
{noaa['flash_floods']:,}

Thunderstorm Events:
{noaa['thunderstorms']:,}

Tornado Events:
{noaa['tornadoes']:,}

NOAA-Reported Property Damage:
${noaa['property_damage']:,.2f}

Reported Injuries:
{noaa['injuries']:,}

Reported Deaths:
{noaa['deaths']:,}


FEMA NATIONAL RISK INDEX
----------------------------------------------------------------
Overall NRI Score:
{overall_score}

Overall NRI Rating:
{nri['overall_rating']}

Inland Flood Risk Score:
{inland_score}

Inland Flood Risk Rating:
{nri['inland_flood_rating']}


OBSERVED CLAIM vs NRI COMPARISON
----------------------------------------------------------------
Observed Claim Rank:
{ranking['claim_count_rank']}

NRI Inland Flood Rank:
{ranking['nri_inland_flood_rank']}

Interpretation:
{nri_interpretation}


NOAA-ENHANCED SEVERITY MODEL
----------------------------------------------------------------
Model:
Log-Target XGBoost + NOAA Hazard Features

Holdout MAE:
${MODEL_MAE:,.2f}

Holdout RMSE:
${MODEL_RMSE:,.2f}

Holdout R²:
{MODEL_R2:.4f}

Previous MAE Without NOAA:
${BASELINE_MAE:,.2f}

MAE Improvement:
${mae_improvement:,.2f}
({mae_improvement_pct:.2f}%)

R² Improvement:
{BASELINE_R2:.4f} -> {MODEL_R2:.4f}

The NOAA-enhanced experiment improved MAE,
RMSE, and R² under the same holdout split.


MODEL EXPLANATIONS — SHAP
----------------------------------------------------------------
Leading global severity drivers:

{shap_text}

NOAA thunderstorm count became one of the strongest
global predictors in the enhanced model.

These SHAP results represent predictive associations
and should not be interpreted as causal effects.


BROADER TEXAS NRI BENCHMARK
----------------------------------------------------------------
Claim Count vs Inland Flood NRI
Spearman correlation:
{NRI_CLAIM_SPEARMAN:.4f}

Claim Severity vs Inland Flood NRI
Spearman correlation:
{NRI_SEVERITY_SPEARMAN:.4f}

Top-Decile Overlap:
{NRI_TOP_DECILE_OVERLAP:.1f}%

Observed NFIP outcomes and FEMA's broader risk
benchmark therefore capture related but different
dimensions of regional flood risk.


FREQUENCY MODEL STATUS
----------------------------------------------------------------
The final exposure-normalized claim-frequency model
is still under development.

The controlled policy sample is not used to report
a statewide frequency estimate because it does not
represent the complete Texas exposure denominator.


LIMITATIONS
----------------------------------------------------------------
1. Severity modeling currently uses Texas 2024 claims.

2. Evaluation uses a deterministic within-2024 holdout
   rather than final multi-year temporal validation.

3. NOAA variables are county-level annual summaries,
   not claim-event-level weather matches.

4. SHAP represents predictive associations,
   not causal effects.

5. Full policy-year exposure and the final frequency
   model remain future work.

6. Census socioeconomic variables are not yet included.


NEXT STEP
----------------------------------------------------------------
Extend the analysis across multiple years and states,
complete policy exposure, integrate socioeconomic
features, and perform strict temporal validation.


DATA SOURCES
----------------------------------------------------------------
FEMA NFIP Redacted Claims v3
NOAA Storm Events — 2024
FEMA National Risk Index
Checkpoint 2 NOAA-Enhanced Severity Model
Checkpoint 2 SHAP Analysis

================================================================
""".strip()

        return memo

    def save(
        self,
        county_code,
        evidence,
        noaa,
        shap_drivers,
        memo
    ):

        county_code = str(
            county_code
        ).zfill(5)

        package = {
            "region": evidence["region"],

            "observed_claims":
                evidence["observed_claims"],

            "noaa_hazard_context":
                noaa,

            "fema_nri":
                evidence["fema_nri"],

            "ranking":
                evidence["ranking"],

            "severity_model": {
                "model":
                    "Log-XGBoost + NOAA",

                "mae":
                    MODEL_MAE,

                "rmse":
                    MODEL_RMSE,

                "r2":
                    MODEL_R2,

                "previous_mae":
                    BASELINE_MAE,

                "previous_rmse":
                    BASELINE_RMSE,

                "previous_r2":
                    BASELINE_R2,
            },

            "shap_drivers":
                shap_drivers,

            "frequency_model":
                None,

            "generated_at":
                datetime.now(
                    timezone.utc
                ).isoformat(),
        }

        json_file = (
            OUTPUT_DIR
            / f"county_{county_code}_evidence_v2.json"
        )

        memo_file = (
            OUTPUT_DIR
            / f"county_{county_code}_risk_memo_v2.txt"
        )

        with open(
            json_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                package,
                file,
                indent=2
            )

        with open(
            memo_file,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(memo)

        return json_file, memo_file


# ============================================================
# LOAD INPUTS
# ============================================================

def load_inputs():

    county_data = pd.read_csv(
        CLAIMS_NRI_FILE,
        dtype={
            "countyCode": str
        }
    )

    noaa_data = pd.read_parquet(
        NOAA_FILE
    )

    shap_data = pd.read_csv(
        SHAP_FILE
    )

    return (
        county_data,
        noaa_data,
        shap_data
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 72)
    print("CHECKPOINT 2 — RISK MEMO AGENT V2")
    print("=" * 72)

    (
        county_data,
        noaa_data,
        shap_data
    ) = load_inputs()

    print(
        f"\nNFIP/NRI counties: "
        f"{len(county_data):,}"
    )

    print(
        f"NOAA counties:     "
        f"{len(noaa_data):,}"
    )

    print(
        f"SHAP features:     "
        f"{len(shap_data):,}"
    )

    agent = RiskMemoAgentV2(
        county_data,
        noaa_data,
        shap_data
    )

    # Harris County demo
    county = "48201"

    print(
        f"\nDemo county: {county}"
    )

    evidence = (
        agent.retrieve_county_evidence(
            county
        )
    )

    print(
        "NFIP/NRI evidence retrieved."
    )

    noaa = (
        agent.retrieve_noaa_evidence(
            county
        )
    )

    print(
        "NOAA evidence retrieved."
    )

    shap_drivers = (
        agent.retrieve_shap_drivers(
            top_n=8
        )
    )

    print(
        "SHAP evidence retrieved."
    )

    agent.validate(
        evidence,
        noaa,
        shap_drivers
    )

    print(
        "Evidence validation: PASS"
    )

    memo = agent.generate_memo(
        evidence,
        noaa,
        shap_drivers
    )

    print("\n")
    print(memo)

    (
        json_file,
        memo_file
    ) = agent.save(
        county,
        evidence,
        noaa,
        shap_drivers,
        memo
    )

    print("\nOUTPUT FILES")
    print("-" * 72)

    print(
        f"Evidence -> {json_file}"
    )

    print(
        f"Memo     -> {memo_file}"
    )

    print(
        "\n✓ Risk Memo Agent V2 completed successfully."
    )
