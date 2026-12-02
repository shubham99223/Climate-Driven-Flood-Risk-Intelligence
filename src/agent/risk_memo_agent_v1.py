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

SHAP_FILE = Path(
    "outputs/checkpoint2/shap/severity_shap_importance.csv"
)

OUTPUT_DIR = Path(
    "outputs/checkpoint2/agent_v1"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# AGENT V1
# ============================================================

class RiskMemoAgentV1:

    def __init__(
        self,
        county_data,
        shap_data,
    ):

        self.county_data = county_data.copy()
        self.shap_data = shap_data.copy()

        self.county_data["countyCode"] = (
            self.county_data["countyCode"]
            .astype(str)
            .str.replace(".0", "", regex=False)
            .str.zfill(5)
        )


    # --------------------------------------------------------
    # Retrieve county evidence
    # --------------------------------------------------------

    def retrieve_county_evidence(
        self,
        county_code,
    ):

        county_code = str(
            county_code
        ).zfill(5)

        result = self.county_data[
            self.county_data["countyCode"]
            == county_code
        ]

        if result.empty:
            raise ValueError(
                f"No county evidence found "
                f"for {county_code}"
            )

        row = result.iloc[0]

        evidence = {

            "region": {
                "county_fips": county_code,
                "county_name": row.get(
                    "COUNTY",
                    "Unknown",
                ),
                "state": "TX",
                "year": 2024,
            },

            "observed_claims": {
                "claim_count": int(
                    row["claim_count"]
                ),

                "total_claim_payment": float(
                    row[
                        "total_claim_payment"
                    ]
                ),

                "average_claim_payment": float(
                    row[
                        "average_claim_payment"
                    ]
                ),
            },

            "fema_nri": {
                "overall_score": (
                    None
                    if pd.isna(
                        row.get(
                            "RISK_SCORE"
                        )
                    )
                    else float(
                        row["RISK_SCORE"]
                    )
                ),

                "overall_rating": row.get(
                    "RISK_RATNG"
                ),

                "inland_flood_score": (
                    None
                    if pd.isna(
                        row.get(
                            "IFLD_RISKS"
                        )
                    )
                    else float(
                        row["IFLD_RISKS"]
                    )
                ),

                "inland_flood_rating":
                    row.get(
                        "IFLD_RISKR"
                    ),

                "social_vulnerability_score":
                    (
                        None
                        if pd.isna(
                            row.get(
                                "SOVI_SCORE"
                            )
                        )
                        else float(
                            row[
                                "SOVI_SCORE"
                            ]
                        )
                    ),

                "resilience_score":
                    (
                        None
                        if pd.isna(
                            row.get(
                                "RESL_SCORE"
                            )
                        )
                        else float(
                            row[
                                "RESL_SCORE"
                            ]
                        )
                    ),
            },

            "ranking": {
                "claim_count_rank": (
                    None
                    if pd.isna(
                        row.get(
                            "claim_count_rank"
                        )
                    )
                    else int(
                        row[
                            "claim_count_rank"
                        ]
                    )
                ),

                "nri_inland_flood_rank":
                    (
                        None
                        if pd.isna(
                            row.get(
                                "nri_inland_flood_rank"
                            )
                        )
                        else int(
                            row[
                                "nri_inland_flood_rank"
                            ]
                        )
                    ),
            },

            "source": {
                "claims":
                    "FEMA NFIP Redacted Claims v3",

                "benchmark":
                    "FEMA National Risk Index",
            },
        }

        return evidence


    # --------------------------------------------------------
    # Retrieve global SHAP drivers
    # --------------------------------------------------------

    def retrieve_shap_drivers(
        self,
        top_n=5,
    ):

        top = (
            self.shap_data
            .sort_values(
                "mean_abs_shap",
                ascending=False,
            )
            .head(top_n)
        )

        drivers = []

        for row in top.itertuples(
            index=False
        ):

            drivers.append(
                {
                    "feature":
                        row.feature,

                    "importance":
                        float(
                            row.mean_abs_shap
                        ),
                }
            )

        return drivers


    # --------------------------------------------------------
    # NRI comparison
    # --------------------------------------------------------

    def interpret_nri(
        self,
        evidence,
    ):

        claims_rank = (
            evidence[
                "ranking"
            ][
                "claim_count_rank"
            ]
        )

        nri_rank = (
            evidence[
                "ranking"
            ][
                "nri_inland_flood_rank"
            ]
        )

        if (
            claims_rank is None
            or nri_rank is None
        ):
            return (
                "A direct ranking comparison "
                "is unavailable for this county."
            )

        difference = (
            claims_rank
            - nri_rank
        )

        if abs(difference) <= 10:

            interpretation = (
                "Observed 2024 claim activity "
                "and FEMA inland-flood risk "
                "are broadly aligned."
            )

        elif difference < 0:

            interpretation = (
                "Observed 2024 claim activity "
                "ranks materially higher than "
                "the FEMA inland-flood benchmark."
            )

        else:

            interpretation = (
                "FEMA inland-flood risk ranks "
                "materially higher than observed "
                "2024 claim activity."
            )

        return interpretation


    # --------------------------------------------------------
    # Validate evidence
    # --------------------------------------------------------

    def validate(
        self,
        evidence,
    ):

        required = [
            "region",
            "observed_claims",
            "fema_nri",
            "ranking",
            "source",
        ]

        for section in required:

            if section not in evidence:

                raise ValueError(
                    f"Missing evidence section: "
                    f"{section}"
                )

        if (
            evidence[
                "observed_claims"
            ][
                "claim_count"
            ]
            < 0
        ):

            raise ValueError(
                "Claim count cannot "
                "be negative."
            )

        return True


    # --------------------------------------------------------
    # Generate memo
    # --------------------------------------------------------

    def generate_memo(
        self,
        evidence,
        shap_drivers,
    ):

        self.validate(
            evidence
        )

        region = evidence[
            "region"
        ]

        claims = evidence[
            "observed_claims"
        ]

        nri = evidence[
            "fema_nri"
        ]

        ranking = evidence[
            "ranking"
        ]

        nri_interpretation = (
            self.interpret_nri(
                evidence
            )
        )

        driver_lines = []

        for i, driver in enumerate(
            shap_drivers,
            start=1,
        ):

            driver_lines.append(
                f"{i}. "
                f"{driver['feature']} "
                f"(mean |SHAP| = "
                f"{driver['importance']:.4f})"
            )

        drivers_text = "\n".join(
            driver_lines
        )

        overall_score = (
            "Unavailable"
            if nri[
                "overall_score"
            ] is None
            else
            f"{nri['overall_score']:.2f}"
        )

        inland_score = (
            "Unavailable"
            if nri[
                "inland_flood_score"
            ] is None
            else
            f"{nri['inland_flood_score']:.2f}"
        )

        memo = f"""
REGIONAL FLOOD RISK MEMO — AGENT V1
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


FEMA NATIONAL RISK INDEX BENCHMARK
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


SEVERITY MODEL — GLOBAL SHAP DRIVERS
----------------------------------------------------------------
The leading global drivers identified by the Checkpoint 2
log-XGBoost severity model are:

{drivers_text}

These are global model-level drivers across the evaluation
dataset. They are not county-specific causal explanations.


SEVERITY MODEL STATUS
----------------------------------------------------------------
Checkpoint 2 severity modeling is operational.

Best MAE-focused model:
Log-target XGBoost

Holdout MAE:
$35,144.91

Holdout RMSE:
$72,877.10

Holdout R²:
0.2055

These results use a deterministic within-2024 holdout and
should be treated as prototype performance estimates.


BROADER NRI BENCHMARK FINDING
----------------------------------------------------------------
Across matched Texas claim counties:

Claim Count vs Inland Flood NRI
Spearman correlation: 0.3448

Claim Severity vs Inland Flood NRI
Spearman correlation: 0.0239

Top-Decile Overlap:
20.0%

This suggests that observed NFIP outcomes and FEMA's broader
risk benchmark capture related but different dimensions of
regional flood risk.


LIMITATIONS
----------------------------------------------------------------
1. The current severity model uses Texas 2024 claims only.

2. The current model evaluation uses a within-year holdout,
   not the final multi-year time-based validation.

3. SHAP drivers shown here are global model drivers and
   should not be interpreted as causal effects.

4. Full policy-year exposure and the final claim-frequency
   model are still under development.

5. NOAA storm and Census socioeconomic features have not
   yet been integrated into the predictive model.


NEXT ANALYSIS
----------------------------------------------------------------
Integrate storm-event, exposure, socioeconomic, and
multi-year information before producing the final
predictive regional expected-loss assessment.


DATA SOURCES
----------------------------------------------------------------
FEMA NFIP Redacted Claims v3
FEMA National Risk Index
Checkpoint 2 Severity Model
Checkpoint 2 SHAP Analysis

================================================================
""".strip()

        return memo


    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    def save(
        self,
        county_code,
        evidence,
        shap_drivers,
        memo,
    ):

        county_code = str(
            county_code
        ).zfill(5)

        evidence[
            "severity_shap_drivers"
        ] = shap_drivers

        evidence[
            "generated_at"
        ] = (
            datetime.now(
                timezone.utc
            ).isoformat()
        )

        json_file = (
            OUTPUT_DIR
            / f"county_{county_code}_evidence_v1.json"
        )

        memo_file = (
            OUTPUT_DIR
            / f"county_{county_code}_risk_memo_v1.txt"
        )

        with open(
            json_file,
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                evidence,
                f,
                indent=2,
            )

        with open(
            memo_file,
            "w",
            encoding="utf-8",
        ) as f:

            f.write(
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

    county_data = pd.read_csv(
        CLAIMS_NRI_FILE,
        dtype={
            "countyCode": str,
        },
    )

    shap_data = pd.read_csv(
        SHAP_FILE
    )

    return (
        county_data,
        shap_data,
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 72)
    print("CHECKPOINT 2 — RISK MEMO AGENT V1")
    print("=" * 72)

    (
        county_data,
        shap_data,
    ) = load_inputs()

    print(
        f"\nCounty evidence rows: "
        f"{len(county_data):,}"
    )

    print(
        f"SHAP features:        "
        f"{len(shap_data):,}"
    )

    agent = RiskMemoAgentV1(
        county_data,
        shap_data,
    )

    # Demo county used in Checkpoint 1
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
        "County evidence retrieved."
    )

    agent.validate(
        evidence
    )

    print(
        "Evidence validation: PASS"
    )

    shap_drivers = (
        agent.retrieve_shap_drivers(
            top_n=5
        )
    )

    print(
        "SHAP evidence retrieved."
    )

    memo = agent.generate_memo(
        evidence,
        shap_drivers,
    )

    print("\n")
    print(memo)

    (
        json_file,
        memo_file,
    ) = agent.save(
        county,
        evidence,
        shap_drivers,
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
        "\n✓ Risk Memo Agent V1 completed successfully."
    )