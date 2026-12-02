from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


DATA_FILE = Path(
    "outputs/checkpoint1/tx_2024_county_claims.csv"
)

OUTPUT_DIR = Path(
    "outputs/checkpoint1/agent_memos"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


class RiskMemoAgent:
    """
    Checkpoint 1 prototype of the regional flood-risk memo agent.

    The agent is evidence-grounded:
    - uses supplied analytical outputs only
    - distinguishes observed statistics from predictions
    - never invents unavailable model results
    - explicitly reports missing components
    """

    def __init__(self, county_data):
        self.county_data = county_data.copy()

        self.county_data["countyCode"] = (
            self.county_data["countyCode"]
            .astype(str)
            .str.replace(".0", "", regex=False)
            .str.zfill(5)
        )

    def retrieve_evidence(self, county_code):
        """
        Retrieve structured evidence for one county.
        """

        county_code = str(county_code).zfill(5)

        result = self.county_data[
            self.county_data["countyCode"]
            == county_code
        ]

        if result.empty:
            raise ValueError(
                f"No evidence found for county {county_code}"
            )

        row = result.iloc[0]

        evidence = {
            "region": {
                "county_fips": county_code,
                "state": "TX",
                "year": 2024,
            },

            "observed_claims": {
                "claim_count": int(
                    row["claim_count"]
                ),

                "total_claim_payment": float(
                    row["total_claim_payment"]
                ),

                "average_claim_payment": float(
                    row["average_claim_payment"]
                ),
            },

            "source": {
                "dataset": "FEMA NFIP Redacted Claims v3",
                "aggregation": "County-level",
                "observation_type": "Observed historical claims",
            },

            # Future modeling components
            "frequency_model": None,
            "severity_model": None,
            "shap_drivers": None,
            "nri_comparison": None,
            "uncertainty": None,
        }

        return evidence

    def validate_evidence(self, evidence):
        """
        Verify that required observed fields exist.
        """

        required = [
            "region",
            "observed_claims",
            "source",
        ]

        for field in required:

            if field not in evidence:
                raise ValueError(
                    f"Missing evidence section: {field}"
                )

        claims = evidence["observed_claims"]

        if claims["claim_count"] < 0:
            raise ValueError(
                "Claim count cannot be negative."
            )

        if claims["total_claim_payment"] < 0:
            raise ValueError(
                "Total claim payment cannot be negative."
            )

        return True

    def generate_memo(self, evidence):
        """
        Generate a fixed-schema memo from verified evidence.
        """

        self.validate_evidence(evidence)

        region = evidence["region"]
        claims = evidence["observed_claims"]

        memo = f"""
REGIONAL FLOOD RISK MEMO
============================================================

REGION
County FIPS: {region['county_fips']}
State: {region['state']}
Analysis Year: {region['year']}

RISK SUMMARY
------------------------------------------------------------
This county recorded {claims['claim_count']:,} NFIP flood
claims in the 2024 dataset.

OBSERVED LOSS
------------------------------------------------------------
Total Claim Payments:
${claims['total_claim_payment']:,.2f}

Average Claim Payment:
${claims['average_claim_payment']:,.2f}

MODEL RESULT
------------------------------------------------------------
Predictive frequency and severity models are not yet
available in Checkpoint 1.

The statistics above represent observed historical
claims and are not predictive risk estimates.

MAIN DRIVERS
------------------------------------------------------------
SHAP-based risk drivers are not yet available.

Driver explanations will be populated after the
frequency and severity models are trained.

NRI COMPARISON
------------------------------------------------------------
FEMA National Risk Index comparison has not yet
been integrated.

UNCERTAINTY
------------------------------------------------------------
Predictive uncertainty intervals are not yet available.

MITIGATION / NEXT ANALYSIS
------------------------------------------------------------
Next analysis should combine this county's observed
claims with NFIP policy-year exposure, storm-event
history, socioeconomic vulnerability, and FEMA NRI
information before producing a mitigation recommendation.

LIMITATIONS
------------------------------------------------------------
This Checkpoint 1 memo uses observed FEMA NFIP Claims
v3 data only.

It should not be interpreted as a complete regional
risk assessment or as a predictive insurance-risk score.

DATA SOURCE
------------------------------------------------------------
FEMA NFIP Redacted Claims v3
County-level aggregation
Analysis year: 2024
============================================================
""".strip()

        return memo

    def save_outputs(
        self,
        county_code,
        evidence,
        memo,
    ):
        """
        Save machine-readable evidence and human-readable memo.
        """

        county_code = str(county_code).zfill(5)

        json_file = (
            OUTPUT_DIR /
            f"county_{county_code}_evidence.json"
        )

        memo_file = (
            OUTPUT_DIR /
            f"county_{county_code}_risk_memo.txt"
        )

        evidence["generated_at"] = (
            datetime.now(timezone.utc).isoformat()
        )

        with open(
            json_file,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                evidence,
                file,
                indent=2,
            )

        with open(
            memo_file,
            "w",
            encoding="utf-8",
        ) as file:

            file.write(memo)

        return json_file, memo_file


def load_county_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"County dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(
        DATA_FILE,
        dtype={
            "countyCode": str,
        },
    )

    return df


if __name__ == "__main__":

    print("=" * 70)
    print("FLOOD RISK MEMO AGENT — CHECKPOINT 1")
    print("=" * 70)

    county_data = load_county_data()

    print(
        f"\nLoaded county evidence for "
        f"{len(county_data):,} counties."
    )

    agent = RiskMemoAgent(
        county_data
    )

    # Highest-claim county in our current analysis
    county = (
        county_data
        .sort_values(
            "claim_count",
            ascending=False,
        )
        .iloc[0]["countyCode"]
    )

    county = str(county).zfill(5)

    print(
        f"Selected demonstration county: "
        f"{county}"
    )

    print("\nRetrieving evidence...")

    evidence = agent.retrieve_evidence(
        county
    )

    print("Evidence retrieved.")

    print("Validating evidence...")

    agent.validate_evidence(
        evidence
    )

    print("Evidence validation: PASS")

    print("\nGenerating regional risk memo...")

    memo = agent.generate_memo(
        evidence
    )

    print("\n")
    print(memo)

    json_file, memo_file = agent.save_outputs(
        county,
        evidence,
        memo,
    )

    print("\nOUTPUT FILES")
    print("-" * 70)

    print(
        f"Evidence: {json_file}"
    )

    print(
        f"Memo:     {memo_file}"
    )

    print(
        "\n✓ Risk Memo Agent V0 completed successfully."
    )