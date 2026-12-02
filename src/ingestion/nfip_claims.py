from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import requests


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

BASE_URL = "https://www.fema.gov/api/open/v3/NfipClaims"

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Data ingestion
# ---------------------------------------------------------

def fetch_nfip_claims(state="TX", limit=5000):
    """
    Fetch NFIP Redacted Claims v3 records from OpenFEMA.
    """

    params = {
        "$filter": f"state eq '{state}'",
        "$top": limit,
        "$format": "json",
    }

    print("=" * 65)
    print("NFIP REDACTED CLAIMS V3 INGESTION")
    print("=" * 65)

    print(f"State:             {state}")
    print(f"Requested records: {limit:,}")
    print(f"Endpoint:          {BASE_URL}")

    print("\nConnecting to OpenFEMA...")

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=120,
    )

    print(f"HTTP status: {response.status_code}")

    response.raise_for_status()

    payload = response.json()

    records = payload.get("NfipClaims", [])

    if not records:
        raise ValueError(
            f"No NFIP v3 claim records returned for {state}."
        )

    df = pd.DataFrame(records)

    print(f"Records received:  {len(df):,}")
    print(f"Columns received:  {len(df.columns):,}")

    return df


# ---------------------------------------------------------
# Basic validation
# ---------------------------------------------------------

def validate_claims(df):
    print("\n" + "=" * 65)
    print("DATA QUALITY CHECK")
    print("=" * 65)

    important_columns = [
        "state",
        "countyCode",
        "censusGeoid",
        "dateOfLoss",
        "yearOfLoss",
        "amountPaidOnBuildingClaim",
        "amountPaidOnContentsClaim",
        "amountPaidOnIncreasedCostOfComplianceClaim",
        "floodEvent",
        "ratedFloodZone",
        "latitude",
        "longitude",
    ]

    for column in important_columns:

        if column in df.columns:

            missing = df[column].isna().sum()
            missing_pct = (missing / len(df)) * 100

            print(
                f"{column:<45} "
                f"missing={missing:>6,} "
                f"({missing_pct:>6.2f}%)"
            )

        else:

            print(f"{column:<45} NOT FOUND")


# ---------------------------------------------------------
# Derived target
# ---------------------------------------------------------

def create_claim_payment_target(df):

    payment_columns = [
        "amountPaidOnBuildingClaim",
        "amountPaidOnContentsClaim",
        "amountPaidOnIncreasedCostOfComplianceClaim",
    ]

    for column in payment_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        ).fillna(0)

    df["totalClaimPayment"] = (
        df["amountPaidOnBuildingClaim"]
        + df["amountPaidOnContentsClaim"]
        + df["amountPaidOnIncreasedCostOfComplianceClaim"]
    )

    return df


# ---------------------------------------------------------
# Dataset summary
# ---------------------------------------------------------

def summarize_claims(df):

    print("\n" + "=" * 65)
    print("CHECKPOINT 1 DATA SUMMARY")
    print("=" * 65)

    print(f"Records:            {len(df):,}")
    print(f"Columns:            {len(df.columns):,}")

    if "yearOfLoss" in df.columns:
        print(
            f"Loss years:         "
            f"{df['yearOfLoss'].min()} - {df['yearOfLoss'].max()}"
        )

    if "countyCode" in df.columns:
        print(
            f"Counties represented: "
            f"{df['countyCode'].nunique():,}"
        )

    if "totalClaimPayment" in df.columns:

        print(
            f"Total claim payment: "
            f"${df['totalClaimPayment'].sum():,.2f}"
        )

        print(
            f"Average payment:     "
            f"${df['totalClaimPayment'].mean():,.2f}"
        )

        print(
            f"Median payment:      "
            f"${df['totalClaimPayment'].median():,.2f}"
        )


# ---------------------------------------------------------
# Save
# ---------------------------------------------------------

def save_claims(df, state):

    output_path = (
        RAW_DIR /
        f"nfip_claims_v3_{state.lower()}.parquet"
    )

    df.to_parquet(
        output_path,
        index=False,
    )

    print(f"\nSaved: {output_path}")

    return output_path


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":

    STATE = "TX"
    LIMIT = 5000

    claims_df = fetch_nfip_claims(
        state=STATE,
        limit=LIMIT,
    )

    validate_claims(claims_df)

    claims_df = create_claim_payment_target(
        claims_df
    )

    summarize_claims(claims_df)

    save_claims(
        claims_df,
        STATE,
    )

    print("\n✓ NFIP Claims v3 pipeline completed successfully.")
    print(
        "Run timestamp:",
        datetime.now(timezone.utc).isoformat()
    )