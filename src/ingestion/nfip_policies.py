from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import requests


BASE_URL = "https://www.fema.gov/api/open/v3/NfipPolicies"

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def fetch_nfip_policies(state="TX", limit=5000):
    """Fetch NFIP Redacted Policies v3 records from OpenFEMA."""

    params = {
        "$filter": f"propertyState eq '{state}'",
        "$top": limit,
        "$format": "json",
    }

    print("=" * 65)
    print("NFIP REDACTED POLICIES V3 INGESTION")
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
    records = payload.get("NfipPolicies", [])

    if not records:
        raise ValueError(
            f"No NFIP v3 policy records returned for {state}."
        )

    df = pd.DataFrame(records)

    print(f"Records received:  {len(df):,}")
    print(f"Columns received:  {len(df.columns):,}")

    return df


def validate_policies(df):
    print("\n" + "=" * 65)
    print("DATA QUALITY CHECK")
    print("=" * 65)

    important_columns = [
        "propertyState",
        "censusGeoid",
        "policyCount",
        "policyEffectiveDate",
        "policyTerminationDate",
        "policyCost",
        "totalInsurancePremiumOfThePolicy",
        "totalBuildingInsuranceCoverage",
        "totalContentsInsuranceCoverage",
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


def prepare_dates(df):

    df["policyEffectiveDate"] = pd.to_datetime(
        df["policyEffectiveDate"],
        errors="coerce",
        utc=True,
    )

    df["policyTerminationDate"] = pd.to_datetime(
        df["policyTerminationDate"],
        errors="coerce",
        utc=True,
    )

    return df


def summarize_policies(df):

    print("\n" + "=" * 65)
    print("CHECKPOINT 1 POLICY SUMMARY")
    print("=" * 65)

    print(f"Records:           {len(df):,}")
    print(f"Columns:           {len(df.columns):,}")

    if "censusGeoid" in df.columns:

        valid_geoids = df["censusGeoid"].dropna().astype(str)

        county_fips = valid_geoids.str[:5]

        print(
            f"Counties represented: "
            f"{county_fips.nunique():,}"
        )

    if "policyEffectiveDate" in df.columns:

        valid_dates = df["policyEffectiveDate"].dropna()

        if not valid_dates.empty:

            print(
                f"Effective-date range: "
                f"{valid_dates.min().date()} - "
                f"{valid_dates.max().date()}"
            )

    if "policyCount" in df.columns:

        policy_count = pd.to_numeric(
            df["policyCount"],
            errors="coerce",
        )

        print(
            f"Policy-count total: "
            f"{policy_count.sum():,.0f}"
        )


def save_policies(df, state):

    output_path = (
        RAW_DIR /
        f"nfip_policies_v3_{state.lower()}.parquet"
    )

    df.to_parquet(
        output_path,
        index=False,
    )

    print(f"\nSaved: {output_path}")

    return output_path


if __name__ == "__main__":

    STATE = "TX"
    LIMIT = 5000

    policies_df = fetch_nfip_policies(
        state=STATE,
        limit=LIMIT,
    )

    validate_policies(
        policies_df
    )

    policies_df = prepare_dates(
        policies_df
    )

    summarize_policies(
        policies_df
    )

    save_policies(
        policies_df,
        STATE,
    )

    print("\n✓ NFIP Policies v3 pipeline completed successfully.")

    print(
        "Run timestamp:",
        datetime.now(timezone.utc).isoformat()
    )