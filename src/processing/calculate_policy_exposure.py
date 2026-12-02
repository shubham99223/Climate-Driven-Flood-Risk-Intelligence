from pathlib import Path

import pandas as pd


INPUT_FILE = Path("data/raw/nfip_policies_v3_tx.parquet")

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "nfip_policy_exposure_county_year_tx.parquet"


def load_policies():

    print("=" * 70)
    print("NFIP POLICY-YEAR EXPOSURE CALCULATION")
    print("=" * 70)

    print(f"\nLoading: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)

    print(f"Input records: {len(df):,}")
    print(f"Input columns: {len(df.columns):,}")

    return df


def prepare_policies(df):

    required = [
        "propertyState",
        "censusGeoid",
        "policyCount",
        "policyEffectiveDate",
        "policyTerminationDate",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing: {missing}"
        )

    original_rows = len(df)

    df = df.dropna(
        subset=[
            "censusGeoid",
            "policyEffectiveDate",
            "policyTerminationDate",
        ]
    ).copy()

    # Census GEOID → first five digits = county FIPS
    df["censusGeoid"] = (
        df["censusGeoid"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(12)
    )

    df["countyCode"] = df["censusGeoid"].str[:5]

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

    df["policyCount"] = pd.to_numeric(
        df["policyCount"],
        errors="coerce",
    ).fillna(1)

    df = df.dropna(
        subset=[
            "policyEffectiveDate",
            "policyTerminationDate",
        ]
    )

    # Remove invalid date ranges.
    df = df[
        df["policyTerminationDate"]
        >= df["policyEffectiveDate"]
    ].copy()

    removed = original_rows - len(df)

    print("\nPreparation:")
    print(f"Rows retained: {len(df):,}")
    print(f"Rows removed:  {removed:,}")

    return df


def expand_policy_years(df):
    """
    Split each policy record across calendar years and calculate
    fractional policy-year exposure.
    """

    exposure_records = []

    for row in df.itertuples(index=False):

        start = row.policyEffectiveDate
        end = row.policyTerminationDate

        for year in range(start.year, end.year + 1):

            year_start = pd.Timestamp(
                year=year,
                month=1,
                day=1,
                tz="UTC",
            )

            year_end = pd.Timestamp(
                year=year,
                month=12,
                day=31,
                tz="UTC",
            )

            exposure_start = max(start, year_start)
            exposure_end = min(end, year_end)

            days_covered = (
                exposure_end - exposure_start
            ).days + 1

            if days_covered <= 0:
                continue

            days_in_year = (
                pd.Timestamp(
                    year=year + 1,
                    month=1,
                    day=1,
                    tz="UTC",
                )
                -
                pd.Timestamp(
                    year=year,
                    month=1,
                    day=1,
                    tz="UTC",
                )
            ).days

            policy_year_exposure = (
                days_covered
                / days_in_year
                * row.policyCount
            )

            exposure_records.append(
                {
                    "state": row.propertyState,
                    "countyCode": row.countyCode,
                    "year": year,
                    "policy_records": 1,
                    "policy_count": row.policyCount,
                    "covered_days": days_covered,
                    "policy_year_exposure": policy_year_exposure,
                }
            )

    exposure_df = pd.DataFrame(
        exposure_records
    )

    return exposure_df


def aggregate_exposure(df):

    county_year = (
        df.groupby(
            [
                "state",
                "countyCode",
                "year",
            ],
            as_index=False,
        )
        .agg(
            policy_records=(
                "policy_records",
                "sum",
            ),
            policy_count=(
                "policy_count",
                "sum",
            ),
            covered_days=(
                "covered_days",
                "sum",
            ),
            policy_year_exposure=(
                "policy_year_exposure",
                "sum",
            ),
        )
    )

    return county_year


def summarize(df):

    print("\n" + "=" * 70)
    print("POLICY-YEAR EXPOSURE SUMMARY")
    print("=" * 70)

    print(
        f"County-year observations: "
        f"{len(df):,}"
    )

    print(
        f"Unique counties:          "
        f"{df['countyCode'].nunique():,}"
    )

    print(
        f"Year range:               "
        f"{df['year'].min()} - "
        f"{df['year'].max()}"
    )

    print(
        f"Total policy-year exposure: "
        f"{df['policy_year_exposure'].sum():,.2f}"
    )

    print("\nTop 10 county-years by exposure:")

    top = (
        df.sort_values(
            "policy_year_exposure",
            ascending=False,
        )
        .head(10)
    )

    print(
        top[
            [
                "countyCode",
                "year",
                "policy_records",
                "policy_count",
                "policy_year_exposure",
            ]
        ].to_string(
            index=False
        )
    )


def save_exposure(df):

    df.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"\nSaved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":

    policies = load_policies()

    policies = prepare_policies(
        policies
    )

    expanded = expand_policy_years(
        policies
    )

    print(
        f"\nExpanded policy-year rows: "
        f"{len(expanded):,}"
    )

    county_year_exposure = aggregate_exposure(
        expanded
    )

    summarize(
        county_year_exposure
    )

    save_exposure(
        county_year_exposure
    )

    print(
        "\n✓ Policy-year exposure calculation "
        "completed successfully."
    )