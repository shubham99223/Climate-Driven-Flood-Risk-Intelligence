from pathlib import Path

import pandas as pd


INPUT_FILE = Path("data/raw/nfip_claims_v3_tx.parquet")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "nfip_claims_county_year_tx.parquet"


def load_claims():
    print("=" * 65)
    print("NFIP COUNTY-YEAR AGGREGATION")
    print("=" * 65)

    print(f"\nLoading: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)

    print(f"Input records: {len(df):,}")
    print(f"Input columns: {len(df.columns):,}")

    return df


def prepare_claims(df):
    """Prepare geographic and payment fields for aggregation."""

    required = [
        "state",
        "countyCode",
        "yearOfLoss",
        "totalClaimPayment",
    ]

    missing_columns = [
        col for col in required
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    original_rows = len(df)

    # County FIPS must be present for geographic aggregation.
    df = df.dropna(
        subset=["countyCode", "yearOfLoss"]
    ).copy()

    # Keep FIPS as a string and preserve leading zeros.
    df["countyCode"] = (
        df["countyCode"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(5)
    )

    df["yearOfLoss"] = pd.to_numeric(
        df["yearOfLoss"],
        errors="coerce",
    )

    df["totalClaimPayment"] = pd.to_numeric(
        df["totalClaimPayment"],
        errors="coerce",
    )

    df = df.dropna(subset=["yearOfLoss"])

    df["yearOfLoss"] = df["yearOfLoss"].astype(int)

    removed = original_rows - len(df)

    print("\nPreparation:")
    print(f"Rows retained: {len(df):,}")
    print(f"Rows removed:  {removed:,}")

    return df


def aggregate_county_year(df):
    """Aggregate individual NFIP claims to county-year observations."""

    grouped = (
        df.groupby(
            ["state", "countyCode", "yearOfLoss"],
            as_index=False,
        )
        .agg(
            claim_count=("id", "count"),
            total_claim_payment=("totalClaimPayment", "sum"),
            average_claim_payment=("totalClaimPayment", "mean"),
            median_claim_payment=("totalClaimPayment", "median"),
        )
    )

    return grouped


def validate_aggregation(raw_df, aggregated_df):
    print("\n" + "=" * 65)
    print("AGGREGATION VALIDATION")
    print("=" * 65)

    valid_raw = raw_df.dropna(
        subset=["countyCode", "yearOfLoss"]
    )

    raw_claims = len(valid_raw)
    aggregated_claims = aggregated_df["claim_count"].sum()

    print(f"Raw claims with county/year: {raw_claims:,}")
    print(f"Aggregated claim count:      {aggregated_claims:,}")

    if raw_claims == aggregated_claims:
        print("Claim-count reconciliation:  PASS")
    else:
        print("Claim-count reconciliation:  FAIL")

    raw_payment = valid_raw["totalClaimPayment"].sum()
    aggregated_payment = aggregated_df["total_claim_payment"].sum()

    difference = abs(raw_payment - aggregated_payment)

    print(
        f"Raw total payments:          "
        f"${raw_payment:,.2f}"
    )

    print(
        f"Aggregated payments:         "
        f"${aggregated_payment:,.2f}"
    )

    print(
        f"Payment difference:          "
        f"${difference:,.2f}"
    )


def summarize(aggregated_df):
    print("\n" + "=" * 65)
    print("COUNTY-YEAR DATASET SUMMARY")
    print("=" * 65)

    print(
        f"County-year observations: "
        f"{len(aggregated_df):,}"
    )

    print(
        f"Unique counties:          "
        f"{aggregated_df['countyCode'].nunique():,}"
    )

    print(
        f"Year range:               "
        f"{aggregated_df['yearOfLoss'].min()} - "
        f"{aggregated_df['yearOfLoss'].max()}"
    )

    print(
        f"Total claims represented: "
        f"{aggregated_df['claim_count'].sum():,}"
    )

    print("\nTop 10 county-years by total claim payment:")

    top = (
        aggregated_df
        .sort_values(
            "total_claim_payment",
            ascending=False,
        )
        .head(10)
    )

    print(
        top[
            [
                "countyCode",
                "yearOfLoss",
                "claim_count",
                "total_claim_payment",
                "average_claim_payment",
            ]
        ].to_string(index=False)
    )


def save_dataset(df):
    df.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    claims = load_claims()

    prepared_claims = prepare_claims(
        claims
    )

    county_year = aggregate_county_year(
        prepared_claims
    )

    validate_aggregation(
        claims,
        county_year,
    )

    summarize(
        county_year
    )

    save_dataset(
        county_year
    )

    print(
        "\n✓ County-year aggregation completed successfully."
    )