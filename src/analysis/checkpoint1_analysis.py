from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


CLAIMS_FILE = Path("data/raw/nfip_claims_tx_2024.parquet")
POLICIES_FILE = Path("data/raw/nfip_policies_tx_2024_sample.parquet")

OUTPUT_DIR = Path("outputs/checkpoint1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():

    claims = pd.read_parquet(CLAIMS_FILE)
    policies = pd.read_parquet(POLICIES_FILE)

    print("=" * 70)
    print("CHECKPOINT 1 ANALYSIS")
    print("=" * 70)

    print(f"Claims:   {len(claims):,}")
    print(f"Policies: {len(policies):,}")

    return claims, policies


def prepare_claims(df):

    payment_columns = [
        "amountPaidOnBuildingClaim",
        "amountPaidOnContentsClaim",
        "amountPaidOnIncreasedCostOfComplianceClaim",
    ]

    # Preserve missingness before creating total payment
    df["payment_data_available"] = (
        df[payment_columns].notna().any(axis=1)
    )

    for column in payment_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df["totalClaimPayment"] = (
        df[payment_columns]
        .fillna(0)
        .sum(axis=1)
    )

    return df


def claims_summary(df):

    print("\n" + "=" * 70)
    print("TX 2024 CLAIMS SUMMARY")
    print("=" * 70)

    print(f"Claims:               {len(df):,}")

    valid_county = df["countyCode"].notna().sum()

    print(f"Claims with county:   {valid_county:,}")
    print(
        f"Unique counties:      "
        f"{df['countyCode'].nunique():,}"
    )

    payment_df = df[
        df["payment_data_available"]
    ]

    print(
        f"Payment-known claims: "
        f"{len(payment_df):,}"
    )

    print(
        f"Total payments:       "
        f"${payment_df['totalClaimPayment'].sum():,.2f}"
    )

    print(
        f"Average payment:      "
        f"${payment_df['totalClaimPayment'].mean():,.2f}"
    )

    print(
        f"Median payment:       "
        f"${payment_df['totalClaimPayment'].median():,.2f}"
    )


def county_analysis(df):

    valid = df.dropna(
        subset=["countyCode"]
    ).copy()

    valid["countyCode"] = (
        valid["countyCode"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(5)
    )

    county = (
        valid.groupby(
            "countyCode",
            as_index=False,
        )
        .agg(
            claim_count=("id", "count"),
            total_claim_payment=(
                "totalClaimPayment",
                "sum",
            ),
            average_claim_payment=(
                "totalClaimPayment",
                "mean",
            ),
        )
    )

    county = county.sort_values(
        "claim_count",
        ascending=False,
    )

    county.to_csv(
        OUTPUT_DIR / "tx_2024_county_claims.csv",
        index=False,
    )

    print("\nTop 10 counties by claim count:")
    print(
        county.head(10).to_string(
            index=False
        )
    )

    return county


def policy_summary(df):

    print("\n" + "=" * 70)
    print("POLICY SAMPLE SUMMARY")
    print("=" * 70)

    print(f"Sample records:       {len(df):,}")

    valid_geoid = (
        df["censusGeoid"]
        .dropna()
        .astype(str)
    )

    print(
        f"Counties represented: "
        f"{valid_geoid.str[:5].nunique():,}"
    )

    print(
        "\nNOTE: Policy data is a controlled "
        "10,000-record prototype sample."
    )

    print(
        "No statewide frequency estimate is "
        "reported from this sample."
    )


def create_charts(county):

    # Chart 1
    top_claims = county.head(10).copy()

    plt.figure(figsize=(10, 6))

    plt.bar(
        top_claims["countyCode"],
        top_claims["claim_count"],
    )

    plt.title(
        "Texas 2024 NFIP Claims — Top Counties"
    )

    plt.xlabel("County FIPS")
    plt.ylabel("Number of Claims")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_counties_claim_count.png",
        dpi=200,
    )

    plt.close()

    # Chart 2
    top_loss = (
        county.sort_values(
            "total_claim_payment",
            ascending=False,
        )
        .head(10)
    )

    plt.figure(figsize=(10, 6))

    plt.bar(
        top_loss["countyCode"],
        top_loss["total_claim_payment"],
    )

    plt.title(
        "Texas 2024 NFIP Claims — Highest Total Payments"
    )

    plt.xlabel("County FIPS")
    plt.ylabel("Total Claim Payments ($)")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_counties_total_payment.png",
        dpi=200,
    )

    plt.close()

    print(
        f"\nCharts saved to: {OUTPUT_DIR}"
    )


if __name__ == "__main__":

    claims, policies = load_data()

    claims = prepare_claims(
        claims
    )

    claims_summary(
        claims
    )

    county = county_analysis(
        claims
    )

    policy_summary(
        policies
    )

    create_charts(
        county
    )

    print(
        "\n✓ Checkpoint 1 analysis complete."
    )