from pathlib import Path
import pandas as pd


INPUT_FILE = Path("data/raw/nfip_claims_tx_2024.parquet")
OUTPUT_FILE = Path("data/modeling/tx_2024_severity_modeling.parquet")


def load_data():
    df = pd.read_parquet(INPUT_FILE)

    print("=" * 70)
    print("CHECKPOINT 2 — SEVERITY MODELING DATASET")
    print("=" * 70)
    print(f"Raw claims: {len(df):,}")
    print(f"Raw features: {len(df.columns):,}")

    return df


def create_target(df):
    payment_cols = [
        "amountPaidOnBuildingClaim",
        "amountPaidOnContentsClaim",
        "amountPaidOnIncreasedCostOfComplianceClaim",
    ]

    # Keep only records where payment information exists.
    df["payment_data_available"] = (
        df[payment_cols].notna().any(axis=1)
    )

    df = df[
        df["payment_data_available"]
    ].copy()

    for col in payment_cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        ).fillna(0)

    df["totalClaimPayment"] = (
        df[payment_cols].sum(axis=1)
    )

    # Severity model should focus on positive paid losses.
    df = df[
        df["totalClaimPayment"] > 0
    ].copy()

    print(
        f"Claims with positive payment: "
        f"{len(df):,}"
    )

    return df


def select_features(df):
    """
    Select fields available at or before risk assessment.
    Avoid direct payment/damage fields that would leak the target.
    """

    candidate_features = [
        # Geographic / hazard
        "countyCode",
        "ratedFloodZone",
        "floodZoneCurrent",

        # Building characteristics
        "occupancyType",
        "numberOfFloorsInTheInsuredBuilding",
        "elevatedBuildingIndicator",
        "postFIRMConstructionIndicator",
        "primaryResidenceIndicator",
        "rentalPropertyIndicator",
        "foundationType",
        "basementEnclosureCrawlspaceType",

        # Elevation
        "elevationDifference",
        "baseFloodElevation",
        "lowestAdjacentGrade",
        "lowestFloorElevation",

        # Insurance coverage
        "totalBuildingInsuranceCoverage",
        "totalContentsInsuranceCoverage",

        # Community
        "crsClassCode",

        # Target
        "totalClaimPayment",
    ]

    available = [
        col for col in candidate_features
        if col in df.columns
    ]

    missing = [
        col for col in candidate_features
        if col not in df.columns
    ]

    print("\nAvailable modeling fields:")
    for col in available:
        print(f"  ✓ {col}")

    if missing:
        print("\nRequested fields not present:")
        for col in missing:
            print(f"  - {col}")

    model_df = df[available].copy()

    return model_df


def clean_features(df):
    if "countyCode" in df.columns:
        df["countyCode"] = (
            df["countyCode"]
            .astype("string")
            .str.replace(".0", "", regex=False)
            .str.zfill(5)
        )

    categorical = [
        "countyCode",
        "ratedFloodZone",
        "floodZoneCurrent",
        "occupancyType",
        "foundationType",
        "basementEnclosureCrawlspaceType",
    ]

    boolean_cols = [
        "elevatedBuildingIndicator",
        "postFIRMConstructionIndicator",
        "primaryResidenceIndicator",
        "rentalPropertyIndicator",
    ]

    for col in categorical:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype("string")
                .fillna("Unknown")
            )

    for col in boolean_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype("boolean")
                .astype("Int64")
            )

    return df


def summarize(df):
    print("\n" + "=" * 70)
    print("SEVERITY DATASET SUMMARY")
    print("=" * 70)

    print(f"Rows:     {len(df):,}")
    print(f"Features: {len(df.columns) - 1}")
    print(f"Target:   totalClaimPayment")

    print(
        f"\nTarget mean:   "
        f"${df['totalClaimPayment'].mean():,.2f}"
    )

    print(
        f"Target median: "
        f"${df['totalClaimPayment'].median():,.2f}"
    )

    print(
        f"Target max:    "
        f"${df['totalClaimPayment'].max():,.2f}"
    )

    print("\nMissingness:")

    missing = (
        df.isna()
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    for col, pct in missing.items():
        print(f"{col:<40} {pct:>6.2f}%")


def save(df):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print(f"\nSaved → {OUTPUT_FILE}")


if __name__ == "__main__":
    claims = load_data()

    claims = create_target(
        claims
    )

    model_df = select_features(
        claims
    )

    model_df = clean_features(
        model_df
    )

    summarize(
        model_df
    )

    save(
        model_df
    )

    print(
        "\n✓ Severity modeling dataset ready."
    )