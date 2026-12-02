from pathlib import Path
import time

import pandas as pd
import requests


# ============================================================
# CONFIGURATION
# ============================================================

BASE_URL = "https://www.fema.gov/api/open/v3/NfipClaims"

STATE = "TX"
YEARS = list(range(2020, 2025))

BATCH_SIZE = 1000

RAW_DIR = Path("data/raw/multiyear_claims")
PROCESSED_DIR = Path("data/processed")

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "nfip_claims_county_year_tx_2020_2024.parquet"
)


# ============================================================
# PAYMENT FIELDS
# ============================================================

PAYMENT_COLUMNS = [
    "amountPaidOnBuildingClaim",
    "amountPaidOnContentsClaim",
    "amountPaidOnIncreasedCostOfComplianceClaim",
]


# ============================================================
# DOWNLOAD ONE YEAR
# ============================================================

def download_year(year):

    output_file = (
        RAW_DIR
        / f"nfip_claims_tx_{year}.parquet"
    )

    # --------------------------------------------------------
    # Resume support
    # --------------------------------------------------------

    if output_file.exists():

        df = pd.read_parquet(
            output_file
        )

        print(
            f"\n✓ {year} already exists "
            f"({len(df):,} records)"
        )

        return df

    print("\n" + "=" * 72)
    print(
        f"DOWNLOADING TEXAS NFIP CLAIMS — {year}"
    )
    print("=" * 72)

    all_records = []

    skip = 0
    batch_number = 0

    filter_expression = (
        f"state eq '{STATE}' "
        f"and yearOfLoss eq {year}"
    )

    while True:

        params = {
            "$filter":
                filter_expression,

            "$top":
                BATCH_SIZE,

            "$skip":
                skip,

            "$orderby":
                "id",

            "$format":
                "json",
        }

        response = requests.get(
            BASE_URL,
            params=params,
            timeout=120,
        )

        response.raise_for_status()

        payload = response.json()

        records = payload.get(
            "NfipClaims",
            [],
        )

        if not records:
            break

        batch_number += 1

        all_records.extend(
            records
        )

        print(
            f"Batch {batch_number:>3} | "
            f"{len(records):>5,} records | "
            f"Total {len(all_records):>7,}"
        )

        if len(records) < BATCH_SIZE:
            break

        skip += len(records)

        # Small pause to avoid hammering FEMA API
        time.sleep(0.10)

    if not all_records:

        print(
            f"WARNING: No claims returned "
            f"for {year}"
        )

        return pd.DataFrame()

    df = pd.DataFrame(
        all_records
    )

    df.to_parquet(
        output_file,
        index=False,
    )

    print(
        f"\nSaved {year} raw claims → "
        f"{output_file}"
    )

    print(
        f"Records: {len(df):,}"
    )

    return df


# ============================================================
# PREPARE CLAIMS
# ============================================================

def prepare_claims(df, year):

    if df.empty:
        return df

    required = [
        "state",
        "countyCode",
        "yearOfLoss",
    ]

    for column in required:

        if column not in df.columns:

            raise ValueError(
                f"Missing required field: "
                f"{column}"
            )

    df = df.copy()

    # --------------------------------------------------------
    # County FIPS
    # --------------------------------------------------------

    df["countyCode"] = (
        df["countyCode"]
        .astype("string")
        .str.replace(
            ".0",
            "",
            regex=False,
        )
        .str.zfill(5)
    )

    # Remove records without county
    df = df.dropna(
        subset=[
            "countyCode"
        ]
    )

    # --------------------------------------------------------
    # Payments
    # --------------------------------------------------------

    available_payment_columns = [
        column
        for column in PAYMENT_COLUMNS
        if column in df.columns
    ]

    if not available_payment_columns:

        raise ValueError(
            "No NFIP payment fields found."
        )

    # Important:
    # A missing payment is NOT automatically treated
    # as a known zero-payment claim.
    df["payment_known"] = (
        df[
            available_payment_columns
        ]
        .notna()
        .any(axis=1)
    )

    for column in available_payment_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Sum payment components only for rows where
    # at least one payment field is known.
    payment_values = (
        df[
            available_payment_columns
        ]
        .fillna(0)
        .sum(axis=1)
    )

    df["total_claim_payment"] = (
        payment_values.where(
            df["payment_known"]
        )
    )

    df["yearOfLoss"] = pd.to_numeric(
        df["yearOfLoss"],
        errors="coerce",
    )

    # Safety check
    wrong_year = (
        df["yearOfLoss"] != year
    ).sum()

    if wrong_year:

        raise ValueError(
            f"{wrong_year} records do not "
            f"match requested year {year}"
        )

    return df


# ============================================================
# AGGREGATE COUNTY-YEAR
# ============================================================

def aggregate_year(df):

    if df.empty:
        return pd.DataFrame()

    # --------------------------------------------------------
    # Core claim counts
    # --------------------------------------------------------

    core = (
        df.groupby(
            [
                "state",
                "countyCode",
                "yearOfLoss",
            ],
            as_index=False,
        )
        .agg(
            claim_count=(
                "countyCode",
                "size",
            ),

            payment_known_claims=(
                "payment_known",
                "sum",
            ),

            total_claim_payment=(
                "total_claim_payment",
                "sum",
            ),
        )
    )

    # --------------------------------------------------------
    # Severity statistics only among claims where
    # payment information is actually known.
    # --------------------------------------------------------

    known = df[
        df["payment_known"]
    ].copy()

    if not known.empty:

        severity = (
            known.groupby(
                [
                    "state",
                    "countyCode",
                    "yearOfLoss",
                ],
                as_index=False,
            )
            .agg(
                average_claim_payment=(
                    "total_claim_payment",
                    "mean",
                ),

                median_claim_payment=(
                    "total_claim_payment",
                    "median",
                ),

                max_claim_payment=(
                    "total_claim_payment",
                    "max",
                ),
            )
        )

        summary = core.merge(
            severity,
            on=[
                "state",
                "countyCode",
                "yearOfLoss",
            ],
            how="left",
            validate="one_to_one",
        )

    else:

        summary = core.copy()

        summary[
            "average_claim_payment"
        ] = pd.NA

        summary[
            "median_claim_payment"
        ] = pd.NA

        summary[
            "max_claim_payment"
        ] = pd.NA

    return summary


# ============================================================
# VALIDATE ONE YEAR
# ============================================================

def validate_year(
    raw,
    prepared,
    aggregated,
    year,
):

    print("\n" + "-" * 72)
    print(
        f"{year} VALIDATION"
    )
    print("-" * 72)

    print(
        f"Raw records:            "
        f"{len(raw):,}"
    )

    print(
        f"County-valid records:   "
        f"{len(prepared):,}"
    )

    print(
        f"County observations:    "
        f"{len(aggregated):,}"
    )

    print(
        f"Counties represented:   "
        f"{prepared['countyCode'].nunique():,}"
    )

    print(
        f"Payment-known claims:   "
        f"{prepared['payment_known'].sum():,}"
    )

    aggregated_claims = (
        aggregated[
            "claim_count"
        ].sum()
    )

    print(
        f"Aggregated claim count: "
        f"{aggregated_claims:,}"
    )

    if (
        aggregated_claims
        == len(prepared)
    ):

        print(
            "Claim reconciliation:  PASS"
        )

    else:

        print(
            "Claim reconciliation:  FAIL"
        )

        raise ValueError(
            f"{year} claim reconciliation failed."
        )


# ============================================================
# COMBINE YEARS
# ============================================================

def combine_years(
    annual_summaries
):

    combined = pd.concat(
        annual_summaries,
        ignore_index=True,
    )

    combined = (
        combined.sort_values(
            [
                "yearOfLoss",
                "countyCode",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    combined.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    return combined


# ============================================================
# FINAL SUMMARY
# ============================================================

def final_summary(combined):

    print("\n" + "=" * 72)
    print("FINAL MULTI-YEAR CLAIMS SUMMARY")
    print("=" * 72)

    print(
        f"County-year observations: "
        f"{len(combined):,}"
    )

    print(
        f"Unique counties:           "
        f"{combined['countyCode'].nunique():,}"
    )

    print(
        f"Year range:                "
        f"{combined['yearOfLoss'].min()} - "
        f"{combined['yearOfLoss'].max()}"
    )

    print(
        f"Total claims represented:  "
        f"{combined['claim_count'].sum():,}"
    )

    print(
        f"Payment-known claims:      "
        f"{combined['payment_known_claims'].sum():,}"
    )

    print(
        f"Observed payments:         "
        f"${combined['total_claim_payment'].sum():,.2f}"
    )

    print("\nClaims by year:")

    annual = (
        combined.groupby(
            "yearOfLoss",
            as_index=False,
        )
        .agg(
            counties=(
                "countyCode",
                "nunique",
            ),

            claims=(
                "claim_count",
                "sum",
            ),

            payment_known=(
                "payment_known_claims",
                "sum",
            ),

            total_payments=(
                "total_claim_payment",
                "sum",
            ),
        )
    )

    print(
        annual.to_string(
            index=False,
            formatters={
                "total_payments":
                    lambda x:
                    f"${x:,.2f}"
            },
        )
    )

    print(
        f"\nSaved combined dataset → "
        f"{OUTPUT_FILE}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 72)
    print("FINAL STAGE — TEXAS MULTI-YEAR NFIP CLAIMS")
    print("=" * 72)

    print(
        f"\nState: {STATE}"
    )

    print(
        f"Years: "
        f"{YEARS[0]}-{YEARS[-1]}"
    )

    annual_summaries = []

    for year in YEARS:

        raw = download_year(
            year
        )

        if raw.empty:
            continue

        prepared = prepare_claims(
            raw,
            year,
        )

        aggregated = aggregate_year(
            prepared
        )

        validate_year(
            raw,
            prepared,
            aggregated,
            year,
        )

        annual_summaries.append(
            aggregated
        )

    if not annual_summaries:

        raise RuntimeError(
            "No annual claim datasets "
            "were successfully created."
        )

    combined = combine_years(
        annual_summaries
    )

    final_summary(
        combined
    )

    print(
        "\n✓ Texas 2020-2024 NFIP "
        "claims pipeline complete."
    )
