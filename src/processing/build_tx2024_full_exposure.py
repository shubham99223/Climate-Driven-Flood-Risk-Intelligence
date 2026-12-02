from pathlib import Path
import time

import pandas as pd
import requests


URL = "https://www.fema.gov/api/open/v3/NfipPolicies"

OUTPUT_FILE = Path(
    "data/processed/nfip_policy_exposure_tx_2024_full.parquet"
)

BATCH_SIZE = 1000
YEAR = 2024


def calculate_2024_exposure(df):
    """Calculate 2024 policy-year exposure for one API batch."""

    df = df.dropna(
        subset=[
            "censusGeoid",
            "policyEffectiveDate",
            "policyTerminationDate",
        ]
    ).copy()

    df["countyCode"] = (
        df["censusGeoid"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(12)
        .str[:5]
    )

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

    year_start = pd.Timestamp(
        "2024-01-01",
        tz="UTC",
    )

    # Exclusive end boundary
    year_end = pd.Timestamp(
        "2025-01-01",
        tz="UTC",
    )

    # Policies must actually overlap 2024
    df = df[
        (df["policyEffectiveDate"] < year_end)
        &
        (df["policyTerminationDate"] > year_start)
    ].copy()

    df["exposure_start"] = df[
        "policyEffectiveDate"
    ].clip(lower=year_start)

    df["exposure_end"] = df[
        "policyTerminationDate"
    ].clip(upper=year_end)

    # Using an exclusive end avoids adding an artificial extra day.
    df["covered_days"] = (
        df["exposure_end"]
        - df["exposure_start"]
    ).dt.total_seconds() / 86400

    df = df[
        df["covered_days"] > 0
    ].copy()

    # 2024 is a leap year.
    df["policy_year_exposure"] = (
        df["covered_days"]
        / 366
        * df["policyCount"]
    )

    batch_summary = (
        df.groupby(
            "countyCode",
            as_index=False,
        )
        .agg(
            policy_records=("id", "count"),
            policy_count=("policyCount", "sum"),
            covered_days=("covered_days", "sum"),
            policy_year_exposure=(
                "policy_year_exposure",
                "sum",
            ),
        )
    )

    return batch_summary


def download_and_aggregate():

    county_totals = {}

    skip = 0
    total_downloaded = 0
    batch_number = 0

    filter_expression = (
        "propertyState eq 'TX' and "
        "policyEffectiveDate lt "
        "'2025-01-01T00:00:00.000Z' and "
        "policyTerminationDate gt "
        "'2024-01-01T00:00:00.000Z'"
    )

    print("=" * 72)
    print("CHECKPOINT 2 — FULL TX 2024 POLICY EXPOSURE")
    print("=" * 72)

    while True:

        params = {
            "$filter": filter_expression,
            "$select": (
                "id,censusGeoid,policyCount,"
                "policyEffectiveDate,policyTerminationDate"
            ),
            "$top": BATCH_SIZE,
            "$skip": skip,
            "$orderby": "id",
            "$format": "json",
        }

        response = requests.get(
            URL,
            params=params,
            timeout=120,
        )

        response.raise_for_status()

        records = response.json().get(
            "NfipPolicies",
            [],
        )

        if not records:
            break

        batch_number += 1
        total_downloaded += len(records)

        batch = pd.DataFrame(records)

        summary = calculate_2024_exposure(
            batch
        )

        # Accumulate only county-level totals.
        for row in summary.itertuples(index=False):

            county = row.countyCode

            if county not in county_totals:
                county_totals[county] = {
                    "policy_records": 0,
                    "policy_count": 0.0,
                    "covered_days": 0.0,
                    "policy_year_exposure": 0.0,
                }

            county_totals[county][
                "policy_records"
            ] += row.policy_records

            county_totals[county][
                "policy_count"
            ] += row.policy_count

            county_totals[county][
                "covered_days"
            ] += row.covered_days

            county_totals[county][
                "policy_year_exposure"
            ] += row.policy_year_exposure

        print(
            f"Batch {batch_number:>4} | "
            f"Downloaded {len(records):>5,} | "
            f"Total {total_downloaded:>9,} | "
            f"Counties {len(county_totals):>3}"
        )

        if len(records) < BATCH_SIZE:
            break

        skip += len(records)

        time.sleep(0.05)

    return county_totals, total_downloaded


def create_final_table(
    county_totals,
    total_downloaded,
):

    rows = []

    for county, values in county_totals.items():

        rows.append(
            {
                "state": "TX",
                "countyCode": county,
                "year": YEAR,
                **values,
            }
        )

    df = pd.DataFrame(rows)

    df = df.sort_values(
        "countyCode"
    ).reset_index(drop=True)

    print("\n" + "=" * 72)
    print("FULL EXPOSURE SUMMARY")
    print("=" * 72)

    print(
        f"Policy records downloaded: "
        f"{total_downloaded:,}"
    )

    print(
        f"Counties represented:      "
        f"{len(df):,}"
    )

    print(
        f"Policy count represented:  "
        f"{df['policy_count'].sum():,.0f}"
    )

    print(
        f"Total 2024 policy-years:   "
        f"{df['policy_year_exposure'].sum():,.2f}"
    )

    print("\nTop 10 counties by exposure:")

    print(
        df.sort_values(
            "policy_year_exposure",
            ascending=False,
        )
        .head(10)[
            [
                "countyCode",
                "policy_records",
                "policy_count",
                "policy_year_exposure",
            ]
        ]
        .to_string(index=False)
    )

    return df


def save(df):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"\nSaved → {OUTPUT_FILE}"
    )


if __name__ == "__main__":

    totals, downloaded = (
        download_and_aggregate()
    )

    exposure = create_final_table(
        totals,
        downloaded,
    )

    save(exposure)

    print(
        "\n✓ Full TX-2024 policy exposure aggregation complete."
    )