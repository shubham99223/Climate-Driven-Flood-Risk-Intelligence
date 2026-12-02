from pathlib import Path
import time

import pandas as pd
import requests


CLAIMS_URL = "https://www.fema.gov/api/open/v3/NfipClaims"
POLICIES_URL = "https://www.fema.gov/api/open/v3/NfipPolicies"

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 1000
MAX_CLAIMS = 5000
MAX_POLICIES = 10000


def fetch_paginated(
    url,
    data_key,
    filter_expression,
    max_records,
):
    all_records = []
    skip = 0

    print("\n" + "=" * 70)
    print(f"DOWNLOADING {data_key}")
    print("=" * 70)

    while len(all_records) < max_records:

        remaining = max_records - len(all_records)
        batch_size = min(BATCH_SIZE, remaining)

        params = {
            "$filter": filter_expression,
            "$top": batch_size,
            "$skip": skip,
            "$format": "json",
        }

        response = requests.get(
            url,
            params=params,
            timeout=120,
        )

        response.raise_for_status()

        records = response.json().get(
            data_key,
            [],
        )

        if not records:
            break

        all_records.extend(records)

        print(
            f"Batch {skip // BATCH_SIZE + 1:>3}: "
            f"{len(records):>5,} records | "
            f"Total: {len(all_records):>7,}"
        )

        if len(records) < batch_size:
            break

        skip += len(records)

        time.sleep(0.1)

    return pd.DataFrame(all_records)


def download_claims():

    # We already downloaded the complete TX-2024 claims file.
    existing_file = (
        OUTPUT_DIR /
        "nfip_claims_tx_2024.parquet"
    )

    if existing_file.exists():

        print("\nUsing existing TX-2024 claims file.")

        claims = pd.read_parquet(
            existing_file
        )

        print(
            f"Claims loaded: {len(claims):,}"
        )

        return claims

    claims = fetch_paginated(
        CLAIMS_URL,
        "NfipClaims",
        "state eq 'TX' and yearOfLoss eq 2024",
        MAX_CLAIMS,
    )

    claims.to_parquet(
        existing_file,
        index=False,
    )

    return claims


def download_policies():

    filter_expression = (
        "propertyState eq 'TX' and "
        "policyEffectiveDate lt "
        "'2025-01-01T00:00:00.000Z' and "
        "policyTerminationDate gt "
        "'2024-01-01T00:00:00.000Z'"
    )

    policies = fetch_paginated(
        POLICIES_URL,
        "NfipPolicies",
        filter_expression,
        MAX_POLICIES,
    )

    output = (
        OUTPUT_DIR /
        "nfip_policies_tx_2024_sample.parquet"
    )

    policies.to_parquet(
        output,
        index=False,
    )

    print(
        f"\nSaved policies → {output}"
    )

    return policies


def summarize(claims, policies):

    print("\n" + "=" * 70)
    print("CHECKPOINT 1 — TX 2024 DATA")
    print("=" * 70)

    print(
        f"TX-2024 claims:       "
        f"{len(claims):,}"
    )

    print(
        f"Policy sample:        "
        f"{len(policies):,}"
    )

    print(
        f"Claims fields:        "
        f"{len(claims.columns):,}"
    )

    print(
        f"Policy fields:        "
        f"{len(policies.columns):,}"
    )

    if "countyCode" in claims.columns:

        print(
            f"Claim counties:       "
            f"{claims['countyCode'].nunique():,}"
        )

    if "censusGeoid" in policies.columns:

        county = (
            policies["censusGeoid"]
            .dropna()
            .astype(str)
            .str[:5]
        )

        print(
            f"Policy counties:      "
            f"{county.nunique():,}"
        )


if __name__ == "__main__":

    claims = download_claims()

    policies = download_policies()

    summarize(
        claims,
        policies,
    )

    print(
        "\n✓ Checkpoint dataset ready."
    )