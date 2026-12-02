from pathlib import Path
import pandas as pd


CLAIMS_FILE = Path(
    "data/processed/nfip_claims_county_year_tx.parquet"
)

EXPOSURE_FILE = Path(
    "data/processed/nfip_policy_exposure_county_year_tx.parquet"
)

OUTPUT_FILE = Path(
    "data/modeling/tx_2024_county_modeling.parquet"
)


def load_data():

    claims = pd.read_parquet(CLAIMS_FILE)
    exposure = pd.read_parquet(EXPOSURE_FILE)

    print("=" * 70)
    print("CHECKPOINT 2 — MODELING TABLE")
    print("=" * 70)

    print(f"Claims table:   {claims.shape}")
    print(f"Exposure table: {exposure.shape}")

    return claims, exposure


def prepare_claims(claims):

    # Keep only the overlapping year
    claims = claims[
        claims["yearOfLoss"] == 2024
    ].copy()

    claims = claims.rename(
        columns={
            "yearOfLoss": "year"
        }
    )

    claims["countyCode"] = (
        claims["countyCode"]
        .astype(str)
        .str.zfill(5)
    )

    print(
        f"\n2024 claim county rows: "
        f"{len(claims):,}"
    )

    return claims


def prepare_exposure(exposure):

    exposure = exposure[
        exposure["year"] == 2024
    ].copy()

    exposure["countyCode"] = (
        exposure["countyCode"]
        .astype(str)
        .str.zfill(5)
    )

    print(
        f"2024 exposure county rows: "
        f"{len(exposure):,}"
    )

    return exposure


def build_modeling_table(claims, exposure):

    # Exposure is the denominator, so keep counties
    # represented in the policy exposure table.
    model = exposure.merge(
        claims,
        on=[
            "state",
            "countyCode",
            "year",
        ],
        how="left",
        validate="one_to_one",
    )

    # A county with exposure but no matched claim row
    # represents zero observed claims in this dataset.
    model["claim_count"] = (
        model["claim_count"]
        .fillna(0)
        .astype(int)
    )

    model["total_claim_payment"] = (
        model["total_claim_payment"]
        .fillna(0)
    )

    # Exposure-normalized frequency
    model["claims_per_100_policy_years"] = (
        model["claim_count"]
        / model["policy_year_exposure"]
        * 100
    )

    # Severity only makes sense where claims occurred.
    model["severity"] = model[
        "average_claim_payment"
    ]

    return model


def validate(model):

    print("\n" + "=" * 70)
    print("VALIDATION")
    print("=" * 70)

    print(
        f"Modeling rows:          "
        f"{len(model):,}"
    )

    print(
        f"Unique counties:        "
        f"{model['countyCode'].nunique():,}"
    )

    print(
        f"Total claims matched:   "
        f"{model['claim_count'].sum():,}"
    )

    print(
        f"Total policy exposure:  "
        f"{model['policy_year_exposure'].sum():,.2f}"
    )

    print(
        f"Counties with claims:   "
        f"{(model['claim_count'] > 0).sum():,}"
    )

    print(
        f"Counties with 0 claims: "
        f"{(model['claim_count'] == 0).sum():,}"
    )

    print(
        f"Missing exposure:       "
        f"{model['policy_year_exposure'].isna().sum():,}"
    )

    print(
        f"Zero/negative exposure: "
        f"{(model['policy_year_exposure'] <= 0).sum():,}"
    )


def summarize(model):

    print("\n" + "=" * 70)
    print("TOP COUNTIES — CLAIM FREQUENCY")
    print("=" * 70)

    top = (
        model[
            model["policy_year_exposure"] > 0
        ]
        .sort_values(
            "claims_per_100_policy_years",
            ascending=False,
        )
        .head(10)
    )

    print(
        top[
            [
                "countyCode",
                "claim_count",
                "policy_year_exposure",
                "claims_per_100_policy_years",
                "severity",
            ]
        ].to_string(
            index=False
        )
    )


def save(model):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"\nSaved modeling table → "
        f"{OUTPUT_FILE}"
    )


if __name__ == "__main__":

    claims, exposure = load_data()

    claims = prepare_claims(claims)
    exposure = prepare_exposure(exposure)

    model = build_modeling_table(
        claims,
        exposure,
    )

    validate(model)
    summarize(model)
    save(model)

    print(
        "\n✓ Checkpoint 2 modeling table created."
    )