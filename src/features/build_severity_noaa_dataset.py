from pathlib import Path
import pandas as pd


SEVERITY_FILE = Path(
    "data/modeling/tx_2024_severity_modeling.parquet"
)

NOAA_FILE = Path(
    "data/processed/noaa_tx_2024_county_features.parquet"
)

OUTPUT_FILE = Path(
    "data/modeling/tx_2024_severity_noaa_modeling.parquet"
)


def load_data():

    severity = pd.read_parquet(SEVERITY_FILE)
    noaa = pd.read_parquet(NOAA_FILE)

    print("=" * 72)
    print("CHECKPOINT 2 — NOAA-ENHANCED SEVERITY DATASET")
    print("=" * 72)

    print(
        f"\nSeverity claims: {len(severity):,}"
    )

    print(
        f"Severity columns: {len(severity.columns):,}"
    )

    print(
        f"NOAA counties: {len(noaa):,}"
    )

    print(
        f"NOAA features: {len(noaa.columns):,}"
    )

    return severity, noaa


def normalize_county_codes(
    severity,
    noaa,
):

    severity["countyCode"] = (
        severity["countyCode"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(5)
    )

    noaa["countyCode"] = (
        noaa["countyCode"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(5)
    )

    return severity, noaa


def prepare_noaa(noaa):

    # Year is constant (2024) and does not add
    # predictive information in this experiment.
    if "year" in noaa.columns:
        noaa = noaa.drop(
            columns=["year"]
        )

    # Magnitude is missing/not comparable for many
    # different NOAA event types, so leave it out
    # of this first controlled experiment.
    drop_cols = [
        "mean_event_magnitude",
        "max_event_magnitude",
    ]

    noaa = noaa.drop(
        columns=[
            col
            for col in drop_cols
            if col in noaa.columns
        ]
    )

    return noaa


def join_features(
    severity,
    noaa,
):

    original_rows = len(
        severity
    )

    merged = severity.merge(
        noaa,
        on="countyCode",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    matched = (
        merged["_merge"]
        == "both"
    ).sum()

    unmatched = (
        merged["_merge"]
        == "left_only"
    ).sum()

    print("\n" + "=" * 72)
    print("JOIN VALIDATION")
    print("=" * 72)

    print(
        f"Original claims:       "
        f"{original_rows:,}"
    )

    print(
        f"Rows after join:       "
        f"{len(merged):,}"
    )

    print(
        f"Claims with NOAA data: "
        f"{matched:,}"
    )

    print(
        f"Claims without NOAA:   "
        f"{unmatched:,}"
    )

    print(
        f"NOAA match rate:       "
        f"{matched / len(merged) * 100:.2f}%"
    )

    if len(merged) != original_rows:
        raise ValueError(
            "NOAA join changed the number "
            "of claim records."
        )

    merged = merged.drop(
        columns=["_merge"]
    )

    return merged


def fill_noaa_missing(df):

    """
    If a county has no matching NOAA county-event
    record, treat event-count/damage fields as zero.

    This means no county-level NOAA event was present
    in the downloaded 2024 Details data for that county,
    not that the county experienced no weather at all.
    """

    noaa_features = [
        "noaa_event_count",
        "unique_event_types",
        "flood_event_count",
        "flash_flood_count",
        "heavy_rain_count",
        "thunderstorm_count",
        "hail_count",
        "tornado_count",
        "tropical_event_count",
        "noaa_property_damage",
        "noaa_crop_damage",
        "noaa_injuries",
        "noaa_deaths",
    ]

    for col in noaa_features:

        if col in df.columns:

            df[col] = (
                pd.to_numeric(
                    df[col],
                    errors="coerce",
                )
                .fillna(0)
            )

    return df


def summarize(df):

    noaa_features = [
        "noaa_event_count",
        "flood_event_count",
        "flash_flood_count",
        "heavy_rain_count",
        "thunderstorm_count",
        "hail_count",
        "tornado_count",
        "tropical_event_count",
        "noaa_property_damage",
        "noaa_crop_damage",
        "noaa_injuries",
        "noaa_deaths",
    ]

    print("\n" + "=" * 72)
    print("NOAA-ENHANCED MODELING DATASET")
    print("=" * 72)

    print(
        f"Rows:               "
        f"{len(df):,}"
    )

    print(
        f"Total columns:      "
        f"{len(df.columns):,}"
    )

    print(
        f"Original columns:   19"
    )

    print(
        f"NOAA features added:"
    )

    for col in noaa_features:

        if col in df.columns:
            print(
                f"  ✓ {col}"
            )

    print(
        f"\nClaims in counties with "
        f"flood events: "
        f"{(df['flood_event_count'] > 0).sum():,}"
    )

    print(
        f"Claims in counties with "
        f"flash floods: "
        f"{(df['flash_flood_count'] > 0).sum():,}"
    )

    print(
        f"Claims in counties with "
        f"NOAA property damage: "
        f"{(df['noaa_property_damage'] > 0).sum():,}"
    )

    print("\nTarget summary:")

    print(
        f"Mean:   "
        f"${df['totalClaimPayment'].mean():,.2f}"
    )

    print(
        f"Median: "
        f"${df['totalClaimPayment'].median():,.2f}"
    )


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

    severity, noaa = load_data()

    (
        severity,
        noaa,
    ) = normalize_county_codes(
        severity,
        noaa,
    )

    noaa = prepare_noaa(
        noaa
    )

    merged = join_features(
        severity,
        noaa,
    )

    merged = fill_noaa_missing(
        merged
    )

    summarize(
        merged
    )

    save(
        merged
    )

    print(
        "\n✓ NOAA-enhanced severity dataset ready."
    )