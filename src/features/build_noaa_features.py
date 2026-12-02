from pathlib import Path
import re

import numpy as np
import pandas as pd


NOAA_DIR = Path("data/external/noaa")

OUTPUT_FILE = Path(
    "data/processed/noaa_tx_2024_county_features.parquet"
)


# ============================================================
# DAMAGE PARSER
# ============================================================

def parse_damage(value):
    """
    Convert NOAA damage strings such as:
    10K -> 10,000
    2.5M -> 2,500,000
    1B -> 1,000,000,000
    """

    if pd.isna(value):
        return 0.0

    value = str(value).strip().upper()

    if value in {"", "NAN", "NONE"}:
        return 0.0

    multipliers = {
        "K": 1_000,
        "M": 1_000_000,
        "B": 1_000_000_000,
    }

    match = re.match(
        r"^([0-9.]+)([KMB]?)$",
        value,
    )

    if not match:
        return 0.0

    number = float(
        match.group(1)
    )

    suffix = match.group(2)

    return (
        number
        * multipliers.get(
            suffix,
            1,
        )
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_noaa():

    files = list(
        NOAA_DIR.glob(
            "StormEvents_details*.csv.gz"
        )
    )

    if not files:
        raise FileNotFoundError(
            "NOAA Storm Events file not found."
        )

    file = files[0]

    print("=" * 72)
    print("CHECKPOINT 2 — NOAA STORM FEATURES")
    print("=" * 72)

    print(
        f"\nLoading: {file}"
    )

    usecols = [
        "EVENT_ID",
        "STATE",
        "STATE_FIPS",
        "YEAR",
        "EVENT_TYPE",
        "CZ_TYPE",
        "CZ_FIPS",
        "CZ_NAME",
        "INJURIES_DIRECT",
        "INJURIES_INDIRECT",
        "DEATHS_DIRECT",
        "DEATHS_INDIRECT",
        "DAMAGE_PROPERTY",
        "DAMAGE_CROPS",
        "FLOOD_CAUSE",
        "MAGNITUDE",
    ]

    df = pd.read_csv(
        file,
        usecols=usecols,
        low_memory=False,
    )

    print(
        f"National 2024 events: "
        f"{len(df):,}"
    )

    return df


# ============================================================
# FILTER TEXAS COUNTY EVENTS
# ============================================================

def prepare_texas(df):

    df = df[
        (df["STATE"].str.upper() == "TEXAS")
        &
        (df["YEAR"] == 2024)
    ].copy()

    print(
        f"Texas events:         "
        f"{len(df):,}"
    )

    # NOAA CZ_TYPE:
    # C = county
    # Z = forecast zone
    #
    # We only use C here because county FIPS
    # can be joined directly to NFIP/NRI data.

    county_df = df[
        df["CZ_TYPE"] == "C"
    ].copy()

    print(
        f"Texas county events:  "
        f"{len(county_df):,}"
    )

    # Texas state FIPS = 48.
    # CZ_FIPS is the 3-digit county component.

    county_df["countyCode"] = (
        "48"
        +
        pd.to_numeric(
            county_df["CZ_FIPS"],
            errors="coerce",
        )
        .astype("Int64")
        .astype("string")
        .str.zfill(3)
    )

    county_df = county_df.dropna(
        subset=["countyCode"]
    )

    print(
        f"Counties represented: "
        f"{county_df['countyCode'].nunique():,}"
    )

    return county_df


# ============================================================
# CLEAN DAMAGE / CASUALTY FIELDS
# ============================================================

def clean_numeric_fields(df):

    df["property_damage"] = (
        df["DAMAGE_PROPERTY"]
        .apply(parse_damage)
    )

    df["crop_damage"] = (
        df["DAMAGE_CROPS"]
        .apply(parse_damage)
    )

    numeric_cols = [
        "INJURIES_DIRECT",
        "INJURIES_INDIRECT",
        "DEATHS_DIRECT",
        "DEATHS_INDIRECT",
        "MAGNITUDE",
    ]

    for col in numeric_cols:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    df["total_injuries"] = (
        df["INJURIES_DIRECT"].fillna(0)
        +
        df["INJURIES_INDIRECT"].fillna(0)
    )

    df["total_deaths"] = (
        df["DEATHS_DIRECT"].fillna(0)
        +
        df["DEATHS_INDIRECT"].fillna(0)
    )

    return df


# ============================================================
# EVENT CATEGORIES
# ============================================================

def create_event_flags(df):

    event = (
        df["EVENT_TYPE"]
        .fillna("")
        .str.lower()
    )

    # Flood-related NOAA event types
    df["is_flood_event"] = (
        event.str.contains(
            "flood",
            regex=False,
        )
    ).astype(int)

    df["is_flash_flood"] = (
        event.str.contains(
            "flash flood",
            regex=False,
        )
    ).astype(int)

    df["is_heavy_rain"] = (
        event.str.contains(
            "heavy rain",
            regex=False,
        )
    ).astype(int)

    df["is_thunderstorm"] = (
        event.str.contains(
            "thunderstorm",
            regex=False,
        )
    ).astype(int)

    df["is_hail"] = (
        event.str.contains(
            "hail",
            regex=False,
        )
    ).astype(int)

    df["is_tornado"] = (
        event.str.contains(
            "tornado",
            regex=False,
        )
    ).astype(int)

    df["is_hurricane_or_tropical"] = (
        event.str.contains(
            "hurricane|tropical",
            regex=True,
        )
    ).astype(int)

    return df


# ============================================================
# COUNTY AGGREGATION
# ============================================================

def aggregate_county(df):

    county = (
        df.groupby(
            "countyCode",
            as_index=False,
        )
        .agg(

            # Overall storm activity
            noaa_event_count=(
                "EVENT_ID",
                "count",
            ),

            unique_event_types=(
                "EVENT_TYPE",
                "nunique",
            ),

            # Flood / hazard counts
            flood_event_count=(
                "is_flood_event",
                "sum",
            ),

            flash_flood_count=(
                "is_flash_flood",
                "sum",
            ),

            heavy_rain_count=(
                "is_heavy_rain",
                "sum",
            ),

            thunderstorm_count=(
                "is_thunderstorm",
                "sum",
            ),

            hail_count=(
                "is_hail",
                "sum",
            ),

            tornado_count=(
                "is_tornado",
                "sum",
            ),

            tropical_event_count=(
                "is_hurricane_or_tropical",
                "sum",
            ),

            # Damage
            noaa_property_damage=(
                "property_damage",
                "sum",
            ),

            noaa_crop_damage=(
                "crop_damage",
                "sum",
            ),

            # Human impacts
            noaa_injuries=(
                "total_injuries",
                "sum",
            ),

            noaa_deaths=(
                "total_deaths",
                "sum",
            ),

            # Magnitude
            mean_event_magnitude=(
                "MAGNITUDE",
                "mean",
            ),

            max_event_magnitude=(
                "MAGNITUDE",
                "max",
            ),
        )
    )

    county["year"] = 2024

    return county


# ============================================================
# SUMMARY
# ============================================================

def summarize(
    raw_tx,
    county,
):

    print("\n" + "=" * 72)
    print("NOAA TEXAS 2024 FEATURE SUMMARY")
    print("=" * 72)

    print(
        f"County-level rows:       "
        f"{len(county):,}"
    )

    print(
        f"Total county events:     "
        f"{county['noaa_event_count'].sum():,}"
    )

    print(
        f"Flood-related events:    "
        f"{county['flood_event_count'].sum():,}"
    )

    print(
        f"Flash floods:            "
        f"{county['flash_flood_count'].sum():,}"
    )

    print(
        f"Heavy-rain events:       "
        f"{county['heavy_rain_count'].sum():,}"
    )

    print(
        f"Thunderstorm events:     "
        f"{county['thunderstorm_count'].sum():,}"
    )

    print(
        f"Tornado events:          "
        f"{county['tornado_count'].sum():,}"
    )

    print(
        f"Tropical/hurricane:      "
        f"{county['tropical_event_count'].sum():,}"
    )

    print(
        f"Property damage:         "
        f"${county['noaa_property_damage'].sum():,.2f}"
    )

    print(
        f"Crop damage:             "
        f"${county['noaa_crop_damage'].sum():,.2f}"
    )

    print(
        f"Injuries:                "
        f"{county['noaa_injuries'].sum():,.0f}"
    )

    print(
        f"Deaths:                  "
        f"{county['noaa_deaths'].sum():,.0f}"
    )

    print("\nTop 10 counties by flood-event count:")

    top = (
        county.sort_values(
            [
                "flood_event_count",
                "noaa_event_count",
            ],
            ascending=False,
        )
        .head(10)
    )

    print(
        top[
            [
                "countyCode",
                "noaa_event_count",
                "flood_event_count",
                "flash_flood_count",
                "noaa_property_damage",
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# SAVE
# ============================================================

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


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    raw = load_noaa()

    texas = prepare_texas(
        raw
    )

    texas = clean_numeric_fields(
        texas
    )

    texas = create_event_flags(
        texas
    )

    county_features = aggregate_county(
        texas
    )

    summarize(
        texas,
        county_features,
    )

    save(
        county_features
    )

    print(
        "\n✓ NOAA Texas 2024 county features ready."
    )