from pathlib import Path
import re

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

NOAA_DIR = Path(
    "data/external/noaa"
)

OUTPUT_FILE = Path(
    "data/processed/noaa_tx_2020_2024_county_year_features.parquet"
)

YEARS = list(
    range(2020, 2025)
)


# ============================================================
# DAMAGE PARSER
# ============================================================

def parse_damage(value):
    """
    Convert NOAA damage values such as:
    10K  -> 10,000
    2.5M -> 2,500,000
    1B   -> 1,000,000,000
    """

    if pd.isna(value):
        return 0.0

    value = str(
        value
    ).strip().upper()

    if value in {
        "",
        "NAN",
        "NONE",
    }:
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
# FIND YEAR FILE
# ============================================================

def find_year_file(year):

    files = list(
        NOAA_DIR.glob(
            f"StormEvents_details-ftp_v1.0_d{year}_*.csv.gz"
        )
    )

    if not files:

        raise FileNotFoundError(
            f"NOAA Details file "
            f"not found for {year}"
        )

    return files[0]


# ============================================================
# LOAD ONE YEAR
# ============================================================

def load_year(year):

    file = find_year_file(
        year
    )

    print("\n" + "=" * 72)

    print(
        f"NOAA STORM EVENTS — {year}"
    )

    print("=" * 72)

    print(
        f"File: {file.name}"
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
        f"National events: "
        f"{len(df):,}"
    )

    return df


# ============================================================
# PREPARE TEXAS COUNTY EVENTS
# ============================================================

def prepare_texas_counties(
    df,
    year,
):

    texas = df[
        (
            df["STATE"]
            .astype(str)
            .str.upper()
            == "TEXAS"
        )
        &
        (
            pd.to_numeric(
                df["YEAR"],
                errors="coerce",
            )
            == year
        )
    ].copy()

    print(
        f"Texas events: "
        f"{len(texas):,}"
    )

    # NOAA:
    # C = county
    # Z = forecast zone
    #
    # Only county records are used because
    # they map directly to county FIPS.

    texas = texas[
        texas["CZ_TYPE"] == "C"
    ].copy()

    print(
        f"Texas county events: "
        f"{len(texas):,}"
    )

    county_component = (
        pd.to_numeric(
            texas["CZ_FIPS"],
            errors="coerce",
        )
        .astype("Int64")
    )

    texas = texas[
        county_component.notna()
    ].copy()

    county_component = (
        pd.to_numeric(
            texas["CZ_FIPS"],
            errors="coerce",
        )
        .astype("Int64")
        .astype("string")
        .str.zfill(3)
    )

    # Texas state FIPS = 48
    texas["countyCode"] = (
        "48"
        + county_component
    )

    texas["year"] = year

    print(
        f"Counties represented: "
        f"{texas['countyCode'].nunique():,}"
    )

    return texas


# ============================================================
# CLEAN NUMERIC FIELDS
# ============================================================

def clean_numeric_fields(df):

    df["property_damage"] = (
        df["DAMAGE_PROPERTY"]
        .apply(
            parse_damage
        )
    )

    df["crop_damage"] = (
        df["DAMAGE_CROPS"]
        .apply(
            parse_damage
        )
    )

    numeric_columns = [
        "INJURIES_DIRECT",
        "INJURIES_INDIRECT",
        "DEATHS_DIRECT",
        "DEATHS_INDIRECT",
        "MAGNITUDE",
    ]

    for column in numeric_columns:

        df[column] = (
            pd.to_numeric(
                df[column],
                errors="coerce",
            )
        )

    df["total_injuries"] = (
        df[
            "INJURIES_DIRECT"
        ].fillna(0)
        +
        df[
            "INJURIES_INDIRECT"
        ].fillna(0)
    )

    df["total_deaths"] = (
        df[
            "DEATHS_DIRECT"
        ].fillna(0)
        +
        df[
            "DEATHS_INDIRECT"
        ].fillna(0)
    )

    return df


# ============================================================
# EVENT FLAGS
# ============================================================

def create_event_flags(df):

    event = (
        df["EVENT_TYPE"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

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

    df[
        "is_hurricane_or_tropical"
    ] = (
        event.str.contains(
            "hurricane|tropical",
            regex=True,
        )
    ).astype(int)

    return df


# ============================================================
# AGGREGATE COUNTY-YEAR
# ============================================================

def aggregate_year(df):

    summary = (
        df.groupby(
            [
                "countyCode",
                "year",
            ],
            as_index=False,
        )
        .agg(

            noaa_event_count=(
                "EVENT_ID",
                "count",
            ),

            unique_event_types=(
                "EVENT_TYPE",
                "nunique",
            ),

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

            noaa_property_damage=(
                "property_damage",
                "sum",
            ),

            noaa_crop_damage=(
                "crop_damage",
                "sum",
            ),

            noaa_injuries=(
                "total_injuries",
                "sum",
            ),

            noaa_deaths=(
                "total_deaths",
                "sum",
            ),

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

    return summary


# ============================================================
# VALIDATE YEAR
# ============================================================

def validate_year(
    raw,
    texas,
    summary,
    year,
):

    print("\n" + "-" * 72)

    print(
        f"{year} NOAA VALIDATION"
    )

    print("-" * 72)

    print(
        f"Texas county events: "
        f"{len(texas):,}"
    )

    print(
        f"County-year rows:    "
        f"{len(summary):,}"
    )

    print(
        f"Counties:            "
        f"{summary['countyCode'].nunique():,}"
    )

    print(
        f"Flood events:        "
        f"{summary['flood_event_count'].sum():,}"
    )

    print(
        f"Flash floods:        "
        f"{summary['flash_flood_count'].sum():,}"
    )

    print(
        f"Thunderstorms:       "
        f"{summary['thunderstorm_count'].sum():,}"
    )

    print(
        f"Tornadoes:           "
        f"{summary['tornado_count'].sum():,}"
    )

    print(
        f"Property damage:     "
        f"${summary['noaa_property_damage'].sum():,.2f}"
    )

    # Event reconciliation
    aggregated_events = (
        summary[
            "noaa_event_count"
        ].sum()
    )

    if aggregated_events != len(
        texas
    ):

        raise ValueError(
            f"{year} NOAA event "
            f"reconciliation failed."
        )

    print(
        "Event reconciliation: PASS"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

def final_summary(combined):

    print("\n" + "=" * 72)

    print(
        "FINAL NOAA 2020-2024 SUMMARY"
    )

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
        f"{combined['year'].min()} - "
        f"{combined['year'].max()}"
    )

    print(
        f"Total county events:       "
        f"{combined['noaa_event_count'].sum():,}"
    )

    print(
        f"Flood-related events:      "
        f"{combined['flood_event_count'].sum():,}"
    )

    print(
        f"Flash floods:              "
        f"{combined['flash_flood_count'].sum():,}"
    )

    print(
        f"Thunderstorm events:       "
        f"{combined['thunderstorm_count'].sum():,}"
    )

    print(
        f"Tornado events:            "
        f"{combined['tornado_count'].sum():,}"
    )

    print(
        f"NOAA property damage:      "
        f"${combined['noaa_property_damage'].sum():,.2f}"
    )

    annual = (
        combined.groupby(
            "year",
            as_index=False,
        )
        .agg(
            counties=(
                "countyCode",
                "nunique",
            ),

            events=(
                "noaa_event_count",
                "sum",
            ),

            flood_events=(
                "flood_event_count",
                "sum",
            ),

            flash_floods=(
                "flash_flood_count",
                "sum",
            ),

            thunderstorms=(
                "thunderstorm_count",
                "sum",
            ),

            tornadoes=(
                "tornado_count",
                "sum",
            ),

            property_damage=(
                "noaa_property_damage",
                "sum",
            ),
        )
    )

    print(
        "\nNOAA events by year:"
    )

    print(
        annual.to_string(
            index=False,
            formatters={
                "property_damage":
                    lambda value:
                    f"${value:,.2f}"
            },
        )
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 72)

    print(
        "FINAL STAGE — TEXAS MULTI-YEAR NOAA FEATURES"
    )

    print("=" * 72)

    annual_summaries = []

    for year in YEARS:

        raw = load_year(
            year
        )

        texas = (
            prepare_texas_counties(
                raw,
                year,
            )
        )

        texas = clean_numeric_fields(
            texas
        )

        texas = create_event_flags(
            texas
        )

        summary = aggregate_year(
            texas
        )

        validate_year(
            raw,
            texas,
            summary,
            year,
        )

        annual_summaries.append(
            summary
        )

    combined = pd.concat(
        annual_summaries,
        ignore_index=True,
    )

    combined = (
        combined.sort_values(
            [
                "year",
                "countyCode",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    final_summary(
        combined
    )

    print(
        f"\nSaved → {OUTPUT_FILE}"
    )

    print(
        "\n✓ Texas 2020-2024 NOAA "
        "county-year features complete."
    )