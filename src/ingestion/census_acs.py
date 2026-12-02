from pathlib import Path
import time

import pandas as pd
import requests


# ============================================================
# CONFIGURATION
# ============================================================

YEARS = range(2020, 2025)

OUTPUT_FILE = Path(
    "data/processed/census_acs_tx_2020_2024.parquet"
)

BASE_URL = (
    "https://api.census.gov/data/"
    "{year}/acs/acs5"
)


# ============================================================
# ACS VARIABLES
# ============================================================

# B01003_001E = Total population
# B19013_001E = Median household income
# B17001_002E = Population below poverty
# B17001_001E = Poverty universe
#
# B23025:
# 003 = civilian labor force
# 005 = unemployed
#
# B25003:
# 001 = occupied housing units
# 002 = owner occupied
# 003 = renter occupied
#
# B25077_001E = Median home value

VARIABLES = {
    "NAME": "county_name",
    "B01003_001E": "population",
    "B19013_001E": "median_household_income",
    "B17001_001E": "poverty_universe",
    "B17001_002E": "poverty_population",
    "B23025_003E": "civilian_labor_force",
    "B23025_005E": "unemployed_population",
    "B25003_001E": "occupied_housing_units",
    "B25003_002E": "owner_occupied_units",
    "B25003_003E": "renter_occupied_units",
    "B25077_001E": "median_home_value",
}


# ============================================================
# DOWNLOAD ONE YEAR
# ============================================================

def download_year(year):

    url = BASE_URL.format(
        year=year
    )

    params = {
        "get": ",".join(
            VARIABLES.keys()
        ),

        # Texas state FIPS = 48
        "for": "county:*",
        "in": "state:48",
    }

    print("\n" + "=" * 72)
    print(f"CENSUS ACS 5-YEAR — TEXAS {year}")
    print("=" * 72)

    response = requests.get(
        url,
        params=params,
        timeout=60,
    )

    print(
        f"HTTP status: "
        f"{response.status_code}"
    )

    response.raise_for_status()

    data = response.json()

    if len(data) <= 1:
        raise ValueError(
            f"No Census data returned "
            f"for {year}"
        )

    header = data[0]
    records = data[1:]

    df = pd.DataFrame(
        records,
        columns=header,
    )

    print(
        f"Counties returned: "
        f"{len(df):,}"
    )

    return df


# ============================================================
# PREPARE YEAR
# ============================================================

def prepare_year(
    df,
    year,
):

    df = df.rename(
        columns=VARIABLES
    )

    # Build 5-digit county FIPS.
    df["countyCode"] = (
        df["state"].astype(str).str.zfill(2)
        +
        df["county"].astype(str).str.zfill(3)
    )

    df["year"] = year

    numeric_columns = [
        "population",
        "median_household_income",
        "poverty_universe",
        "poverty_population",
        "civilian_labor_force",
        "unemployed_population",
        "occupied_housing_units",
        "owner_occupied_units",
        "renter_occupied_units",
        "median_home_value",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        # Census API may use negative sentinel
        # values for unavailable estimates.
        df.loc[
            df[column] < 0,
            column,
        ] = pd.NA

    # --------------------------------------------------------
    # DERIVED FEATURES
    # --------------------------------------------------------

    df["poverty_rate"] = (
        df["poverty_population"]
        /
        df["poverty_universe"]
        .replace(0, pd.NA)
        * 100
    )

    df["unemployment_rate"] = (
        df["unemployed_population"]
        /
        df["civilian_labor_force"]
        .replace(0, pd.NA)
        * 100
    )

    df["owner_occupied_rate"] = (
        df["owner_occupied_units"]
        /
        df["occupied_housing_units"]
        .replace(0, pd.NA)
        * 100
    )

    df["renter_occupied_rate"] = (
        df["renter_occupied_units"]
        /
        df["occupied_housing_units"]
        .replace(0, pd.NA)
        * 100
    )

    keep_columns = [
        "countyCode",
        "county_name",
        "year",
        "population",
        "median_household_income",
        "poverty_rate",
        "unemployment_rate",
        "occupied_housing_units",
        "owner_occupied_rate",
        "renter_occupied_rate",
        "median_home_value",
    ]

    return df[
        keep_columns
    ].copy()


# ============================================================
# VALIDATION
# ============================================================

def validate_year(
    df,
    year,
):

    print("\nValidation:")

    print(
        f"Rows:               "
        f"{len(df):,}"
    )

    print(
        f"Unique counties:    "
        f"{df['countyCode'].nunique():,}"
    )

    print(
        f"Duplicate counties: "
        f"{df['countyCode'].duplicated().sum():,}"
    )

    print(
        f"Population missing: "
        f"{df['population'].isna().sum():,}"
    )

    print(
        f"Income missing:     "
        f"{df['median_household_income'].isna().sum():,}"
    )

    print(
        f"Poverty missing:    "
        f"{df['poverty_rate'].isna().sum():,}"
    )

    if df["countyCode"].duplicated().any():

        raise ValueError(
            f"Duplicate Census counties "
            f"found for {year}"
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

def summarize(combined):

    print("\n" + "=" * 72)
    print("CENSUS ACS 2020-2024 SUMMARY")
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

            total_population=(
                "population",
                "sum",
            ),

            median_income=(
                "median_household_income",
                "median",
            ),

            median_poverty_rate=(
                "poverty_rate",
                "median",
            ),

            median_unemployment_rate=(
                "unemployment_rate",
                "median",
            ),

            median_home_value=(
                "median_home_value",
                "median",
            ),
        )
    )

    print(
        "\nTexas county ACS summary:"
    )

    print(
        annual.to_string(
            index=False,
            formatters={
                "total_population":
                    lambda x:
                    f"{x:,.0f}",

                "median_income":
                    lambda x:
                    f"${x:,.0f}",

                "median_poverty_rate":
                    lambda x:
                    f"{x:.2f}%",

                "median_unemployment_rate":
                    lambda x:
                    f"{x:.2f}%",

                "median_home_value":
                    lambda x:
                    f"${x:,.0f}",
            },
        )
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 72)
    print("FINAL STAGE — CENSUS ACS INGESTION")
    print("=" * 72)

    annual_frames = []

    for year in YEARS:

        raw = download_year(
            year
        )

        prepared = prepare_year(
            raw,
            year,
        )

        validate_year(
            prepared,
            year,
        )

        annual_frames.append(
            prepared
        )

        time.sleep(0.2)

    combined = pd.concat(
        annual_frames,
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

    summarize(
        combined
    )

    print(
        f"\nSaved → {OUTPUT_FILE}"
    )

    print(
        "\n✓ Census ACS socioeconomic "
        "features ready."
    )