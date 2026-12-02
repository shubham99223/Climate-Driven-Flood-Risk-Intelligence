from pathlib import Path
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

CLAIMS_FILE = Path(
    "data/processed/nfip_claims_county_year_tx_2020_2024.parquet"
)

NOAA_FILE = Path(
    "data/processed/noaa_tx_2020_2024_county_year_features.parquet"
)

OUTPUT_FILE = Path(
    "data/modeling/tx_2020_2024_county_year_modeling.parquet"
)

TRAIN_FILE = Path(
    "data/modeling/tx_2020_2023_train.parquet"
)

TEST_FILE = Path(
    "data/modeling/tx_2024_test.parquet"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    claims = pd.read_parquet(
        CLAIMS_FILE
    )

    noaa = pd.read_parquet(
        NOAA_FILE
    )

    print("=" * 72)
    print("FINAL STAGE — MULTI-YEAR MODELING TABLE")
    print("=" * 72)

    print(
        f"\nNFIP county-year rows: "
        f"{len(claims):,}"
    )

    print(
        f"NOAA county-year rows: "
        f"{len(noaa):,}"
    )

    return claims, noaa


# ============================================================
# NORMALIZE KEYS
# ============================================================

def normalize_keys(
    claims,
    noaa,
):

    claims = claims.copy()
    noaa = noaa.copy()

    claims["countyCode"] = (
        claims["countyCode"]
        .astype(str)
        .str.replace(
            ".0",
            "",
            regex=False,
        )
        .str.zfill(5)
    )

    noaa["countyCode"] = (
        noaa["countyCode"]
        .astype(str)
        .str.replace(
            ".0",
            "",
            regex=False,
        )
        .str.zfill(5)
    )

    claims = claims.rename(
        columns={
            "yearOfLoss": "year"
        }
    )

    claims["year"] = pd.to_numeric(
        claims["year"],
        errors="raise",
    ).astype(int)

    noaa["year"] = pd.to_numeric(
        noaa["year"],
        errors="raise",
    ).astype(int)

    return claims, noaa


# ============================================================
# PREPARE NOAA
# ============================================================

def prepare_noaa(noaa):

    # Magnitude is not directly comparable across
    # different NOAA event types, so exclude it from
    # this first final-stage temporal model.

    drop_columns = [
        "mean_event_magnitude",
        "max_event_magnitude",
    ]

    noaa = noaa.drop(
        columns=[
            column
            for column in drop_columns
            if column in noaa.columns
        ]
    )

    return noaa


# ============================================================
# JOIN CLAIMS + NOAA
# ============================================================

def join_data(
    claims,
    noaa,
):

    original_rows = len(
        claims
    )

    model = claims.merge(
        noaa,
        on=[
            "countyCode",
            "year",
        ],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    matched = (
        model["_merge"]
        == "both"
    ).sum()

    unmatched = (
        model["_merge"]
        == "left_only"
    ).sum()

    print("\n" + "=" * 72)
    print("JOIN VALIDATION")
    print("=" * 72)

    print(
        f"NFIP county-years:       "
        f"{original_rows:,}"
    )

    print(
        f"Rows after join:         "
        f"{len(model):,}"
    )

    print(
        f"NOAA matched rows:       "
        f"{matched:,}"
    )

    print(
        f"NOAA unmatched rows:     "
        f"{unmatched:,}"
    )

    print(
        f"NOAA match rate:         "
        f"{matched / len(model) * 100:.2f}%"
    )

    if len(model) != original_rows:

        raise ValueError(
            "Join changed the number "
            "of NFIP county-year rows."
        )

    model["noaa_data_available"] = (
        model["_merge"]
        == "both"
    ).astype(int)

    model = model.drop(
        columns=["_merge"]
    )

    return model


# ============================================================
# FILL NOAA MISSING VALUES
# ============================================================

def fill_noaa_missing(model):

    """
    A missing NOAA county-year match means no county-level
    event record was found in the downloaded NOAA Details
    data for that county/year.

    Count/damage fields are therefore set to zero while
    noaa_data_available preserves whether an actual NOAA
    county-year record existed.
    """

    noaa_columns = [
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

    for column in noaa_columns:

        if column in model.columns:

            model[column] = (
                pd.to_numeric(
                    model[column],
                    errors="coerce",
                )
                .fillna(0)
            )

    return model


# ============================================================
# ADD MODELING FEATURES
# ============================================================

def add_features(model):

    # Payment-known percentage gives us a useful
    # data-quality indicator for each county-year.

    model[
        "payment_known_rate"
    ] = (
        model[
            "payment_known_claims"
        ]
        /
        model[
            "claim_count"
        ].replace(
            0,
            pd.NA,
        )
    )

    # Log transforms help control extreme skew
    # in NOAA damage and observed severity.

    model[
        "log_noaa_property_damage"
    ] = (
        model[
            "noaa_property_damage"
        ]
        .clip(lower=0)
        .apply(
            lambda value:
            __import__("numpy").log1p(
                value
            )
        )
    )

    model[
        "log_average_claim_payment"
    ] = (
        model[
            "average_claim_payment"
        ]
        .clip(lower=0)
        .apply(
            lambda value:
            __import__("numpy").log1p(
                value
            )
            if pd.notna(value)
            else pd.NA
        )
    )

    return model


# ============================================================
# TEMPORAL SPLIT
# ============================================================

def create_temporal_split(model):

    train = model[
        model["year"] <= 2023
    ].copy()

    test = model[
        model["year"] == 2024
    ].copy()

    print("\n" + "=" * 72)
    print("STRICT TEMPORAL SPLIT")
    print("=" * 72)

    print(
        "Training years: "
        "2020-2023"
    )

    print(
        "Testing year:   "
        "2024"
    )

    print(
        f"\nTraining county-years: "
        f"{len(train):,}"
    )

    print(
        f"Testing county-years:  "
        f"{len(test):,}"
    )

    print(
        f"Training claims:       "
        f"{train['claim_count'].sum():,}"
    )

    print(
        f"Testing claims:        "
        f"{test['claim_count'].sum():,}"
    )

    print(
        f"\n2024 NOAA matches:     "
        f"{test['noaa_data_available'].sum():,}"
        f"/{len(test):,}"
    )

    print(
        f"2024 NOAA coverage:    "
        f"{test['noaa_data_available'].mean() * 100:.2f}%"
    )

    if train.empty:

        raise ValueError(
            "Temporal training dataset is empty."
        )

    if test.empty:

        raise ValueError(
            "Temporal testing dataset is empty."
        )

    return train, test


# ============================================================
# VALIDATION
# ============================================================

def validate(
    model,
    train,
    test,
):

    print("\n" + "=" * 72)
    print("MODELING DATA VALIDATION")
    print("=" * 72)

    duplicate_count = (
        model.duplicated(
            subset=[
                "countyCode",
                "year",
            ]
        )
        .sum()
    )

    print(
        f"Duplicate county-years: "
        f"{duplicate_count:,}"
    )

    print(
        f"Unique counties:        "
        f"{model['countyCode'].nunique():,}"
    )

    print(
        f"Year range:             "
        f"{model['year'].min()} - "
        f"{model['year'].max()}"
    )

    print(
        f"Total claims:           "
        f"{model['claim_count'].sum():,}"
    )

    print(
        f"Payment-known claims:   "
        f"{model['payment_known_claims'].sum():,}"
    )

    print(
        f"NOAA matched rows:      "
        f"{model['noaa_data_available'].sum():,}"
    )

    print(
        f"NOAA coverage:          "
        f"{model['noaa_data_available'].mean() * 100:.2f}%"
    )

    if duplicate_count:

        raise ValueError(
            "Duplicate county-year rows detected."
        )

    # Temporal leakage check
    if train["year"].max() >= test["year"].min():

        raise ValueError(
            "Temporal leakage detected."
        )

    print(
        "Temporal leakage check: PASS"
    )


# ============================================================
# YEAR SUMMARY
# ============================================================

def summarize_by_year(model):

    annual = (
        model.groupby(
            "year",
            as_index=False,
        )
        .agg(
            county_years=(
                "countyCode",
                "size",
            ),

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

            observed_payments=(
                "total_claim_payment",
                "sum",
            ),

            noaa_events=(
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
        )
    )

    print("\n" + "=" * 72)
    print("COUNTY-YEAR MODELING SUMMARY")
    print("=" * 72)

    print(
        annual.to_string(
            index=False,
            formatters={
                "observed_payments":
                    lambda value:
                    f"${value:,.2f}"
            },
        )
    )

    return annual


# ============================================================
# SAVE
# ============================================================

def save(
    model,
    train,
    test,
    annual,
):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    train.to_parquet(
        TRAIN_FILE,
        index=False,
    )

    test.to_parquet(
        TEST_FILE,
        index=False,
    )

    annual.to_csv(
        "outputs/final_multiyear_data_summary.csv",
        index=False,
    )

    print("\nSaved:")

    print(
        f"  Full  → {OUTPUT_FILE}"
    )

    print(
        f"  Train → {TRAIN_FILE}"
    )

    print(
        f"  Test  → {TEST_FILE}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    claims, noaa = load_data()

    claims, noaa = normalize_keys(
        claims,
        noaa,
    )

    noaa = prepare_noaa(
        noaa
    )

    model = join_data(
        claims,
        noaa,
    )

    model = fill_noaa_missing(
        model
    )

    model = add_features(
        model
    )

    train, test = create_temporal_split(
        model
    )

    validate(
        model,
        train,
        test,
    )

    annual = summarize_by_year(
        model
    )

    save(
        model,
        train,
        test,
        annual,
    )

    print("\n" + "=" * 72)
    print("FINAL TEMPORAL MODELING DATASET READY")
    print("=" * 72)

    print(
        "\n✓ NFIP + NOAA county-year join complete."
    )

    print(
        "✓ 2020-2023 training set created."
    )

    print(
        "✓ 2024 out-of-time test set created."
    )

    print(
        "✓ Temporal leakage validation passed."
    )