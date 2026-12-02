from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


NRI_FILE = Path(
    "data/external/NRI_Table_Counties/NRI_Table_Counties.csv"
)

CLAIMS_FILE = Path(
    "outputs/checkpoint1/tx_2024_county_claims.csv"
)

OUTPUT_DIR = Path(
    "outputs/checkpoint2/nri"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD TEXAS NRI DATA
# ============================================================

def load_nri():

    columns = [
        "STATEABBRV",
        "COUNTY",
        "STCOFIPS",

        # Overall NRI
        "RISK_SCORE",
        "RISK_RATNG",

        # Inland flooding
        "IFLD_RISKS",
        "IFLD_RISKR",
        "IFLD_EALT",
        "IFLD_AFREQ",

        # Coastal flooding
        "CFLD_RISKS",
        "CFLD_RISKR",
        "CFLD_EALT",
        "CFLD_AFREQ",

        # Vulnerability / resilience
        "SOVI_SCORE",
        "SOVI_RATNG",
        "RESL_SCORE",
        "RESL_RATNG",
    ]

    nri = pd.read_csv(
        NRI_FILE,
        usecols=columns,
        dtype={
            "STCOFIPS": str,
        },
    )

    nri = nri[
        nri["STATEABBRV"] == "TX"
    ].copy()

    nri["countyCode"] = (
        nri["STCOFIPS"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(5)
    )

    print("=" * 72)
    print("CHECKPOINT 2 — FEMA NRI COMPARISON")
    print("=" * 72)

    print(
        f"\nTexas NRI counties: "
        f"{len(nri):,}"
    )

    return nri


# ============================================================
# LOAD OUR COUNTY RESULTS
# ============================================================

def load_claim_results():

    claims = pd.read_csv(
        CLAIMS_FILE,
        dtype={
            "countyCode": str,
        },
    )

    claims["countyCode"] = (
        claims["countyCode"]
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(5)
    )

    print(
        f"TX-2024 claim counties: "
        f"{len(claims):,}"
    )

    return claims


# ============================================================
# JOIN
# ============================================================

def join_data(
    claims,
    nri,
):

    selected_nri = nri[
        [
            "countyCode",
            "COUNTY",
            "RISK_SCORE",
            "RISK_RATNG",
            "IFLD_RISKS",
            "IFLD_RISKR",
            "IFLD_EALT",
            "IFLD_AFREQ",
            "CFLD_RISKS",
            "CFLD_RISKR",
            "CFLD_EALT",
            "CFLD_AFREQ",
            "SOVI_SCORE",
            "SOVI_RATNG",
            "RESL_SCORE",
            "RESL_RATNG",
        ]
    ].copy()

    merged = claims.merge(
        selected_nri,
        on="countyCode",
        how="left",
        validate="one_to_one",
    )

    print("\n" + "=" * 72)
    print("JOIN VALIDATION")
    print("=" * 72)

    print(
        f"Claim counties:      "
        f"{len(claims):,}"
    )

    print(
        f"Joined rows:         "
        f"{len(merged):,}"
    )

    print(
        f"NRI matches:         "
        f"{merged['RISK_SCORE'].notna().sum():,}"
    )

    print(
        f"Missing NRI matches: "
        f"{merged['RISK_SCORE'].isna().sum():,}"
    )

    return merged


# ============================================================
# CREATE RANKS
# ============================================================

def create_ranks(df):

    # Observed 2024 rankings
    df["claim_count_rank"] = (
        df["claim_count"]
        .rank(
            ascending=False,
            method="min",
        )
    )

    df["severity_rank"] = (
        df["average_claim_payment"]
        .rank(
            ascending=False,
            method="min",
        )
    )

    # FEMA benchmark rankings
    df["nri_overall_rank"] = (
        df["RISK_SCORE"]
        .rank(
            ascending=False,
            method="min",
        )
    )

    df["nri_inland_flood_rank"] = (
        df["IFLD_RISKS"]
        .rank(
            ascending=False,
            method="min",
        )
    )

    df["nri_coastal_flood_rank"] = (
        df["CFLD_RISKS"]
        .rank(
            ascending=False,
            method="min",
        )
    )

    return df


# ============================================================
# CORRELATIONS
# ============================================================

def correlation_analysis(df):

    print("\n" + "=" * 72)
    print("CORRELATION ANALYSIS")
    print("=" * 72)

    pairs = [
        (
            "Claim count vs Overall NRI",
            "claim_count",
            "RISK_SCORE",
        ),
        (
            "Claim count vs Inland Flood NRI",
            "claim_count",
            "IFLD_RISKS",
        ),
        (
            "Claim severity vs Overall NRI",
            "average_claim_payment",
            "RISK_SCORE",
        ),
        (
            "Claim severity vs Inland Flood NRI",
            "average_claim_payment",
            "IFLD_RISKS",
        ),
    ]

    results = []

    for label, x, y in pairs:

        valid = df[
            [x, y]
        ].dropna()

        if len(valid) < 3:
            continue

        pearson = (
            valid[x]
            .corr(
                valid[y],
                method="pearson",
            )
        )

        spearman = (
            valid[x]
            .corr(
                valid[y],
                method="spearman",
            )
        )

        results.append(
            {
                "comparison": label,
                "n_counties": len(valid),
                "pearson": pearson,
                "spearman": spearman,
            }
        )

        print(
            f"\n{label}"
        )

        print(
            f"Counties: {len(valid):,}"
        )

        print(
            f"Pearson:  {pearson:.4f}"
        )

        print(
            f"Spearman: {spearman:.4f}"
        )

    results_df = pd.DataFrame(
        results
    )

    results_df.to_csv(
        OUTPUT_DIR /
        "nri_correlations.csv",
        index=False,
    )

    return results_df


# ============================================================
# TOP-DECILE OVERLAP
# ============================================================

def top_decile_overlap(df):

    valid = df.dropna(
        subset=[
            "claim_count",
            "IFLD_RISKS",
        ]
    ).copy()

    n = len(valid)

    if n == 0:
        return None

    top_n = max(
        1,
        int(np.ceil(n * 0.10)),
    )

    observed_top = set(
        valid.nlargest(
            top_n,
            "claim_count",
        )["countyCode"]
    )

    nri_top = set(
        valid.nlargest(
            top_n,
            "IFLD_RISKS",
        )["countyCode"]
    )

    overlap = (
        observed_top
        & nri_top
    )

    overlap_pct = (
        len(overlap)
        / top_n
        * 100
    )

    print("\n" + "=" * 72)
    print("TOP-DECILE OVERLAP")
    print("=" * 72)

    print(
        f"Eligible counties: "
        f"{n:,}"
    )

    print(
        f"Top-decile size:    "
        f"{top_n:,}"
    )

    print(
        f"Overlap counties:   "
        f"{len(overlap):,}"
    )

    print(
        f"Overlap:            "
        f"{overlap_pct:.1f}%"
    )

    if overlap:
        print(
            "Matching FIPS:      "
            + ", ".join(
                sorted(overlap)
            )
        )

    return {
        "eligible_counties": n,
        "top_n": top_n,
        "overlap_count": len(overlap),
        "overlap_percent": overlap_pct,
    }


# ============================================================
# IDENTIFY DISAGREEMENTS
# ============================================================

def identify_disagreements(df):

    comparison = df.dropna(
        subset=[
            "claim_count_rank",
            "nri_inland_flood_rank",
        ]
    ).copy()

    comparison[
        "claim_vs_nri_rank_difference"
    ] = (
        comparison[
            "claim_count_rank"
        ]
        -
        comparison[
            "nri_inland_flood_rank"
        ]
    )

    comparison[
        "absolute_rank_difference"
    ] = (
        comparison[
            "claim_vs_nri_rank_difference"
        ].abs()
    )

    disagreement = (
        comparison.sort_values(
            "absolute_rank_difference",
            ascending=False,
        )
        .head(15)
    )

    print("\n" + "=" * 72)
    print("LARGEST OBSERVED CLAIM vs NRI DISAGREEMENTS")
    print("=" * 72)

    print(
        disagreement[
            [
                "countyCode",
                "COUNTY",
                "claim_count",
                "average_claim_payment",
                "IFLD_RISKS",
                "IFLD_RISKR",
                "claim_count_rank",
                "nri_inland_flood_rank",
                "absolute_rank_difference",
            ]
        ].to_string(
            index=False
        )
    )

    disagreement.to_csv(
        OUTPUT_DIR /
        "largest_nri_disagreements.csv",
        index=False,
    )

    return disagreement


# ============================================================
# CREATE PLOT
# ============================================================

def create_plot(df):

    plot_df = df.dropna(
        subset=[
            "claim_count",
            "IFLD_RISKS",
        ]
    ).copy()

    plt.figure(
        figsize=(9, 6)
    )

    plt.scatter(
        plot_df["IFLD_RISKS"],
        plot_df["claim_count"],
        alpha=0.7,
    )

    plt.xlabel(
        "FEMA NRI Inland Flood Risk Score"
    )

    plt.ylabel(
        "Observed NFIP Claims — 2024"
    )

    plt.title(
        "Observed Texas NFIP Claims vs FEMA Inland Flood Risk"
    )

    plt.tight_layout()

    output = (
        OUTPUT_DIR /
        "claims_vs_nri_inland_flood.png"
    )

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"\nSaved comparison plot → "
        f"{output}"
    )


# ============================================================
# SAVE JOINED TABLE
# ============================================================

def save_joined_table(df):

    output = (
        OUTPUT_DIR /
        "tx_2024_claims_nri_comparison.csv"
    )

    df.to_csv(
        output,
        index=False,
    )

    print(
        f"Saved joined table → "
        f"{output}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    nri = load_nri()

    claims = load_claim_results()

    merged = join_data(
        claims,
        nri,
    )

    merged = create_ranks(
        merged
    )

    correlation_analysis(
        merged
    )

    top_decile_overlap(
        merged
    )

    identify_disagreements(
        merged
    )

    create_plot(
        merged
    )

    save_joined_table(
        merged
    )

    print(
        "\n✓ FEMA NRI comparison complete."
    )