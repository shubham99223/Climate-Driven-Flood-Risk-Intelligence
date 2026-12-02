from pathlib import Path
import json

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Flood Risk Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS
# ============================================================

CLAIMS_FILE = Path(
    "data/processed/nfip_claims_county_year_tx_2020_2024.parquet"
)

NOAA_FILE = Path(
    "data/processed/noaa_tx_2020_2024_county_year_features.parquet"
)

NRI_FILE = Path(
    "outputs/checkpoint2/nri/tx_2024_claims_nri_comparison.csv"
)

PREDICTIONS_FILE = Path(
    "outputs/final/temporal_severity/temporal_2024_predictions.csv"
)

SHAP_FILE = Path(
    "outputs/final/explainability/temporal_shap_importance.csv"
)

ERROR_FILE = Path(
    "outputs/final/explainability/temporal_error_summary.json"
)

METRICS_FILE = Path(
    "outputs/final/temporal_severity/temporal_severity_metrics.json"
)

AGENT_DIR = Path(
    "outputs/final/agent_v3"
)


# ============================================================
# THEME
# ============================================================

RED = "#E31937"
RED_LIGHT = "#FF5266"
RED_DARK = "#A80F25"
BLACK = "#080808"
WHITE = "#FFFFFF"
GRID = "#333333"


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
<style>

html,
body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.stApp {
    background-color: #080808 !important;
    color: #ffffff !important;
}

.block-container {
    max-width: 1500px;
    padding-top: 3.2rem !important;
    padding-bottom: 4rem !important;
}

[data-testid="stHeader"] {
    background-color: #080808 !important;
}

[data-testid="stToolbar"] {
    background-color: transparent !important;
}

h1, h2, h3, h4, h5, h6 {
    color: #ffffff !important;
}

p, li {
    color: #ffffff;
}

.section-title {
    color: #ffffff !important;
    font-size: 1.5rem;
    font-weight: 750;
    border-left: 5px solid #E31937;
    padding-left: 12px;
    margin-top: 1rem;
    margin-bottom: 1rem;
}


/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #111111 !important;
    border-right: 3px solid #E31937;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

[data-testid="stSidebar"] hr {
    border-color: #444444 !important;
}


/* TABS */

[data-testid="stTabs"] {
    background-color: transparent !important;
}

[data-baseweb="tab-list"] {
    gap: 5px;
    border-bottom: 1px solid #444444;
}

button[data-baseweb="tab"] {
    color: #aaaaaa !important;
    font-weight: 650 !important;
    background-color: transparent !important;
}

button[data-baseweb="tab"]:hover {
    color: #ffffff !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #ffffff !important;
    border-bottom: 3px solid #E31937 !important;
}

[data-baseweb="tab-highlight"] {
    background-color: #E31937 !important;
}


/* METRICS */

[data-testid="stMetric"] {
    background-color: #151515 !important;
    border: 1px solid #333333;
    border-top: 4px solid #E31937;
    border-radius: 8px;
    padding: 16px;
}

[data-testid="stMetricLabel"] * {
    color: #bbbbbb !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: 800 !important;
}


/* ALERTS */

[data-testid="stAlert"] {
    background-color: #151515 !important;
    color: #ffffff !important;
    border: 1px solid #444444 !important;
    border-left: 5px solid #E31937 !important;
}

[data-testid="stAlert"] * {
    color: #ffffff !important;
}


/* SELECTS */

[data-baseweb="select"] > div {
    background-color: #181818 !important;
    color: #ffffff !important;
    border-color: #444444 !important;
}

[data-baseweb="select"] span {
    color: #ffffff !important;
}

[role="listbox"] {
    background-color: #181818 !important;
}

[role="option"] {
    background-color: #181818 !important;
    color: #ffffff !important;
}

[role="option"]:hover {
    background-color: #E31937 !important;
}


/* BUTTONS */

.stButton > button {
    background-color: #E31937 !important;
    color: #ffffff !important;
    border: 1px solid #E31937 !important;
    font-weight: 750;
}

.stButton > button:hover {
    background-color: #ffffff !important;
    color: #111111 !important;
}


/* DOWNLOAD */

.stDownloadButton > button {
    background-color: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #ffffff !important;
    font-weight: 750;
}

.stDownloadButton > button:hover {
    background-color: #E31937 !important;
    color: #ffffff !important;
}


/* DATAFRAME */

[data-testid="stDataFrame"] {
    background-color: #ffffff !important;
    border: 2px solid #333333;
    border-radius: 8px;
}


/* EXPANDERS */

[data-testid="stExpander"] {
    background-color: #151515 !important;
    border: 1px solid #333333 !important;
    border-radius: 8px !important;
}

[data-testid="stExpander"] * {
    color: #ffffff !important;
}


/* TEXTAREA */

textarea {
    background-color: #ffffff !important;
    color: #111111 !important;
    border: 2px solid #E31937 !important;
}


/* CUSTOM CARDS */

.dark-card {
    background-color: #111111;
    color: #ffffff;
    border: 1px solid #333333;
    border-top: 5px solid #ffffff;
    border-radius: 8px;
    padding: 22px;
}

.dark-card * {
    color: #ffffff !important;
}

.red-card {
    background-color: #E31937;
    color: #ffffff;
    border-radius: 8px;
    padding: 22px;
}

.red-card * {
    color: #ffffff !important;
}

.risk-card {
    background-color: #151515;
    color: #ffffff;
    border: 1px solid #333333;
    border-left: 5px solid #E31937;
    border-radius: 8px;
    padding: 18px;
    margin: 12px 0;
}

.risk-card * {
    color: #ffffff !important;
}


/* CAPTIONS */

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: #aaaaaa !important;
}


/* DIVIDERS */

hr {
    border-color: #333333 !important;
}


/* SCROLLBAR */

::-webkit-scrollbar {
    width: 10px;
    height: 10px;
}

::-webkit-scrollbar-track {
    background: #111111;
}

::-webkit-scrollbar-thumb {
    background: #555555;
    border-radius: 5px;
}

::-webkit-scrollbar-thumb:hover {
    background: #E31937;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def normalize_fips(series):
    return (
        series
        .astype(str)
        .str.replace(".0", "", regex=False)
        .str.zfill(5)
    )


def money(value, decimals=0):
    if value is None or pd.isna(value):
        return "N/A"

    return f"${float(value):,.{decimals}f}"


def integer(value):
    if value is None or pd.isna(value):
        return "N/A"

    return f"{int(value):,}"


def decimal(value, places=2):
    if value is None or pd.isna(value):
        return "N/A"

    return f"{float(value):.{places}f}"


def safe_value(row, column):
    if row is None:
        return None

    if column not in row.index:
        return None

    value = row[column]

    if pd.isna(value):
        return None

    return value


def first_row(df):
    if df.empty:
        return None

    return df.iloc[0]


# ============================================================
# RED BAR CHART
# ============================================================

def red_bar_chart(
    df,
    x,
    y,
    x_title=None,
    y_title=None,
):

    if df.empty:
        return

    chart = (
        alt.Chart(df)
        .mark_bar(
            color=RED,
            cornerRadiusTopLeft=5,
            cornerRadiusTopRight=5,
        )
        .encode(
            x=alt.X(
                f"{x}:O",
                title=x_title,
                axis=alt.Axis(
                    labelColor=WHITE,
                    titleColor=WHITE,
                    grid=False,
                    labelAngle=0,
                ),
            ),

            y=alt.Y(
                f"{y}:Q",
                title=y_title,
                axis=alt.Axis(
                    labelColor=WHITE,
                    titleColor=WHITE,
                    grid=True,
                    gridColor=GRID,
                ),
            ),

            tooltip=[
                alt.Tooltip(
                    f"{x}:O",
                    title=x_title or x,
                ),
                alt.Tooltip(
                    f"{y}:Q",
                    title=y_title or y,
                    format=",",
                ),
            ],
        )
        .properties(
            height=360,
        )
        .configure_view(
            strokeOpacity=0
        )
        .configure(
            background=BLACK
        )
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )


# ============================================================
# RED LINE CHART
# ============================================================

def red_line_chart(
    df,
    x,
    y_columns,
    x_title=None,
    y_title=None,
):

    if df.empty:
        return

    plot_df = (
        df[
            [x] + y_columns
        ]
        .copy()
        .melt(
            id_vars=x,
            var_name="Metric",
            value_name="Value",
        )
    )

    chart = (
        alt.Chart(plot_df)
        .mark_line(
            point=alt.OverlayMarkDef(
                filled=True,
                size=80,
            ),
            strokeWidth=3,
        )
        .encode(
            x=alt.X(
                f"{x}:O",
                title=x_title,
                axis=alt.Axis(
                    labelColor=WHITE,
                    titleColor=WHITE,
                    grid=False,
                    labelAngle=0,
                ),
            ),

            y=alt.Y(
                "Value:Q",
                title=y_title,
                axis=alt.Axis(
                    labelColor=WHITE,
                    titleColor=WHITE,
                    grid=True,
                    gridColor=GRID,
                ),
            ),

            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    range=[
                        RED,
                        RED_LIGHT,
                        RED_DARK,
                        WHITE,
                        "#888888",
                        "#FF8A9A",
                    ]
                ),
                legend=alt.Legend(
                    title="",
                    labelColor=WHITE,
                    titleColor=WHITE,
                    orient="top",
                ),
            ),

            tooltip=[
                alt.Tooltip(
                    f"{x}:O",
                    title=x_title or "Year",
                ),
                alt.Tooltip(
                    "Metric:N",
                    title="Metric",
                ),
                alt.Tooltip(
                    "Value:Q",
                    title="Value",
                    format=",",
                ),
            ],
        )
        .properties(
            height=360,
        )
        .configure_view(
            strokeOpacity=0
        )
        .configure(
            background=BLACK
        )
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )


# ============================================================
# VALIDATE FILES
# ============================================================

required_files = [
    CLAIMS_FILE,
    NOAA_FILE,
    NRI_FILE,
    PREDICTIONS_FILE,
    SHAP_FILE,
    ERROR_FILE,
    METRICS_FILE,
]

missing_files = [
    str(path)
    for path in required_files
    if not path.exists()
]

if missing_files:

    st.error(
        "Required project outputs are missing."
    )

    for path in missing_files:
        st.code(path)

    st.stop()


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    claims = pd.read_parquet(
        CLAIMS_FILE
    )

    noaa = pd.read_parquet(
        NOAA_FILE
    )

    nri = pd.read_csv(
        NRI_FILE,
        dtype={"countyCode": str},
    )

    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        dtype={"countyCode": str},
    )

    shap = pd.read_csv(
        SHAP_FILE
    )

    with open(
        ERROR_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        errors = json.load(file)

    with open(
        METRICS_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        metrics = json.load(file)

    claims["countyCode"] = normalize_fips(
        claims["countyCode"]
    )

    noaa["countyCode"] = normalize_fips(
        noaa["countyCode"]
    )

    nri["countyCode"] = normalize_fips(
        nri["countyCode"]
    )

    predictions["countyCode"] = normalize_fips(
        predictions["countyCode"]
    )

    return (
        claims,
        noaa,
        nri,
        predictions,
        shap,
        errors,
        metrics,
    )


try:

    (
        claims,
        noaa,
        nri,
        predictions,
        shap_df,
        error_summary,
        model_metrics,
    ) = load_data()

except Exception as exc:

    st.error(
        "Dashboard data could not be loaded."
    )

    st.exception(exc)

    st.stop()


# ============================================================
# COUNTY LOOKUP
# ============================================================

county_lookup = (
    nri[
        [
            "countyCode",
            "COUNTY",
        ]
    ]
    .drop_duplicates()
    .copy()
)

county_lookup["COUNTY"] = (
    county_lookup["COUNTY"]
    .fillna("Unknown")
    .astype(str)
)

county_lookup["label"] = (
    county_lookup["COUNTY"]
    + " County ("
    + county_lookup["countyCode"]
    + ")"
)

county_lookup = (
    county_lookup
    .sort_values("COUNTY")
)

labels = county_lookup[
    "label"
].tolist()

county_map = dict(
    zip(
        county_lookup["label"],
        county_lookup["countyCode"],
    )
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "FLOOD RISK"
)

st.sidebar.markdown(
    "**INTELLIGENCE PLATFORM**"
)

st.sidebar.markdown("---")


default_index = 0

for index, label in enumerate(labels):

    if "Harris County" in label:
        default_index = index
        break


selected_label = st.sidebar.selectbox(
    "Texas County",
    labels,
    index=default_index,
)

county_code = county_map[
    selected_label
]


selected_year = st.sidebar.slider(
    "Analysis Year",
    min_value=2020,
    max_value=2024,
    value=2024,
    step=1,
)


show_data = st.sidebar.toggle(
    "Show Raw Data",
    value=False,
)


st.sidebar.markdown("---")

st.sidebar.markdown(
    """
### PIPELINE

NFIP Claims  
↓  
NOAA Hazards  
↓  
Temporal ML  
↓  
SHAP Explainability  
↓  
FEMA NRI  
↓  
Agent V3
"""
)

st.sidebar.markdown("---")

st.sidebar.success(
    "TEMPORAL VALIDATION\n\n"
    "TRAIN: 2020–2023\n\n"
    "TEST: 2024"
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
<h1 style="
    color:#FFFFFF;
    font-size:42px;
    font-weight:800;
    margin-top:5px;
    margin-bottom:5px;
">
Climate-Driven
<span style="color:#E31937;">
Flood Risk Intelligence
</span>
</h1>

<p style="
    color:#CCCCCC;
    font-size:16px;
    margin-top:0;
    margin-bottom:25px;
">
Multi-year insurance outcomes · NOAA climate hazards ·
temporal machine learning · explainability ·
regional decision support
</p>
""",
    unsafe_allow_html=True,
)


st.info(
    f"Selected: **{selected_label}** · "
    f"Analysis Year: **{selected_year}**"
)


# ============================================================
# FILTER DATA
# ============================================================

claims_year = claims[
    (
        claims["countyCode"]
        == county_code
    )
    &
    (
        claims["yearOfLoss"]
        == selected_year
    )
]


noaa_year = noaa[
    (
        noaa["countyCode"]
        == county_code
    )
    &
    (
        noaa["year"]
        == selected_year
    )
]


nri_county = nri[
    nri["countyCode"]
    == county_code
]


prediction_county = predictions[
    predictions["countyCode"]
    == county_code
]


claim_row = first_row(
    claims_year
)

noaa_row = first_row(
    noaa_year
)

nri_row = first_row(
    nri_county
)

prediction_row = first_row(
    prediction_county
)


# ============================================================
# TABS
# ============================================================

(
    overview_tab,
    trends_tab,
    model_tab,
    benchmark_tab,
    compare_tab,
    agent_tab,
    data_tab,
) = st.tabs(
    [
        "OVERVIEW",
        "HISTORICAL TRENDS",
        "MODEL & SHAP",
        "FEMA BENCHMARK",
        "COMPARE COUNTIES",
        "AGENT V3",
        "DATA EXPLORER",
    ]
)


# ============================================================
# TAB 1 — OVERVIEW
# ============================================================

with overview_tab:

    st.markdown(
        '<div class="section-title">'
        'Executive Risk Snapshot'
        '</div>',
        unsafe_allow_html=True,
    )


    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "NFIP Claims",
        integer(
            safe_value(
                claim_row,
                "claim_count",
            )
        ),
    )

    c2.metric(
        "Observed Payments",
        money(
            safe_value(
                claim_row,
                "total_claim_payment",
            )
        ),
    )

    c3.metric(
        "Average Severity",
        money(
            safe_value(
                claim_row,
                "average_claim_payment",
            )
        ),
    )

    c4.metric(
        "FEMA Inland Risk",
        safe_value(
            nri_row,
            "IFLD_RISKR",
        )
        or "N/A",
    )


    st.markdown(
        '<div class="section-title">'
        'Climate Hazard Snapshot'
        '</div>',
        unsafe_allow_html=True,
    )


    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "NOAA Events",
        integer(
            safe_value(
                noaa_row,
                "noaa_event_count",
            )
        ),
    )

    c2.metric(
        "Flood Events",
        integer(
            safe_value(
                noaa_row,
                "flood_event_count",
            )
        ),
    )

    c3.metric(
        "Flash Floods",
        integer(
            safe_value(
                noaa_row,
                "flash_flood_count",
            )
        ),
    )

    c4.metric(
        "Thunderstorms",
        integer(
            safe_value(
                noaa_row,
                "thunderstorm_count",
            )
        ),
    )


    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Tornadoes",
        integer(
            safe_value(
                noaa_row,
                "tornado_count",
            )
        ),
    )

    c2.metric(
        "Hail Events",
        integer(
            safe_value(
                noaa_row,
                "hail_count",
            )
        ),
    )

    c3.metric(
        "NOAA Property Damage",
        money(
            safe_value(
                noaa_row,
                "noaa_property_damage",
            )
        ),
    )


    if selected_year == 2024:

        st.markdown(
            '<div class="section-title">'
            '2024 Out-of-Time Prediction'
            '</div>',
            unsafe_allow_html=True,
        )


        if prediction_row is not None:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Observed Severity",
                money(
                    safe_value(
                        prediction_row,
                        "actual_severity",
                    )
                ),
            )

            c2.metric(
                "Model Severity Estimate",
                money(
                    safe_value(
                        prediction_row,
                        "model_prediction",
                    )
                ),
            )

            c3.metric(
                "Absolute Difference",
                money(
                    safe_value(
                        prediction_row,
                        "model_absolute_error",
                    )
                ),
            )

        else:

            st.info(
                "A temporal severity estimate is "
                "not available for this county."
            )


# ============================================================
# TAB 2 — HISTORICAL TRENDS
# ============================================================

with trends_tab:

    st.markdown(
        '<div class="section-title">'
        'NFIP Claims History'
        '</div>',
        unsafe_allow_html=True,
    )


    history = (
        claims[
            claims["countyCode"]
            == county_code
        ]
        .sort_values(
            "yearOfLoss"
        )
        .copy()
    )


    if not history.empty:

        red_bar_chart(
            history,
            x="yearOfLoss",
            y="claim_count",
            x_title="Year",
            y_title="NFIP Claims",
        )


        st.markdown(
            '<div class="section-title">'
            'Observed Claim Payments'
            '</div>',
            unsafe_allow_html=True,
        )


        red_line_chart(
            history,
            x="yearOfLoss",
            y_columns=[
                "total_claim_payment",
            ],
            x_title="Year",
            y_title="Claim Payments ($)",
        )


    st.markdown(
        '<div class="section-title">'
        'NOAA Hazard History'
        '</div>',
        unsafe_allow_html=True,
    )


    hazard_history = (
        noaa[
            noaa["countyCode"]
            == county_code
        ]
        .sort_values(
            "year"
        )
        .copy()
    )


    if not hazard_history.empty:

        red_line_chart(
            hazard_history,
            x="year",
            y_columns=[
                "flood_event_count",
                "flash_flood_count",
                "thunderstorm_count",
                "tornado_count",
                "hail_count",
            ],
            x_title="Year",
            y_title="NOAA Event Count",
        )


    if show_data:

        st.markdown(
            "### NFIP Historical Data"
        )

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True,
        )


        st.markdown(
            "### NOAA Historical Data"
        )

        st.dataframe(
            hazard_history,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# TAB 3 — MODEL & SHAP
# ============================================================

with model_tab:

    st.markdown(
        '<div class="section-title">'
        'Temporal Model Evaluation'
        '</div>',
        unsafe_allow_html=True,
    )


    temporal_model = model_metrics[
        "temporal_xgboost"
    ]


    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Temporal XGBoost MAE",
        money(
            temporal_model["MAE"]
        ),
    )

    c2.metric(
        "Temporal XGBoost RMSE",
        money(
            temporal_model["RMSE"]
        ),
    )

    c3.metric(
        "Temporal XGBoost R²",
        decimal(
            temporal_model["R2"],
            3,
        ),
    )


    st.markdown(
        """
<div class="risk-card">

<b>Validation Design</b><br><br>

The final evaluation uses a strict out-of-time design.

The model is trained on <b>2020–2023</b> and evaluated
only on the completely held-out <b>2024</b> period.

This prevents future observations from entering the
training data and provides a realistic temporal test.

</div>
""",
        unsafe_allow_html=True,
    )


    if prediction_row is not None:

        st.markdown(
            '<div class="section-title">'
            'Selected County Prediction'
            '</div>',
            unsafe_allow_html=True,
        )


        actual = safe_value(
            prediction_row,
            "actual_severity",
        )

        predicted = safe_value(
            prediction_row,
            "model_prediction",
        )

        error = safe_value(
            prediction_row,
            "model_absolute_error",
        )


        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Observed",
            money(actual),
        )

        c2.metric(
            "Model Estimate",
            money(predicted),
        )

        c3.metric(
            "Absolute Difference",
            money(error),
        )


        if (
            actual is not None
            and predicted is not None
        ):

            prediction_chart = pd.DataFrame(
                {
                    "Type": [
                        "Observed",
                        "Model Estimate",
                    ],
                    "Severity": [
                        actual,
                        predicted,
                    ],
                }
            )

            red_bar_chart(
                prediction_chart,
                x="Type",
                y="Severity",
                x_title=None,
                y_title="Average Claim Severity ($)",
            )


        if error is not None:

            percentile = (
                predictions[
                    "model_absolute_error"
                ]
                .le(
                    float(error)
                )
                .mean()
                * 100
            )

            st.write(
                f"**County Error Percentile:** "
                f"{percentile:.0f}th percentile "
                f"within the held-out 2024 evaluation."
            )

            st.progress(
                min(
                    percentile / 100,
                    1.0,
                )
            )


    st.markdown(
        '<div class="section-title">'
        'Final Temporal SHAP Drivers'
        '</div>',
        unsafe_allow_html=True,
    )


    top_shap = (
        shap_df
        .sort_values(
            "mean_abs_shap",
            ascending=False,
        )
        .head(12)
    )


    plot_df = (
        top_shap
        .sort_values(
            "mean_abs_shap",
            ascending=True,
        )
    )


    fig, ax = plt.subplots(
        figsize=(10, 6),
        facecolor="white",
    )

    ax.set_facecolor(
        "white"
    )

    ax.barh(
        plot_df["feature"],
        plot_df["mean_abs_shap"],
        color=RED,
    )

    ax.set_xlabel(
        "Mean |SHAP value|",
        color="black",
    )

    ax.set_title(
        "Global Drivers — Held-Out 2024 Evaluation",
        color="black",
        fontweight="bold",
    )

    ax.tick_params(
        axis="x",
        colors="black",
    )

    ax.tick_params(
        axis="y",
        colors="black",
    )

    for spine in ax.spines.values():

        spine.set_color(
            "#333333"
        )


    plt.tight_layout()


    st.pyplot(
        fig,
        use_container_width=True,
    )


    plt.close(fig)


    st.caption(
        "SHAP values describe model associations "
        "and are not interpreted as causal effects."
    )


    st.markdown(
        '<div class="section-title">'
        'Held-Out 2024 Error Context'
        '</div>',
        unsafe_allow_html=True,
    )


    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Median Absolute Error",
        money(
            error_summary[
                "median_absolute_error"
            ]
        ),
    )

    c2.metric(
        "75th Percentile",
        money(
            error_summary[
                "p75_absolute_error"
            ]
        ),
    )

    c3.metric(
        "90th Percentile",
        money(
            error_summary[
                "p90_absolute_error"
            ]
        ),
    )

    c4.metric(
        "95th Percentile",
        money(
            error_summary[
                "p95_absolute_error"
            ]
        ),
    )


# ============================================================
# TAB 4 — FEMA BENCHMARK
# ============================================================

with benchmark_tab:

    st.markdown(
        '<div class="section-title">'
        'FEMA National Risk Index'
        '</div>',
        unsafe_allow_html=True,
    )


    if nri_row is not None:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Overall Score",
            decimal(
                safe_value(
                    nri_row,
                    "RISK_SCORE",
                )
            ),
        )

        c2.metric(
            "Overall Rating",
            safe_value(
                nri_row,
                "RISK_RATNG",
            )
            or "N/A",
        )

        c3.metric(
            "Inland Flood Score",
            decimal(
                safe_value(
                    nri_row,
                    "IFLD_RISKS",
                )
            ),
        )

        c4.metric(
            "Inland Flood Rating",
            safe_value(
                nri_row,
                "IFLD_RISKR",
            )
            or "N/A",
        )


        c1, c2 = st.columns(2)

        c1.metric(
            "Observed Claim Rank",
            integer(
                safe_value(
                    nri_row,
                    "claim_count_rank",
                )
            ),
        )

        c2.metric(
            "NRI Inland Flood Rank",
            integer(
                safe_value(
                    nri_row,
                    "nri_inland_flood_rank",
                )
            ),
        )


    st.markdown(
        """
<div class="risk-card">

<h3>External Benchmark Finding</h3>

<b>Claim Count vs Inland-Flood NRI</b><br>
Spearman ρ = 0.3448

<br><br>

<b>Claim Severity vs Inland-Flood NRI</b><br>
Spearman ρ = 0.0239

<br><br>

<b>Top-Decile Overlap</b><br>
20%

<br><br>

The comparison shows that FEMA's broader risk benchmark
and observed insurance outcomes capture different
dimensions of regional flood risk.

</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# TAB 5 — COUNTY COMPARISON
# ============================================================

with compare_tab:

    st.markdown(
        '<div class="section-title">'
        'Compare Texas Counties'
        '</div>',
        unsafe_allow_html=True,
    )


    default_compare = [
        label
        for label in labels
        if "Harris County" in label
    ]


    compare_labels = st.multiselect(
        "Select up to four counties",
        labels,
        default=default_compare,
        max_selections=4,
    )


    comparison_rows = []


    for label in compare_labels:

        code = county_map[
            label
        ]


        c_claim = first_row(
            claims[
                (
                    claims["countyCode"]
                    == code
                )
                &
                (
                    claims["yearOfLoss"]
                    == selected_year
                )
            ]
        )


        c_noaa = first_row(
            noaa[
                (
                    noaa["countyCode"]
                    == code
                )
                &
                (
                    noaa["year"]
                    == selected_year
                )
            ]
        )


        c_nri = first_row(
            nri[
                nri["countyCode"]
                == code
            ]
        )


        c_pred = first_row(
            predictions[
                predictions["countyCode"]
                == code
            ]
        )


        comparison_rows.append(
            {
                "County":
                    label,

                "Claims":
                    safe_value(
                        c_claim,
                        "claim_count",
                    ),

                "Average Severity":
                    safe_value(
                        c_claim,
                        "average_claim_payment",
                    ),

                "Flood Events":
                    safe_value(
                        c_noaa,
                        "flood_event_count",
                    ),

                "Thunderstorms":
                    safe_value(
                        c_noaa,
                        "thunderstorm_count",
                    ),

                "NRI Flood Score":
                    safe_value(
                        c_nri,
                        "IFLD_RISKS",
                    ),

                "Model Severity Estimate":
                    (
                        safe_value(
                            c_pred,
                            "model_prediction",
                        )
                        if selected_year == 2024
                        else None
                    ),
            }
        )


    comparison_df = pd.DataFrame(
        comparison_rows
    )


    if not comparison_df.empty:

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True,
        )


        if (
            comparison_df["Claims"]
            .notna()
            .any()
        ):

            red_bar_chart(
                comparison_df,
                x="County",
                y="Claims",
                x_title=None,
                y_title="NFIP Claims",
            )


        st.download_button(
            "DOWNLOAD COMPARISON CSV",
            data=comparison_df.to_csv(
                index=False
            ),
            file_name=(
                f"county_comparison_"
                f"{selected_year}.csv"
            ),
            mime="text/csv",
        )


# ============================================================
# TAB 6 — AGENT V3
# ============================================================

with agent_tab:

    st.markdown(
        '<div class="section-title">'
        'Agent V3 — Evidence-Grounded Risk Intelligence'
        '</div>',
        unsafe_allow_html=True,
    )


    st.write(
        "Agent V3 translates validated NFIP, NOAA, "
        "machine-learning, SHAP and FEMA NRI evidence "
        "into a regional risk memo."
    )


    saved_agent_file = (
        AGENT_DIR
        / f"county_{county_code}_risk_memo_v3.txt"
    )


    if saved_agent_file.exists():

        memo = (
            saved_agent_file
            .read_text(
                encoding="utf-8"
            )
        )


        st.success(
            "Agent V3 evidence package available."
        )


        st.text_area(
            "Regional Risk Memo",
            memo,
            height=650,
        )


        st.download_button(
            "DOWNLOAD RISK MEMO",
            data=memo,
            file_name=(
                f"{county_code}_"
                f"risk_memo_v3.txt"
            ),
            mime="text/plain",
        )


    else:

        st.info(
            "The complete Agent V3 demonstration memo "
            "is currently available for Harris County."
        )


# ============================================================
# TAB 7 — DATA EXPLORER
# ============================================================

with data_tab:

    st.markdown(
        '<div class="section-title">'
        'Evidence Explorer'
        '</div>',
        unsafe_allow_html=True,
    )


    dataset_choice = st.selectbox(
        "Dataset",
        [
            "NFIP Claims",
            "NOAA Hazards",
            "FEMA NRI",
            "Temporal Predictions",
            "SHAP Importance",
        ],
    )


    if dataset_choice == "NFIP Claims":

        explorer = claims[
            claims["countyCode"]
            == county_code
        ].copy()


    elif dataset_choice == "NOAA Hazards":

        explorer = noaa[
            noaa["countyCode"]
            == county_code
        ].copy()


    elif dataset_choice == "FEMA NRI":

        explorer = nri[
            nri["countyCode"]
            == county_code
        ].copy()


    elif dataset_choice == "Temporal Predictions":

        explorer = predictions[
            predictions["countyCode"]
            == county_code
        ].copy()


    else:

        explorer = (
            shap_df
            .sort_values(
                "mean_abs_shap",
                ascending=False,
            )
            .copy()
        )


    st.dataframe(
        explorer,
        use_container_width=True,
        hide_index=True,
    )


    st.download_button(
        "DOWNLOAD CURRENT DATA",
        data=explorer.to_csv(
            index=False
        ),
        file_name=(
            f"{county_code}_"
            f"{dataset_choice.lower().replace(' ', '_')}.csv"
        ),
        mime="text/csv",
    )


# ============================================================
# FINAL SYSTEM STATUS
# ============================================================

st.markdown("---")


st.markdown(
    '<div class="section-title">'
    'Final System Status'
    '</div>',
    unsafe_allow_html=True,
)


left, right = st.columns(2)


with left:

    st.markdown(
        """
<div class="dark-card">

<h2>CORE SYSTEM COMPLETED</h2>

✓ Multi-Year NFIP Claims Pipeline<br><br>

✓ NOAA Climate & Hazard Integration<br><br>

✓ County-Year Modeling Architecture<br><br>

✓ Strict Temporal Validation Framework<br><br>

✓ XGBoost Severity Modeling<br><br>

✓ SHAP Explainability<br><br>

✓ Empirical Error Analysis<br><br>

✓ FEMA NRI Benchmarking<br><br>

✓ Evidence-Grounded Agent V3<br><br>

✓ Interactive Decision-Support Dashboard

</div>
""",
        unsafe_allow_html=True,
    )


with right:

    st.markdown(
        """
<div class="red-card">

<h2>FINAL SYSTEM HIGHLIGHTS</h2>

✓ 10,779 NFIP claims analyzed across 2020–2024<br><br>

✓ 13,681 NOAA county-level storm events integrated<br><br>

✓ 1,793 flood-related events analyzed<br><br>

✓ 1,504 flash-flood events incorporated<br><br>

✓ 409 NFIP county-year observations modeled<br><br>

✓ 97.07% NFIP–NOAA county-year match rate<br><br>

✓ 2020–2023 training with held-out 2024 evaluation<br><br>

✓ SHAP analysis performed on unseen 2024 data<br><br>

✓ FEMA NRI external benchmarking integrated<br><br>

✓ Agent V3 produces grounded regional risk intelligence

</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# METHODOLOGY
# ============================================================

st.markdown("---")


with st.expander(
    "METHODOLOGY NOTES & FUTURE EXTENSIONS"
):

    st.markdown(
        """
### Prototype Scope

The final prototype combines:

- Multi-year NFIP insurance outcomes
- NOAA storm and flood information
- Temporal machine learning
- SHAP explainability
- FEMA National Risk Index benchmarking
- Evidence-grounded agentic reporting


### Temporal Validation

**Training:** 2020–2023

**Held-Out Evaluation:** 2024

This design evaluates the system on a future period rather
than randomly mixing observations from the same year.


### Future Extensions

- Complete statewide NFIP policy exposure
- Exposure-normalized claim-frequency modeling
- Frequency × severity expected-loss modeling
- Census ACS socioeconomic integration
- Event-to-claim temporal matching
- Additional states and regions
- Advanced calibration and uncertainty modeling
"""
    )


# ============================================================
# PROJECT SUMMARY
# ============================================================

with st.expander(
    "PROJECT DATA SUMMARY"
):

    total_claims = (
        claims[
            "claim_count"
        ].sum()
    )

    claim_counties = (
        claims[
            "countyCode"
        ].nunique()
    )

    total_noaa_events = (
        noaa[
            "noaa_event_count"
        ].sum()
    )

    noaa_counties = (
        noaa[
            "countyCode"
        ].nunique()
    )


    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "NFIP Claims",
        integer(
            total_claims
        ),
    )

    c2.metric(
        "NFIP Counties",
        integer(
            claim_counties
        ),
    )

    c3.metric(
        "NOAA County Events",
        integer(
            total_noaa_events
        ),
    )

    c4.metric(
        "NOAA Counties",
        integer(
            noaa_counties
        ),
    )


    st.write(
        "**NFIP analysis period:** 2020–2024"
    )

    st.write(
        "**NOAA analysis period:** 2020–2024"
    )

    st.write(
        "**Model training period:** 2020–2023"
    )

    st.write(
        "**Held-out evaluation period:** 2024"
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")


st.markdown(
    """
<div style="
    text-align:center;
    padding:22px 0;
    color:#aaaaaa;
">

<b style="
    color:#ffffff;
    font-size:1.05rem;
">
Climate-Driven Flood Risk Intelligence
</b>

<br><br>

FEMA NFIP Redacted Claims v3 ·
NOAA Storm Events ·
FEMA National Risk Index

<br><br>

Final Data Science Project

</div>
""",
    unsafe_allow_html=True,
)