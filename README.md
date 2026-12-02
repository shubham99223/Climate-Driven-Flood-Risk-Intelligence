# Climate-Driven Flood Risk Intelligence

> **A multi-source flood insurance risk intelligence platform combining FEMA NFIP claims, NOAA storm events, machine learning, SHAP explainability, FEMA National Risk Index benchmarking, an evidence-grounded AI agent, and an interactive Streamlit dashboard.**

---

## Overview

Climate-Driven Flood Risk Intelligence is an end-to-end data science and machine learning project designed to analyze regional flood insurance losses across **Texas counties**.

The system integrates multi-year insurance loss data with climate and hazard information to study how observed flood losses relate to regional weather activity and FEMA's broader risk assessments.

The final prototype combines:

- FEMA NFIP insurance claims
- NOAA Storm Events
- FEMA National Risk Index
- Multi-year county-level feature engineering
- XGBoost severity modeling
- Strict temporal validation
- SHAP explainability
- Empirical prediction-error analysis
- Regional risk benchmarking
- Evidence-grounded Agent V3
- Interactive Streamlit decision-support dashboard

The project covers the period **2020–2024**, with the final machine-learning experiment trained on **2020–2023** and evaluated on the completely held-out **2024** period.

---

# Project Architecture

```text
FEMA NFIP Claims
        │
        ▼
Multi-Year Claims Pipeline
        │
        ├──────────────┐
        │              │
        ▼              ▼
 NOAA Storm       FEMA National
 Events            Risk Index
        │              │
        ▼              │
County-Year Hazard     │
Feature Engineering    │
        │              │
        └──────┬───────┘
               │
               ▼
       County-Year Dataset
               │
               ▼
      Temporal ML Pipeline
       Train: 2020–2023
        Test: 2024
               │
               ▼
       XGBoost Severity
            Model
               │
        ┌──────┴──────┐
        ▼             ▼
      SHAP       Error Analysis
        │             │
        └──────┬──────┘
               │
               ▼
          Agent V3
               │
               ▼
 Interactive Streamlit
       Risk Dashboard
```

---

# Data Sources

## FEMA NFIP Redacted Claims v3

NFIP claims are used to measure observed flood insurance loss activity.

The multi-year Texas pipeline contains:

- **10,779 claims**
- **8,934 claims with known payment information**
- **145 unique Texas counties**
- **409 county-year observations**
- **$285.59M+ in observed claim payments**
- Analysis period: **2020–2024**

### Claims by Year

| Year | Claims | Payment-Known Claims | Observed Payments |
|---|---:|---:|---:|
| 2020 | 2,280 | 1,875 | $44.29M |
| 2021 | 2,527 | 1,923 | $45.95M |
| 2022 | 688 | 513 | $18.01M |
| 2023 | 565 | 453 | $14.75M |
| 2024 | 4,719 | 4,170 | $162.59M |

---

## NOAA Storm Events

NOAA Storm Events data provides county-level climate and hazard context.

The final NOAA pipeline contains:

- **13,681 Texas county-level storm events**
- **1,793 flood-related events**
- **1,504 flash floods**
- **4,643 thunderstorm events**
- **568 tornado events**
- **253 Texas counties represented**
- **1,191 county-year observations**
- **$5.04B+ NOAA-reported property damage**

### NOAA Events by Year

| Year | County Events | Flood Events | Flash Floods | Thunderstorms | Tornadoes |
|---|---:|---:|---:|---:|---:|
| 2020 | 2,274 | 230 | 152 | 880 | 92 |
| 2021 | 2,545 | 503 | 405 | 681 | 103 |
| 2022 | 1,947 | 214 | 179 | 813 | 142 |
| 2023 | 3,573 | 267 | 229 | 1,281 | 82 |
| 2024 | 3,342 | 579 | 539 | 988 | 149 |

---

## FEMA National Risk Index

FEMA's National Risk Index is used as an external regional risk benchmark.

The analysis compares observed NFIP outcomes with FEMA's Inland Flood Risk Index.

### Benchmark Results

| Comparison | Pearson | Spearman |
|---|---:|---:|
| Claim Count vs Overall NRI | 0.2428 | 0.3963 |
| Claim Count vs Inland Flood NRI | 0.2581 | 0.3448 |
| Claim Severity vs Overall NRI | -0.1194 | -0.0609 |
| Claim Severity vs Inland Flood NRI | -0.0630 | 0.0239 |

The top-decile overlap between observed claim activity and FEMA Inland Flood Risk was **20%**.

This suggests that FEMA's broader risk benchmark and observed NFIP insurance outcomes capture related but different dimensions of regional flood risk.

---

# Multi-Year Modeling Dataset

NFIP claims and NOAA hazard features are joined using:

```text
countyCode + year
```

Final integration results:

- **409 NFIP county-year observations**
- **397 matched to NOAA**
- **97.07% NOAA match rate**
- **145 unique NFIP counties**
- **10,779 total claims**

For the held-out 2024 period:

- **93 NFIP county observations**
- **92 matched to NOAA**
- **98.92% NOAA coverage**

No duplicate county-year observations were detected.

---

# Temporal Validation

One of the most important design decisions in the final system is the use of **strict temporal validation**.

Instead of randomly mixing observations from the same period between training and testing, the final experiment uses:

```text
Training:
2020
2021
2022
2023

Held-Out Evaluation:
2024
```

This ensures that the final model is evaluated against a future period that was not used during model fitting.

### Temporal Split

| Dataset | County-Years | Claims |
|---|---:|---:|
| Training: 2020–2023 | 316 | 6,060 |
| Test: 2024 | 93 | 4,719 |

A temporal leakage validation check is included in the pipeline.

---

# Severity Modeling

The final predictive task estimates county-level average claim severity.

The final model uses:

- XGBoost
- Log-transformed severity target
- Multi-year NOAA hazard features
- County information
- Strict temporal evaluation

Same-year claim outcomes that could leak target information are excluded from the predictors.

---

## Final Temporal Evaluation

### Historical Median Baseline

- MAE: **$31,190.32**
- RMSE: **$67,629.59**
- R²: **-0.1584**

### Temporal NOAA Log-XGBoost

- MAE: **$32,673.72**
- RMSE: **$65,970.59**
- R²: **-0.1023**

The temporal XGBoost model reduced RMSE relative to the historical-median baseline while demonstrating the difficulty of generalizing county-level flood severity into the unusually high-loss 2024 period.

The final system therefore treats the model as an **analytical risk signal rather than a precise deterministic forecast**.

---

# SHAP Explainability

SHAP is used to explain the final temporal model.

Importantly, the final SHAP analysis is performed using the **held-out 2024 evaluation data**.

### Top Global Drivers

| Rank | Feature | Mean \|SHAP\| |
|---:|---|---:|
| 1 | NOAA Property Damage | 0.6232 |
| 2 | Flash Flood Count | 0.5046 |
| 3 | Flood Event Count | 0.3714 |
| 4 | Thunderstorm Count | 0.3692 |
| 5 | NOAA Event Count | 0.3477 |
| 6 | Hail Count | 0.3172 |
| 7 | Tornado Count | 0.2744 |

The final model therefore identifies substantial predictive signal from county-level hazard activity.

SHAP values are interpreted as **predictive associations rather than causal effects**.

---

# Empirical Error Analysis

The final system also quantifies the error distribution across the held-out 2024 counties.

| Metric | Error |
|---|---:|
| Median Absolute Error | $19,848.54 |
| 75th Percentile | $40,821.56 |
| 90th Percentile | $70,380.45 |
| 95th Percentile | $77,824.45 |

These values describe empirical model errors on the held-out evaluation period and are not treated as formal confidence intervals.

---

# Agent V3

Agent V3 acts as the final **evidence translation layer**.

It combines:

1. Observed NFIP insurance outcomes
2. NOAA hazard information
3. Out-of-time severity prediction
4. SHAP explainability
5. Empirical model-error context
6. FEMA National Risk Index benchmarking

The agent produces a regional flood-risk memo grounded in outputs generated by the analytical pipeline.

It does not replace the underlying statistical models or source datasets.

---

## Harris County Case Study

The final Agent V3 demonstration uses:

**Harris County, Texas — FIPS 48201**

### 2024 Observed NFIP Outcomes

- Claims: **1,745**
- Payment-known claims: **1,507**
- Observed payments: **$54.19M**
- Average claim payment: **$35,960.99**

### NOAA Hazard Context

- NOAA events: **79**
- Flood events: **6**
- Flash floods: **4**
- Thunderstorms: **36**
- Hail events: **28**
- Tornadoes: **5**
- NOAA property damage: **$73.10M**

### FEMA NRI

- Overall NRI score: **99.94**
- Overall rating: **Very High**
- Inland Flood Risk score: **99.97**
- Inland Flood Risk rating: **Very High**
- Observed claim rank: **1**
- Inland Flood NRI rank: **1**

---

# Interactive Dashboard

The project includes a Streamlit decision-support dashboard.

The interface uses a **black, red and white visual theme** and supports interactive exploration of Texas counties.

### Dashboard Features

- Texas county selector
- Analysis-year selector
- Executive risk snapshot
- NFIP claims history
- NOAA hazard history
- Observed vs model-estimated severity
- Temporal model metrics
- Prediction-error context
- SHAP explainability
- FEMA NRI benchmarking
- Multi-county comparison
- Agent V3 memo
- Evidence explorer
- CSV downloads

---

# Dashboard Sections

## Overview

Provides a county-level snapshot of:

- NFIP claims
- Observed payments
- Average severity
- FEMA inland-flood risk
- NOAA hazard activity
- 2024 temporal model estimate

## Historical Trends

Interactive multi-year analysis of:

- NFIP claim counts
- Claim payments
- Flood events
- Flash floods
- Thunderstorms
- Tornadoes
- Hail

## Model & SHAP

Provides:

- Temporal model metrics
- County prediction comparison
- Prediction-error percentile
- Global SHAP drivers
- Held-out error distribution

## FEMA Benchmark

Compares observed NFIP outcomes with FEMA's National Risk Index.

## Compare Counties

Allows users to compare up to four Texas counties using:

- Claims
- Average severity
- Flood events
- Thunderstorms
- FEMA NRI score
- Model severity estimate

## Agent V3

Displays and downloads evidence-grounded regional risk memos.

## Data Explorer

Provides access to the underlying:

- NFIP data
- NOAA data
- FEMA NRI data
- Temporal predictions
- SHAP importance

---

# Project Structure

```text
climate-flood-risk/
│
├── app.py
│
├── README.md
│
├── requirements.txt
│
├── data/
│   ├── external/
│   │   ├── noaa/
│   │   └── NRI_Table_Counties/
│   │
│   ├── raw/
│   │   └── multiyear_claims/
│   │
│   ├── processed/
│   │   ├── nfip_claims_county_year_tx_2020_2024.parquet
│   │   └── noaa_tx_2020_2024_county_year_features.parquet
│   │
│   └── modeling/
│       ├── tx_2020_2024_county_year_modeling.parquet
│       ├── tx_2020_2023_train.parquet
│       └── tx_2024_test.parquet
│
├── src/
│   ├── ingestion/
│   │   ├── nfip_claims.py
│   │   ├── nfip_policies.py
│   │   ├── tx_multiyear_claims.py
│   │   └── census_acs.py
│   │
│   ├── processing/
│   │   ├── aggregate_claims.py
│   │   ├── calculate_policy_exposure.py
│   │   └── build_tx2024_full_exposure.py
│   │
│   ├── features/
│   │   ├── build_noaa_features.py
│   │   ├── build_noaa_multiyear_features.py
│   │   ├── build_multiyear_modeling_table.py
│   │   └── build_severity_noaa_dataset.py
│   │
│   ├── models/
│   │   ├── train_severity_model.py
│   │   ├── train_severity_log_model.py
│   │   ├── train_severity_noaa_model.py
│   │   └── train_temporal_severity_model.py
│   │
│   ├── evaluation/
│   │   ├── nri_comparison.py
│   │   ├── shap_severity.py
│   │   ├── shap_severity_noaa.py
│   │   └── final_temporal_explainability.py
│   │
│   ├── agent/
│   │   ├── risk_memo_agent_v1.py
│   │   ├── risk_memo_agent_v2.py
│   │   └── risk_memo_agent_v3.py
│   │
│   └── analysis/
│       └── checkpoint2_summary.py
│
└── outputs/
    ├── checkpoint2/
    └── final/
        ├── models/
        ├── temporal_severity/
        ├── explainability/
        └── agent_v3/
```

---

# Installation

The project was developed using Python 3.11.

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Run the Dashboard

Activate the environment:

```bash
source venv/bin/activate
```

Launch Streamlit:

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

The default demonstration region is **Harris County, Texas**.

---

# Reproduce the Final Pipeline

## 1. Multi-Year NFIP Claims

```bash
python src/ingestion/tx_multiyear_claims.py
```

## 2. Multi-Year NOAA Features

```bash
python src/features/build_noaa_multiyear_features.py
```

## 3. Build County-Year Dataset

```bash
python src/features/build_multiyear_modeling_table.py
```

## 4. Train Temporal Severity Model

```bash
python src/models/train_temporal_severity_model.py
```

## 5. Final SHAP and Error Analysis

```bash
python src/evaluation/final_temporal_explainability.py
```

## 6. Generate Agent V3 Memo

```bash
python src/agent/risk_memo_agent_v3.py
```

## 7. Launch Dashboard

```bash
streamlit run app.py
```

---

# Key Technical Decisions

### Strict Temporal Validation

The final evaluation uses an unseen future year rather than relying only on a random holdout.

### Log-Target Severity Modeling

Flood insurance payments are strongly right-skewed, so the model predicts log-transformed severity before converting predictions back to dollars.

### Multi-Source Hazard Context

Insurance outcomes are enriched with NOAA county-level storm activity.

### Explainability

SHAP identifies the variables contributing most strongly to model predictions.

### External Benchmarking

FEMA NRI provides an independent regional risk benchmark.

### Evidence-Grounded Agent

Agent V3 summarizes existing analytical evidence rather than generating unsupported risk estimates.

---

# Prototype Scope and Future Extensions

The current prototype focuses on **claim severity and regional risk intelligence**.

The architecture supports future extensions including:

- Complete statewide NFIP policy exposure
- Exposure-normalized claim-frequency modeling
- Frequency × severity expected-loss modeling
- Census ACS socioeconomic features
- Event-to-claim temporal matching
- Additional U.S. states
- Model calibration
- Formal uncertainty estimation
- More advanced temporal forecasting

---

# Technology Stack

### Programming & Data

- Python
- Pandas
- NumPy
- PyArrow

### Machine Learning

- Scikit-learn
- XGBoost
- SHAP

### Visualization

- Streamlit
- Altair
- Matplotlib

### Data Sources

- FEMA NFIP Redacted Claims v3
- NOAA Storm Events
- FEMA National Risk Index

### Model Persistence

- Joblib

---

# Final System Summary

The final prototype demonstrates an end-to-end flood-risk intelligence workflow:

```text
Multi-Year Data
      ↓
Data Engineering
      ↓
Climate Integration
      ↓
Temporal Machine Learning
      ↓
Explainability
      ↓
External Risk Benchmarking
      ↓
Evidence-Grounded Agent
      ↓
Interactive Decision Support
```

Rather than treating machine learning as the entire solution, the project combines **observed insurance outcomes, environmental hazard information, rigorous temporal evaluation, explainability, external benchmarking, and agentic decision support** into one integrated analytical system.

---

## Data Sources

- FEMA National Flood Insurance Program — Redacted Claims v3
- NOAA Storm Events Database
- FEMA National Risk Index

---

## Project Scope

**Geography:** Texas, United States  
**Granularity:** County level  
**Analysis Period:** 2020–2024  
**Temporal Training Period:** 2020–2023  
**Held-Out Evaluation:** 2024  
**Primary Demonstration:** Harris County, Texas (FIPS 48201)

---

**Climate-Driven Flood Risk Intelligence**  
*Final Data Science Project*