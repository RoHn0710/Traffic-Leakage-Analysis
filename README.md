# 🚦 Urban Traffic Congestion — Feature Leakage Analysis & Decision Support

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange) ![SHAP](https://img.shields.io/badge/XAI-SHAP-blueviolet) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white) ![Status](https://img.shields.io/badge/Live%20data-Collection%20in%20progress-yellow)

> **Research title:** An Explainability-Driven Feature Leakage Analysis for Urban Traffic Congestion Prediction and Decision Support

An explainability-driven machine learning project investigating whether high traffic congestion classification accuracy reflects meaningful predictive information or reliance on features that re-measure the target. The project combines controlled model comparisons, SHAP explanations, statistical analysis, calibration and an interpretable decision-support dashboard.

A separate live traffic collection extension gathers real-world traffic and weather observations from Chennai for future independent evaluation.

## 📑 Table of Contents

- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Experimental Results](#experimental-results)
- [Decision Support](#decision-support)
- [Live Traffic Collection](#live-traffic-collection)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation and Usage](#installation-and-usage)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

## Problem Statement

High classification accuracy does not necessarily indicate a reliable traffic prediction model. Traffic volume, speed and road capacity utilization may act as alternate measurements of congestion itself. When such variables are used to predict a composite congestion score, evaluation can overstate the model's ability to generalize or operate without direct traffic-state measurements.

This project investigates that problem through a controlled comparison of two XGBoost models, supported by feature decomposition, SHAP analysis and multiple validation strategies.

## Objectives

- Identify potential feature leakage in urban traffic congestion classification.
- Quantify model dependence on traffic-state proxies.
- Investigate hidden proxies within the context-only feature set.
- Evaluate model performance across random, temporal and road-grouped splits.
- Assess probability calibration and extract interpretable decision rules.
- Collect live traffic observations for a separate real-world evaluation.

## Dataset

The original research uses the publicly available Bangalore Traffic Dataset from Kaggle.

| Attribute | Description |
|---|---|
| Records | 8,936 |
| Areas | 8 |
| Roads | 16 |
| Input features | 13 |
| Task | Multi-class congestion severity classification |
| Train/test split | 80:20 stratified |
| Training / test records | 7,148 / 1,788 |

| Congestion class | Dataset share |
|---|---:|
| Mild | 8.5% |
| Moderate | 20.6% |
| Severe | 18.6% |
| Critical | 52.3% |

The class imbalance makes a majority-class baseline essential when interpreting accuracy.

## Methodology

```mermaid
flowchart TD
    D[Bangalore traffic dataset] --> P[Data preprocessing and feature classification]
    P --> A[Model A: all 13 features]
    P --> B[Model B: 8 context features]
    A --> S[SHAP and feature decomposition]
    B --> S
    S --> H[Hidden proxy check]
    H --> V[Cross-validation, temporal and grouped splits]
    V --> C[Calibration analysis]
    C --> X[Class-balanced XGBoost]
    X --> T[Surrogate decision tree]
    X --> U[Streamlit dashboard]
    T --> U
    P --> L[Derived-cause leakage demonstration]
```

### Feature classification

| State-proxy features | Context features |
|---|---|
| Traffic Volume | Incident Reports |
| Average Speed | Public Transport Usage |
| Travel Time Index | Traffic Signal Compliance |
| Road Capacity Utilization | Parking Usage |
| Environmental Impact | Pedestrian and Cyclist Count |
| — | Weather |
| — | Roadwork |
| — | Area |

Model A and Model B use the same XGBoost settings and evaluation split, with the feature set as the main experimental difference. Context-only does not imply leakage-free: the hidden proxy check investigates this explicitly.

## Experimental Results

### Original Bangalore experiment

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority-class baseline | 52.29% | 0.1717 |
| Model A — all features | **89.71%** | 0.8649 |
| Model B — context-only | 65.38% | 0.5645 |
| Traffic Volume alone | 89.09% | 0.8598 |
| Five noise features | 46.48% | 0.2200 |

**Removing the five state proxies reduces accuracy by 24.3 percentage points.** This demonstrates substantial dependence on traffic-state measurements, rather than establishing independent future forecasting ability.

### Validation

| Evaluation | Model A | Model B | Accuracy gap |
|---|---:|---:|---:|
| Stratified holdout | 89.71% | 65.38% | 24.3 pp |
| 5-fold cross-validation | 89.32 ± 0.69% | 64.98 ± 0.89% | 24.3 pp |
| Temporal split | — | — | 23.8 pp |
| Grouped-by-road CV | 88.50 ± 1.72% | 59.62 ± 2.67% | 28.9 pp |

### Explainability and hidden proxy analysis

- Traffic Volume is the dominant SHAP feature in Model A (mean absolute SHAP: 4.669).
- The five state proxies explain 91.6% of the variance in the original congestion score (R² = 0.9160).
- Environmental Impact is an exact linear copy of Traffic Volume in this dataset.
- Pedestrian and Cyclist Count, Model B's leading SHAP feature, behaves like a coarse proxy for Road Capacity Utilization: step-function η² = 0.846 versus linear R² = 0.754.
- Removing Pedestrian and Cyclist Count reduces Model B accuracy to 59.45%; removing Area reduces it to 58.33%.

SHAP supports the investigation of feature dependence but is not, by itself, proof of leakage.

### Derived-cause analysis

A synthetic cause label constructed from Incident Reports, Roadwork and Weather achieves 100% classification accuracy when its defining variables are also supplied as inputs. This is a deliberate demonstration of leakage by construction, not evidence of successful real-world cause prediction.

### Calibration

| Model | Critical-class ECE (lower is better) |
|---|---:|
| Model A | 0.0326 |
| Model B | 0.0786 |
| Class-balanced decision-support model | 0.0928 |
| Balanced model with isotonic recalibration | 0.1513 |

Isotonic recalibration was not adopted because it worsened Critical-class calibration.

## Decision Support

The original Streamlit dashboard combines a class-balanced XGBoost classifier with a depth-4 surrogate decision tree to provide interpretable congestion severity estimates.

| Metric | Result |
|---|---:|
| Class-balanced XGBoost accuracy | 62.86% |
| Surrogate tree accuracy | 68.06% |
| Surrogate fidelity to XGBoost | 76.79% |
| Cross-validated surrogate fidelity | 73.89 ± 1.11% |

The dashboard provides congestion severity estimates, class probabilities and readable decision rules. Pedestrian and Cyclist Count is filled using per-area averages. The system is intended for research and advisory decision support, not autonomous traffic control.

## Live Traffic Collection

**Status: Initial live collection successful; longitudinal data collection and validation are ongoing.**

This extension is separate from the completed Bangalore research and is not included in the original paper's reported results.

| Source | Data collected |
|---|---|
| [TomTom Flow API](https://developer.tomtom.com/) | Current and free-flow speeds, travel times, confidence, road closures |
| TomTom Incident API | Area-level incident counts, roadworks and jam information |
| [Open-Meteo](https://open-meteo.com/) | Temperature, precipitation, weather condition, wind and visibility |
| SQLite | Timestamped persistent storage and tracked API usage |

### Coverage

Chennai is the default city, with 16 configured road points across eight areas: T. Nagar, Adyar, Velachery, Anna Nagar, OMR, Guindy, Mylapore and Egmore. Bangalore is also supported as an alternative collection configuration.

```mermaid
flowchart LR
    A[TomTom Flow] --> C[Python collector]
    B[TomTom Incidents] --> C
    W[Open-Meteo] --> C
    C --> D[(SQLite)]
    D --> E[CSV export]
    E --> F[Independent live-data analysis]
```

The current configuration uses a budget-aware interval of approximately 39 minutes, yielding about 37 cycles and 591 flow observations per day under uninterrupted operation. A 60-day run could yield approximately 35,475 flow observations. Actual coverage depends on uptime, API availability and quotas.

The live pipeline uses a speed-derived congestion label. Speed-related features therefore serve as a deliberate leakage-by-construction comparison. The context model must be assessed against a majority baseline and appropriate temporal and grouped validation. The live dataset cannot directly replace the Bangalore dataset because several original features are unavailable from the APIs.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | XGBoost, scikit-learn |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| API integration | Requests, TomTom, Open-Meteo |
| Storage | SQLite, CSV |
| Version control | Git, GitHub |

## Project Structure

Key files and directories (generated artifacts and some supporting scripts omitted):

```text
Traffic-Leakage-Analysis/
├── Banglore_traffic_Dataset.csv
├── common.py
├── audit_pipeline.py
├── feature_decomposition.py
├── robustness_check.py
├── baseline_comparison.py
├── kfold_validation.py
├── temporal_and_group_validation.py
├── calibration_analysis.py
├── direct_tree_comparison.py
├── kfold_decision_support.py
├── decision_support.py
├── dashboard.py
├── run_all.py
├── live_audit.py
├── run_live.py
├── requirements.txt
├── models/
├── outputs/
└── traffic_collector/
    ├── collector.py
    ├── config.py
    ├── providers.py
    ├── storage.py
    ├── export.py
    ├── test_collector.py
    ├── requirements.txt
    └── data/
        ├── collector.log
        ├── pilot_chennai.db
        └── traffic_live_chennai.db
```

## Installation and Usage

### 1. Set up the environment

From the repository root, using Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r traffic_collector/requirements.txt
```

### 2. Reproduce the original research

```powershell
python run_all.py
```

### 3. Launch the decision-support dashboard

```powershell
streamlit run dashboard.py
```

### 4. Configure live collection

Obtain a TomTom API key and set it privately in your terminal:

```powershell
$env:TOMTOM_API_KEY = "YOUR_API_KEY"
$env:TRAFFIC_CITY = "chennai"
cd traffic_collector
```

Review the collection plan and verify road matching before starting:

```powershell
python collector.py --plan
python collector.py --verify
```

Run a pilot collection into a separate database:

```powershell
python collector.py --once --db data/pilot_chennai.db
```

Start continuous collection:

```powershell
python collector.py
```

The process must remain running and connected to the internet. Stop it gracefully with `Ctrl+C`. Restart it after a shutdown to resume collection into the same database. Avoid running multiple collectors simultaneously.

### 5. Monitor collection

From a second terminal with the environment activated and the city configured, inside `traffic_collector/`:

```powershell
python collector.py --status
```

For offline testing, use a separate mock database:

```powershell
python collector.py --mock --once --db data/mock_chennai.db
```

### 6. Analyze collected data

After collecting sufficient representative observations, return to the repository root and run:

```powershell
python run_live.py
```

This checks collection status, exports the Chennai CSV and runs the independent live analysis. It does not start collection. The original Bangalore pipeline remains separate.

### Data and credential safety

Never commit API keys, private configuration or unrestricted live API data. Keep local databases and logs out of Git unless redistribution is explicitly permitted. Verify provider quotas, attribution, storage and redistribution terms before long-term collection or publication. The collector's tracked usage may not include verification calls or requests made outside the collector.

## Limitations

- The original study uses one public dataset with evidence suggesting possible synthetic construction.
- Proxy/context feature classification involves domain judgment; hidden proxies may remain.
- Context-only accuracy is modest, and no hyperparameter search was performed.
- Dashboard estimates rely partly on area-average inputs.
- Live road matching, missing-data handling and long-term reliability require further validation.
- Live congestion labels are speed-derived rather than independent ground-truth measurements.

## Roadmap

- [x] Bangalore feature leakage analysis and SHAP diagnostics
- [x] Feature decomposition and hidden proxy check
- [x] Cross-validation, temporal and grouped evaluation
- [x] Calibration and surrogate decision tree
- [x] Original Streamlit dashboard
- [x] Live API collector and initial SQLite collection
- [ ] Validate road geometry, API permissions and collection quality
- [ ] Establish reliable long-term collection and backups
- [ ] Evaluate the independent Chennai dataset
- [ ] Explore live-model calibration, explainability and dashboard integration

---

**Research focus:** Trustworthy Machine Learning · Explainable AI · Feature Leakage · Data Science · Intelligent Transportation Systems

*Developed as an undergraduate research and major project. The live-data extension is ongoing; no live-model performance claims are made here.*
