<div align="center">

<img src="app/assets/hotel_mark.svg" alt="City Hotel H2 Logo" width="84" height="84" />

# City Hotel Booking Demand (H2)

**Zero-leakage ADR pricing, cancellation risk classification, and unsupervised guest segmentation — unified behind a 12-model registry, CLI, and 12-page interactive ML Studio.**

[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189AB4?style=flat-square)](https://xgboost.readthedocs.io/)
[![Optuna](https://img.shields.io/badge/Optuna-5.1.0%20TPE-2B5B84?style=flat-square)](https://optuna.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![React + D3](https://img.shields.io/badge/Bklit%20Charts-React%2019%20%2B%20D3-1F170E?style=flat-square&logo=react&logoColor=61DAFB)](app/frontend_src/package.json)
[![pytest](https://img.shields.io/badge/pytest-95%20Tests-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![Report](https://img.shields.io/badge/Technical%20Report-PDF%20%2F%20MD-A57A3F?style=flat-square)](docs/PROJECT_REPORT.md)

[Features](#-features) · [Architecture](#-architecture) · [Benchmarks](#-model-benchmarks) · [Tech Stack](#-tech-stack) · [Project Structure](#-project-structure) · [CLI & Studio](#-cli--ml-studio-reference) · [Getting Started](#-getting-started) · [Testing](#-testing--quality) · [Team](#-team--contributions)

</div>

---

## Overview

**City Hotel Booking Demand (H2)** is an end-to-end, reproducible, zero-leakage machine learning system built on the **City Hotel (`H2.csv`)** Property Management System (PMS) dataset (Lisbon, July 2015 – August 2017; `79,330` raw reservations, `31` verified source variables; `H1.csv` never merged).

Across **three analytical tracks** — **Average Daily Rate (ADR) regression**, **cancellation classification**, and **unsupervised guest segmentation** — the repository implements, audits, tunes, and benchmarks **12 registered model families** (`37` saved artifact bundles) behind a single `ModelSpec` plugin registry, a dual-mode CLI (`main.py`), and a **12-page interactive Streamlit ML Studio** powered by custom React 19 + D3 charts.

> **Academic Context:** Developed for **CSE382 — Introduction to Machine Learning** (Faculty of Engineering, Ain Shams University — ICHEP), submitted to **Dr. Mahmoud Khalil** and **Eng. Ahmed Nezar**. Full methodology and derivations are documented in [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) and [`docs/PROJECT_REPORT.pdf`](docs/PROJECT_REPORT.pdf).

---

## ✨ Features

### 🛡 Stateless Cleaning & Zero-Leakage Governance
- **Stateless Preprocessing (`src/data/data_cleaning.py`)**: Strips padded strings, normalizes `"NULL"`/`""` to `NaN`, removes **25,902 exact duplicate rows** (correcting raw cancellation inflation from `41.73%` to `30.10%–30.46%` and eliminating cross-split duplicate leakage), drops `Company` (`95.35%` missing), removes invalid zero-guest rows (`154`) and the single `ADR = €5,400` anomaly, and applies the documented 1-to-1 rename `Babies → HasBabies`.
- **Task-Specific Stratified Cohorts (`SEED = 42`)**:
  - **Regression (`data/preprocessed/`) & K-Means/Agglomerative**: Paying stays (`drop_zero_adr=True, keep_zero_nights=False`) → **52,318** rows (`36,622` train / `7,848` val / `7,848` test).
  - **Classification (`data/bayes/`)**: Zero outcome-conditioned filtering (`drop_zero_adr=False, keep_zero_nights=True`) → **53,271** rows (`37,289` train / `7,991` val / `7,991` test; exact `30.10%` cancellation parity across splits).
  - **GMM Clustering**: Retains complimentary stays (`drop_zero_adr=False, keep_zero_nights=False`) → **53,053** rows.
- **Strict Booking-Creation Leakage Guards (`src/data/schema.py`)**: Runtime assertions block direct outcomes (`ReservationStatus`, `ReservationStatusDate`, `IsCanceled`), post-booking operational mutations (`AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`), and indirect outcome proxies (`DepositType` in classification/clustering — `"Non Refund"` exhibits `99.8%` cancellation due to post-hoc fee semantics). Every imputer, scaler, encoder, PCA, and LDA step fits exclusively inside `sklearn.pipeline.Pipeline` objects on training folds.

### 📈 Task A — ADR Regression (`TARGET = "ADR"`, Paying Bookings `ADR > 0`)
- **5 Registered Model Families**: Linear Regression (OLS), ElasticNet (L1+L2), K-Nearest Neighbors (KNN), Random Forest Regressor, and **XGBoost Regressor (Deployed)**.
- **Systematic Optimization**: Exhaustive **480-combination** OLS feature strategy grid (variance decomposition explaining `96.7%` of Val RMSE variation), 90-grid ElasticNet with Gram precomputation, 15-candidate Manhattan distance-weighted KNN, 200-tree Random Forest (strictly withholding `DepositType`), and Stage 1 feature ablations + **50-trial Optuna TPE** XGBoost with native categorical splits (`28` compact features).
- **Deployed Performance (`regression/xgboost_reg/tuned`)**: Achieves **Test RMSE €13.17**, **MAE €7.16**, **MedAE €3.95**, and **R² 0.8918** — cutting Test RMSE by **−35.5%** vs. Tuned OLS (`€20.42`) and by **−58.5%** in the `Groups` segment (`€30.73 → €12.75`).

### 🎯 Task B — Cancellation Classification (`TARGET = "IsCanceled"`, `30.10%` Positive)
- **4 Registered Model Families**: Gaussian Naive Bayes, Decision Tree (CART), Multilayer Perceptron (MLP), and **XGBoost Classifier (Deployed)**.
- **Calibration & Threshold Engineering**: 5-fold Sigmoid probability calibration (`CalibratedClassifierCV`), validation-split F1 decision-threshold sweeps, cost-complexity tree pruning (`ccp_alpha`), and Stage 1 feature ablations proving pre-booking `Agent` (`min_freq=10` → `127` OHE features) lifts Val F1 by **+4.50% relative** before **50-trial Optuna TPE** optimization.
- **Deployed Performance (`classification/xgboost_clf/tuned`, `thr = 0.31`)**: Achieves **Test F1 0.5935**, **ROC-AUC 0.7771**, **PR-AUC 0.6208**, and **Brier 0.1648** — matching Tuned GNB's `1,823` caught holdout cancellations with **−930 fewer false alarms** (`34.3%` vs. `50.9%` FPR), plus a 6-tier operating threshold policy table for hospitality revenue teams.

### 🧩 Task C — Unsupervised Guest Segmentation & PCA/LDA Analysis
- **3 Clustering Families**: **K-Means Clustering (Deployed)**, Agglomerative Hierarchical Clustering (49-config Ward/linkage sweep + dendrogram), and Gaussian Mixture Model (952-config behavioral screen across 10 feature sets) — fitted strictly without `IsCanceled` or post-booking outcomes.
- **Actionable Guest Personas**: Tuned K-Means (`k = 4`, 7 PCs retaining `90.63%` variance; Silhouette `0.1929`, DBI `1.6391`) separates 4 balanced personas whose post-hoc cancellation rates span **14.8% to 43.2%** (2.9× spread). The 2-component spherical GMM on 7 non-price features (4 PCs, `97.09%` variance) achieves Silhouette `0.2301` and **5-seed Mean ARI 0.9981**.
- **Cross-Track Dimensionality Reduction**: Pipeline-internal **PCA (≥90% variance)** and **1D supervised LDA** empirically audited across regression, classification, and clustering (proving PCA degrades axis-aligned tree splits in regression, preserves `99.9%` of MLP Val F1 with `65%` fewer inputs, fixes GNB overconfidence, and improves every clustering metric).

### 🖥 12-Page Interactive Streamlit ML Studio & Unified CLI
- **Zero-Retraining Artifact Studio (`app/streamlit_app.py`)**: Styled in a *"Fluted Glass" Travertine & Smoked Bronze* theme with custom **Bklit UI** interactive charts (`React 19 + TypeScript + D3 + Tailwind CSS v4 + Motion`) loaded directly from serialized `.joblib` bundles.
- **Live Inference, What-If & Custom Training**: Single-booking predictor combining ADR, cancellation risk gauge, cluster persona, and interactive **What-If** feature sweeps; CSV/XLSX batch scoring and labeled evaluation with shift checks; background **Train Studio** persisting user-trained bundles to `artifacts/user/`; and a guided + scriptable CLI (`main.py`) with safe non-overwriting timestamped runs.

---

## 🏗 Architecture

```mermaid
flowchart LR
  Raw["Raw PMS Export<br/>data/H2.csv (79,330 × 31)"]
  Clean["Stateless Cleaning &<br/>Leakage Guards<br/>(src/data/)"]
  Splits["Stratified 70/15/15 Splits<br/>data/preprocessed/ (52,318)<br/>data/bayes/ (53,271)"]
  Reg["ModelSpec Registry<br/>12 Picklable Pipeline Families<br/>(src/registry/)"]
  Train["Training & Tuning Engine<br/>Grid · Random · Optuna TPE<br/>PCA / LDA · Threshold Sweep"]
  Store[("Artifact Store<br/>37 Bundles (.joblib + JSON)<br/>deployed.json · results.csv")]
  Studio["12-Page Streamlit ML Studio<br/>Bklit React 19 + D3 Charts<br/>(app/streamlit_app.py)"]
  CLI["Unified CLI & Menu<br/>train · tune · evaluate<br/>cluster · predict (main.py)"]

  Raw --> Clean --> Splits
  Splits --> Train
  Reg --> Train
  Train --> Store
  Store --> Studio
  Store --> CLI
  Reg -.-> Studio
  Reg -.-> CLI
```

> **Plugin-First & Zero-Leakage Contract:** Any regression, classification, or clustering model registered via `ModelSpec` (`docs/MODEL_CONTRACT.md`) with a top-level picklable `Pipeline` builder and declared `required_inputs` / `forbidden_inputs` automatically surfaces across **all 12 Streamlit views** and **every `main.py` subcommand** with zero UI edits and runtime leakage enforcement.

---

## 📊 Model Benchmarks

### Production-Deployed Winners (`artifacts/deployed.json`)

| Analytical Track | Target / Objective | Deployed Bundle | Validation Score | Holdout Test Score | Key Gain vs. Milestone 1 Baseline |
| --- | --- | --- | --- | --- | --- |
| **Task A: ADR Regression** | Paying `ADR` (€/night) | `regression/xgboost_reg/tuned` | RMSE **€12.84** · R² **0.8937** | RMSE **€13.17** · MAE **€7.16** · MedAE **€3.95** · R² **0.8918** | **−35.5%** Test RMSE vs. Tuned OLS (`€20.42`); **+0.1517** R² |
| **Task B: Cancellation Clf.** | Binary `IsCanceled` (`30.10%`) | `classification/xgboost_clf/tuned` | F1 **0.6103** · AUC **0.7845** (`thr=0.31`) | F1 **0.5935** · AUC **0.7771** · PR-AUC **0.6208** · Brier **0.1648** | **+15.1%** rel. Test F1 vs. Tuned GNB (`0.5155`); **−930** test false alarms |
| **Task C: Guest Segmentation** | Unsupervised booking cohorts | `clustering/kmeans/baseline_pca90` *(deployed)* · `tuned_pca90` *(best internal)* | Tuned (`k=4`, 7 PCs): Sil **0.1929** · DBI **1.6391** *(Baseline `k=3`: 0.1802 / 1.7631)* | Post-hoc cancel spread **14.8%–43.2%** (`k=4`) · **16.1%–40.0%** (`k=3`) | Full `52,318`-row fit; native `.predict()`; **+7.0%** Silhouette & **−7.0%** DBI (`k=4`) |

<details>
<summary><strong>Click to expand Task A — Full ADR Regression Benchmarks (13 Variants across 5 Families)</strong></summary>

| Model Family | Variant | Features / Space | CV RMSE | Val RMSE | Val R² | Test MAE | Test MedAE | Test RMSE | Test R² |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression (OLS)** | Baseline (`raw ADR, amf=50`) | Original (99) | €20.94 ± 0.34 | €20.83 | 0.7201 | €14.62 | €11.15 | €20.94 | 0.7269 |
| **Linear Regression (OLS)** | Variant Selected (`log1p, amf=10`, 480-grid) | Original (141) | €20.40 ± 0.32 | €20.23 | 0.7361 | €13.84 | €10.09 | €20.42 | 0.7401 |
| **ElasticNet (L1+L2)** | Baseline (`alpha=1e-3, l1=0.5`) | Original (141) | €21.00 ± 0.26 | €20.93 | 0.7175 | €14.48 | €10.74 | €21.13 | 0.7219 |
| **ElasticNet (L1+L2)** | Tuned (`alpha=2e-5, l1=0.05, amf=1`) | Original (260; 240 active) | €20.31 ± 0.27 | €20.16 | 0.7379 | €13.76 | €10.03 | €20.26 | 0.7442 |
| **KNN Regressor** | Baseline (`k=5, uniform, euclidean`) | Original (141) | €22.09 ± 0.37 | €21.73 | 0.6954 | €13.69 | €8.74 | €21.78 | 0.7044 |
| **KNN Regressor** | Tuned (`k=9, distance, manhattan`) | Original (141) | €20.54 ± 0.41 | €20.19 | 0.7370 | €12.10 | €7.19 | €20.20 | 0.7457 |
| **KNN Regressor** | Baseline + PCA (`90.12%` var) | PCA (23 PCs) | €25.22 ± 0.46 | €25.23 | 0.5895 | €16.42 | €10.77 | €25.31 | 0.6007 |
| **KNN Regressor** | Tuned + PCA (`90.12%` var) | PCA (23 PCs) | €23.08 ± 0.53 | €22.75 | 0.6662 | €14.08 | €8.71 | €23.09 | 0.6678 |
| **Random Forest** | Baseline (`100 trees`, no `DepositType`) | Original (96) | €16.00 ± 0.13* | €14.69 | 0.8608 | €8.10 | €4.22 | €15.02 | 0.8594 |
| **Random Forest** | Tuned (`200 trees, max_features=0.7`) | Original (96) | €15.64 ± 0.14* | €14.45 | 0.8654 | €8.01 | €4.24 | €14.75 | 0.8645 |
| **Random Forest** | Tuned + PCA (`90.27%` var) | PCA (23 PCs) | €20.60 ± 0.20* | €19.71 | 0.7495 | €12.49 | €7.93 | €20.09 | 0.7486 |
| **XGBoost Regressor** | Baseline (untuned defaults) | Original (127 OHE) | €15.63 ± 0.39 | €14.77 | 0.8594 | €9.36 | €6.24 | €14.87 | 0.8622 |
| **XGBoost Regressor** | **Optuna TPE Tuned (Deployed)** | **Native Cat (28)** | **€13.75 ± 0.40** | **€12.84** | **0.8937** | **€7.16** | **€3.95** | **€13.17** | **0.8918** |

*\*Random Forest CV uses 3 folds; all other regression models use 5-fold CV. Random Forest strictly withholds `DepositType` (16 source cols vs. 17 in OLS/ElasticNet/KNN/XGBoost).*

</details>

<details>
<summary><strong>Click to expand Task B — Full Cancellation Classification Benchmarks & Threshold Policy (4 Families)</strong></summary>

| Model Family | Variant | Space / Feats | Thr | Val F1 | Val AUC | Test Prec | Test Rec | Test F1 | Test AUC | Test PR-AUC | Test Brier |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gaussian NB** | Baseline (`vs=1e-9`) | Orig (43) | 0.50 | 0.5241 | 0.6754 | 0.3740 | 0.7929 | 0.5083 | 0.6613 | 0.4352 | 0.4194 |
| **Gaussian NB** | Tuned (`vs=1e-5`) | Orig (43) | 0.60 | 0.5326 | 0.6847 | 0.3905 | 0.7580 | 0.5155 | 0.6668 | 0.4520 | 0.3142 |
| **Gaussian NB** | Calibrated (5-fold Sigmoid) | Orig (43) | 0.30 | 0.5326 | 0.6852 | 0.3917 | 0.7509 | 0.5148 | 0.6670 | 0.4553 | 0.1961 |
| **Gaussian NB** | PCA (`90.80%`) / LDA (`1D`) | PCA (15) / LDA (1) | 0.50 | 0.4692 / 0.2571 | 0.6788 / 0.7123 | — | — | — | — | — | — |
| **Decision Tree** | Baseline (unconstrained Gini) | Orig (43) | 0.50 | 0.4740 | 0.6203 | 0.4520 | 0.4723 | 0.4620 | 0.6157 | 0.3834 | 0.3159 |
| **Decision Tree** | Tuned (`entropy, d=10, leaf=30, ccp=5e-4, bal.`) | Orig (43) | 0.50 | 0.5767 | 0.7399 | 0.4290 | 0.7834 | 0.5544 | 0.7194 | 0.5183 | 0.2104 |
| **MLP Neural Net** | Baseline (`(100,), relu`) | Orig (43) | 0.50 | 0.3639 | 0.7464 | 0.6399 | 0.2520 | 0.3616 | 0.7397 | 0.5758 | 0.1751 |
| **MLP Neural Net** | Tuned (`(128, 64, 32), tanh`) | Orig (43) | 0.25 | 0.5714 | 0.7481 | 0.4354 | **0.7888** | 0.5611 | 0.7419 | 0.5787 | 0.1751 |
| **MLP Neural Net** | Tuned + PCA (`90.80%`) / LDA (`1D`) | PCA (15) / LDA (1) | 0.30 / 0.25 | 0.5707 / 0.5520 | 0.7483 / 0.7123 | — | — | — | — | — | — |
| **XGBoost Classifier** | Baseline (13 cols, defaults) | Orig (43) | 0.50 | 0.3884 | 0.7603 | **0.6405** | 0.2711 | 0.3810 | 0.7464 | 0.5821 | 0.1735 |
| **XGBoost Classifier** | **Optuna TPE Tuned (13 + `Agent`, Deployed)** | **Orig (127)** | **0.31** | **0.6103** | **0.7845** | 0.4877 | 0.7580 | **0.5935** | **0.7771** | **0.6208** | **0.1648** |

**Holdout Test Confusion Highlights (`n = 7,991`: `5,586` Kept / `2,405` Canceled):**
- **`xgboost_clf/tuned` (`thr = 0.31`)**: `3,671` TN · `1,915` FP · `582` FN · `1,823` TP (`34.3%` FPR) — matches Tuned GNB's `1,823` caught cancellations with **930 fewer false alarms**.
- **Operating Thresholds (`xgboost_clf/tuned`, Validation)**: `0.20` (`85.9%` recall, overbooking buffer) · `0.31` (**`0.6103` F1**, balanced alert) · `0.45` (`74.3%` peak accuracy) · `0.65` (`83.9%` precision, `1.1%` FPR for automated reconfirmation triggers).

</details>

<details>
<summary><strong>Click to expand Task C — Clustering Benchmarks & Discovered Guest Personas (3 Families)</strong></summary>

| Algorithm / Variant | Rows (`n`) | Feature Space | `k` | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Min Cluster % | Live `.predict()`? |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **K-Means (`baseline_nopca`)** | 52,318 | Original (22 cols) | 3 | 0.1594 | 1.9100 | 10,035.76 | 22.21% | Yes |
| **K-Means (`baseline_pca90`, Deployed)** | 52,318 | PCA `90.63%` (7 PCs) | 3 | 0.1802 | 1.7631 | **11,518.79** | 22.20% | Yes |
| **K-Means (`tuned_pca90`, `k=2..8`)** | **52,318** | **PCA `90.63%` (7 PCs)** | **4** | **0.1929** | **1.6391** | 10,855.12 | **15.71%** | **Yes** |
| **Agglomerative (`baseline_nopca`)** | 6,000 | Original (21 cols) | 3 | 0.1449 | 2.0626 | 945.21 | 26.75% | No |
| **Agglomerative (`baseline_pca90`)** | 6,000 | PCA `90.51%` (7 PCs) | 3 | 0.1247 | 1.9050 | 939.39 | 17.78% | No |
| **Agglomerative (`tuned_pca90`, 49-grid)** | 6,000 | PCA `90.51%` (7 PCs) | 2 | **0.2261** *(5-seed mean 0.1748)* | 1.7547 | 1,043.59 | 17.78% | No |
| **GMM (`baseline`, full cov)** | 53,053 | 11 feats → 7 PCs (`90.46%`) | 3 | 0.1571* | 3.0065* | — | — | Yes (soft) |
| **GMM (`selected`, spherical cov)** | 53,053 | 7 non-price → 4 PCs (`97.09%`) | 2 | **0.2301*** *(Mean ARI 0.9981)* | **1.7273*** | — | 23.79% | Yes (soft) |

*\*GMM Silhouette (5,000-row sample, seed 42) and Davies-Bouldin are evaluated in the 21-column non-price feature space.*

**Tuned K-Means Personas (`k = 4`, 7 PCs — `IsCanceled` checked strictly post-hoc):**

| Cluster | Share (`n`) | Persona | Avg LeadTime | Avg Nights | Avg Guests | Avg ADR | Special Req. | Post-Hoc `IsCanceled` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cluster 0** | **30.7%** (16,041) | **Long-Lead · Low-Commitment Online TA** | **104.5 d** | **3.64** | 1.84 | €97.57 | 0.01 | **43.2%** *(highest)* |
| **Cluster 1** | **33.7%** (17,656) | **Mid-Lead · High-Engagement Couples** | 94.8 d | 3.62 | 1.97 | €107.57 | **1.42** | 24.6% |
| **Cluster 2** | **15.7%** (8,221) | **Premium-ADR · Family / Group Leisure** | 82.7 d | 3.27 | **3.18** | **€167.87** | 0.90 | 38.0% |
| **Cluster 3** | **19.9%** (10,400) | **Last-Minute · Short-Stay Business / Repeat** | **8.1 d** | **1.62** | 1.50 | €103.64 | 0.44 | **14.8%** *(lowest)* |

</details>

---

## 🛠 Tech Stack

| Layer | Technologies |
| --- | --- |
| **Language & Runtime** | Python 3.13+ (`SEED = 42` across all pipelines, splits, and searches) |
| **Machine Learning & HPO** | `scikit-learn` (`1.9.1`), `xgboost` (`3.4.1`), `optuna` (`5.1.0` TPE sampler) |
| **Data & Numerics** | `pandas` (`3.1.0`), `numpy` (`2.5.4`), `scipy` (`1.18.1`), `pyarrow` (`26.0.1`), `openpyxl` (`3.1.5`) |
| **Interactive ML Studio** | `streamlit` (`1.67.0`), custom **Bklit UI** bundle (`React 19`, `TypeScript`, `D3`, `Tailwind CSS 4`, `Motion`, `esbuild`) |
| **Static Diagnostics & EDA** | `matplotlib` (`3.11.2`), `seaborn` (`0.13.2`), `pillow` (`13.0.0`) |
| **Serialization & Config** | `joblib` (`1.6.0`), `PyYAML` (`6.0.4`), SHA-256 dataset fingerprinting |
| **Automated QA** | `pytest` (`7.4.2`) + Streamlit `AppTest` — **95 tests across 8 suites** |

---

## 📁 Project Structure

```text
City-Hotel-Booking-Demand/
├── app/                                      # 12-page Streamlit ML Studio
│   ├── streamlit_app.py                      # Multipage navigation & sidebar status entry point
│   ├── assets/                               # hotel_mark.svg, compiled bklit_bundle.js & bklit_bundle.css
│   ├── frontend_src/                         # React 19 + TypeScript + D3 + Tailwind v4 Bklit chart source
│   ├── components/                           # bklit_chart, booking_form, job_monitor, metric_tiles, model_card, param_editor, style, tokens, uploader
│   └── views/                                # 12 views: home, data_explorer, leakage_audit, model_catalog, compare, tuning_lab,
│                                             # predict, batch_evaluate, train_studio, clustering, pca_lda, artifacts
├── artifacts/                                # 37 serialized bundles (pipeline.joblib, model_card.json, predictions, extras)
│   ├── deployed.json                         # Production-deployed pointers per analytical track
│   ├── regression/                           # linear_regression, elastic_net, knn_reg, random_forest_reg, xgboost_reg
│   ├── classification/                       # gaussian_nb, decision_tree, mlp_clf, xgboost_clf
│   ├── clustering/                           # kmeans, agglomerative, gmm
│   └── user/                                 # User-trained bundles created from Train Studio or CLI --data
├── data/
│   ├── H2.csv                                # Raw City Hotel dataset (79,330 × 31; H1.csv never merged)
│   ├── preprocessed/                         # Task A / C stratified 70/15/15 splits (52,318 paying rows)
│   ├── bayes/                                # Task B stratified 70/15/15 splits (53,271 rows)
│   └── samples/                              # sample_bookings_labeled.csv & sample_bookings_unlabeled.csv
├── docs/
│   ├── PROJECT_REPORT.md                     # Complete whole-project technical report
│   ├── PROJECT_REPORT.pdf                    # Styled PDF report
│   ├── CLI_REFERENCE.md                      # Full unified CLI flags & examples
│   ├── MODEL_CONTRACT.md                     # ModelSpec plugin registration guide
│   ├── DEMO_SCRIPT.md                        # Live demonstration walkthrough
│   └── random_forest_regression.md           # Random Forest ADR experiment notes
├── outputs/
│   ├── eda/{figures,tables}/                 # Automated EDA plots & statistical audit tables
│   ├── experiments/results.csv               # Unified flat experiment log across all saved bundles
│   ├── regression/                           # linear_regression, elastic_net, xgboost_reg diagnostics & sweeps
│   ├── random_forest_regression/             # Random Forest validation/test parity & residual diagnostics
│   ├── classification/{mlp,xgboost_clf}/     # MLP ROC/confusion diagnostics & XGBoost Stage 1/2 logs
│   └── clustering/{figures,tables}/          # K-Means multi-k sweep, 2D PCA projections & Ward dendrograms
├── src/
│   ├── config.py                             # Central YAML config loader
│   ├── data/                                 # loader, data_cleaning, data_split, schema, validation
│   ├── eda/                                  # run_eda1.py automated EDA generator
│   ├── registry/                             # specs, registry, artifacts, model_card, experiments
│   ├── regression/                           # models.py + linear_regression/, elasticNet/, knn/, random_forest/, xgboost_reg/
│   ├── classification/                       # models.py + gaussian_nb_*, decision_tree_*, mlp*, xgboost_clf/
│   ├── clustering/                           # models.py + k_means/, agglomerative/, gmm/
│   ├── training/                             # Unified train/tune/evaluate service & background job runner
│   ├── tuning/                               # GridSearchCV, RandomizedSearchCV & Optuna TPE search engine
│   ├── evaluation/                           # Metrics, threshold sweeps, segment audits, Bklit chart factories
│   ├── inference/                            # Single-booking, cross-model, What-If & batch prediction utilities
│   └── cli/                                  # Interactive menu & safe run-directory management
├── tests/                                    # 8 pytest suites (95 automated tests)
├── config.yaml                               # Global seed, paths, cleaning flags, selection rules & sampling caps
├── main.py                                   # Unified CLI & GUI launcher
└── requirements.txt                          # Pinned Python dependencies
```

---

## 🗄 Data & Artifact Contracts

| Contract | Location | Purpose & Guarantees |
| --- | --- | --- |
| **Source Schema & Leakage Rules** | `src/data/schema.py` | Tracks all `31` verified `H2.csv` labels, 1-to-1 `Babies → HasBabies` rename, and per-task forbidden columns enforced at runtime |
| **Regression / Clustering Splits** | `data/preprocessed/` | Stateless `52,318`-row paying cohort (`ADR > 0`), stratified 70/15/15 on `IsCanceled` (`SEED = 42`) |
| **Classification Splits** | `data/bayes/` | Stateless `53,271`-row cohort retaining zero-ADR and zero-night bookings (`30.10%` exact cancel rate across all 3 splits) |
| **`ModelSpec` Registry** | `src/registry/registry.py` | Central catalog of all `12` model families (`ParamSpec`, search spaces, presets, leakage lists, picklable pipeline builders) |
| **`ArtifactBundle` Store** | `artifacts/<task>/<model>/<run>/` | Immutable directory containing `pipeline.joblib`, `model_card.json` (metrics, SHA-256 data hash, versions, git SHA), `cv_scores.json`, `predictions_{val,test}.csv`, and `extras/` |
| **Production Pointers** | `artifacts/deployed.json` | Active inference bundle IDs for `regression`, `classification`, and `clustering` loaded with zero startup retraining |
| **Experiment Ledger** | `outputs/experiments/results.csv` | Auto-synced flat tabular comparison across all saved official and user-trained bundles |

---

## ⚡ CLI & ML Studio Reference

The unified entry point `python main.py` provides both a **guided interactive menu** (with in-menu `h` help and equivalent command preview) and **direct scriptable subcommands**, while `python main.py gui` launches the **12-page Streamlit ML Studio**.

<details>
<summary><strong>Click to expand all 10 CLI commands & 12 Streamlit ML Studio views</strong></summary>

### Unified CLI Commands (`main.py`)
| Command | Description |
| --- | --- |
| `python main.py` / `menu` | Launch interactive guided menu (`Category → Model → Action → Options`) |
| `python main.py gui [--port 8501] [--headless]` | Launch the 12-page Streamlit ML Studio (`app/streamlit_app.py`) |
| `python main.py list-models [--task ...]` | List all 12 registered models, families, cost hints, and milestone origins |
| `python main.py analyze` | Run automated EDA (`src/eda/run_eda1.py`) → `outputs/eda/{figures,tables}/` |
| `python main.py build-artifacts [--fast] [--core-only] [--resume]` | Build official baseline, tuned, and PCA/LDA artifact bundles |
| `python main.py train --task ... --model ...` | Train a supervised model (`--mode`, `--feature-space`, `--pca`, `--data`, `--run-name`, plus model-specific flags like `--variants`, `--calibrate`, `--threshold`) |
| `python main.py tune --task ... --model ...` | Run CV hyperparameter search (`--method random\|grid\|optuna`, `--cv`, `--n-iter`, `--feature-space`) strictly on train/val |
| `python main.py evaluate --task ... --run-name ...` | Score a saved run (or `all`) on `val`, `test`, or an external CSV/XLSX without retraining |
| `python main.py cluster --algorithm ...` | Fit or sweep unsupervised clustering (`kmeans`, `agglomerative`, `gmm`) with optional `--pca` |
| `python main.py predict --task ...` | Run deployed inference pipelines on booking presets or custom CSV/XLSX files |

**Supported Model Aliases:** `ols` (`linear_regression`), `enet`/`elasticnet` (`elastic_net`), `knn` (`knn_reg`), `rf`/`random_forest` (`random_forest_reg`), `xgb`/`xgboost` (`xgboost_reg` / `xgboost_clf`), `naive_bayes` (`gaussian_nb`), `dt` (`decision_tree`), `mlp` (`mlp_clf`), `hierarchical` (`agglomerative`), `gaussian_mixture` (`gmm`).

### 12-Page Streamlit ML Studio (`app/streamlit_app.py`)
| Navigation Group | Views |
| --- | --- |
| **Overview & Data** | **Executive Overview** (`home.py`) · **Data Explorer & EDA** (`data_explorer.py`) · **Anti-Leakage Audit** (`leakage_audit.py`) |
| **Models & Comparisons** | **Model Catalog & Specs** (`model_catalog.py`) · **Compare Models** (`compare.py`) · **Tuning Lab** (`tuning_lab.py`) |
| **Predict, Test & Train** | **Predict Booking** (`predict.py` — ADR + Cancel Gauge + Cluster Persona + What-If sweep) · **Batch Predict & Evaluate** (`batch_evaluate.py`) · **Train Studio** (`train_studio.py` — custom CSV/XLSX + background jobs) |
| **Segmentation & Reduction** | **Guest Segmentation** (`clustering.py` — personas + Ward dendrogram) · **PCA & LDA Analysis** (`pca_lda.py`) |
| **System** | **Artifacts & Jobs** (`artifacts.py` — bundle inspector, deployment switching, ZIP export & job logs) |

</details>

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.13+** and `pip`
- *(Optional)* **Node.js 20+** only if modifying and rebuilding the pre-compiled Bklit chart assets under `app/frontend_src/`

### Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/SarahHaimy/City-Hotel-Booking-Demand.git
cd City-Hotel-Booking-Demand

# 2. Create & activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Build any missing official artifact bundles (idempotent with --resume)
python main.py build-artifacts --resume

# 5. Launch the 12-page interactive Streamlit ML Studio (http://localhost:8501)
python main.py gui
```

### Common CLI Workflows

```bash
# Inspect all 12 registered model families
python main.py list-models

# Run automated EDA and regenerate outputs/eda/
python main.py analyze

# Train & tune supervised models (auto-timestamped runs never overwrite existing artifacts)
python main.py train --task regression     --model xgboost --mode tuned_preset
python main.py tune  --task regression     --model xgboost --method optuna --n-iter 20
python main.py tune  --task classification --model xgboost --method optuna --n-iter 20

# Evaluate all saved bundles on the unseen holdout test split
python main.py evaluate --task regression     --model all --run-name all --split test
python main.py evaluate --task classification --model all --run-name all --split test

# Run unsupervised clustering sweeps & deployed live inference
python main.py cluster --algorithm kmeans --mode tune --pca 0.90 --run-name tuned_pca90
python main.py cluster --algorithm agglomerative --mode tune --pca 0.90
python main.py predict --task all
```

### Configuration (`config.yaml`)

| Key | Default | Purpose |
| --- | --- | --- |
| `seed` | `42` | Global RNG seed across splits, CV folds, Optuna trials, and clustering |
| `paths.raw_data` | `data/H2.csv` | Source City Hotel PMS dataset path |
| `splits.regression` / `splits.classification` | `data/preprocessed` / `data/bayes` | Task-specific stratified 70/15/15 split directories |
| `cleaning.<task>` | Per-task flags | Recorded in every `model_card.json` (`drop_zero_adr`, `drop_company`, `keep_zero_nights`) |
| `selection.<task>` | `RMSE` (val) · `F1` (val) · `silhouette` (train) | Model-selection criterion per track (holdout test never used for selection) |
| `jobs.*` | `max_parallel: 1`, `default_cv_folds: 5`, `default_n_iter: 20` | Defaults for background training/tuning jobs started from CLI or Train Studio |
| `sampling.*` | `agglomerative_rows: 6000`, `silhouette_rows: 10000`, `scatter_points: 8000` | Deterministic row caps for computationally heavy algorithms and chart rendering |

---

## 🧪 Testing & Quality

```bash
python -m pytest -v
```

### Automated Test Coverage (`tests/`, 8 Suites — 95 Tests)
- **Data & Splitting (`test_data_pipelines.py`, 21 tests)**: Deduplication, `"NULL"`/whitespace normalization, zero-guest & `€5,400` ADR filtering, `Babies → HasBabies`, non-mutation, stratified 70/15/15 parity, and real-data roundtrips.
- **Streamlit ML Studio (`test_app_pages.py`, 15 tests)**: Headless `AppTest` smoke rendering across all 12 views, sidebar job inspector dialog, Mode 2 holdout evaluation, and Compare Models basket workflow.
- **End-to-End Pipelines (`test_pipelines.py`, 14 tests)**: Registry completeness across all 3 tracks, XGBoost/ElasticNet/Decision Tree train+tune+Optuna+PCA/LDA/unseen-category checks, calibration, threshold flags, background job runner, and bundle ZIP export guards.
- **Run Directories & Safety (`test_run_dirs.py`, 12 tests)**: Sequential run directory creation, path-traversal rejection, named run persistence, and OLS Cartesian variant product verification.
- **Model & CLI Suites**: `test_mlp.py` (`11` tests — layer parsing, PCA/LDA pipelines, probabilities), `test_cli.py` (`9` tests — interactive menu, run-name validation, option conflict detection, aliases), `test_knn_reg.py` (`9` tests — parameter validation, pickling, PCA), and `test_agglomerative.py` (`4` tests — linkage mapping, transductive `.predict()` guard, CLI).

---

## 👥 Team & Contributions

| Student Name | Student ID | GitHub | Primary Contributions |
| --- | --- | --- | --- |
| **Mohab Mohamed** | `24P0290` | [@M0habb](https://github.com/M0habb) | Stateless data cleaning & stratified splitting (`src/data/`), K-Means & Agglomerative clustering (`src/clustering/`, with Sarah), unified CLI (`main.py`), 12-page Streamlit ML Studio (`app/`), `ModelSpec` registry, automated test suite, and final `audit` integration |
| **Giovanni Ayman** | `24P0226` | [@gioo007](https://github.com/gioo007) | Data loader & automated EDA (`src/eda/`), Linear Regression (baseline + 480-variant search, with Sama), ElasticNet (baseline + 90-grid), XGBoost Regressor & Classifier (Stage 1 ablations + 50-trial Optuna TPE), and Milestone 1/2 branch integration |
| **Sarah Haimy** | `24P0352` | [@SarahHaimy](https://github.com/SarahHaimy) | Repository initialization & modular architecture, feature engineering & audit pipelines, PCA integration, MLP Neural Network Classifier (`baseline`, `tuned`, `tuned_pca90`, `tuned_lda`, ROC & confusion diagnostics), KNN Regressor (`src/regression/knn/`), and K-Means & Agglomerative clustering (with Mohab) |
| **Sama Wael Elhady** | `24P0339` | [@samaelhady](https://github.com/samaelhady) | Linear Regression (with Giovanni) and Decision Tree Classifier (CART baseline & cost-complexity pruned tuning in `src/classification/`) |
| **Jana Hisham** | `24P0297` | [@jana-hisham](https://github.com/jana-hisham) | Classification cohort cleaning & splitting (`data/bayes/`), Gaussian Naive Bayes (feature pipeline, baseline, tuning, calibration, PCA/LDA, with Jana Khaled), Random Forest Regressor (with Jana Khaled), and Gaussian Mixture Model (GMM) behavioral clustering (with Jana Khaled) |
| **Jana Khaled** | `24P0295` | [@janakhaledd](https://github.com/janakhaledd) | Gaussian Naive Bayes (with Jana Hisham), Random Forest Regressor (`rf_baseline`, `rf_tuned`, `rf_tuned_pca90` with 3-fold CV & full test evaluation, with Jana Hisham), and Gaussian Mixture Model (GMM) behavioral clustering (with Jana Hisham) |

---

## 📚 Additional Documentation

- [Full Technical Report (Markdown)](docs/PROJECT_REPORT.md) · [Styled PDF Report](docs/PROJECT_REPORT.pdf)
- [Unified CLI Reference](docs/CLI_REFERENCE.md)
- [ModelSpec Integration Contract](docs/MODEL_CONTRACT.md)
- [Live Demonstration Script](docs/DEMO_SCRIPT.md)
- [Random Forest Regression Notes](docs/random_forest_regression.md)

### Dataset Citation
> Nuno António, Ana de Almeida, and Luís Nunes. *"Hotel booking demand datasets."* **Data in Brief**, Volume 22, 2019, pp. 41–49. https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
