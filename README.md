# City Hotel Booking Demand (H2): End-to-End Machine Learning System

An end-to-end, reproducible, zero-leakage machine learning system for the **City Hotel (`H2.csv`)** Property Management System (PMS) dataset (Lisbon, July 2015 – August 2017; `79,330` raw bookings, `31` source variables; `H1.csv` never merged). The repository spans **three core analytical tracks** — **ADR regression**, **cancellation classification**, and **unsupervised customer segmentation** — unified behind a central `ModelSpec` registry, a full CLI (`main.py`), and a 12-page interactive Streamlit ML Studio (`app/streamlit_app.py`).

- **Course:** CSE382 — Introduction to Machine Learning (Faculty of Engineering, Ain Shams University — ICHEP)
- **Submitted to:** Dr. Mahmoud Khalil · Eng. Ahmed Nezar
- **GitHub Repository:** https://github.com/SarahHaimy/City-Hotel-Booking-Demand
- **Submitted Commit SHA (`main`):** `646b6cf` *(Milestone 2 Final Submission)*
- **Full Technical Report:** [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) · [`docs/PROJECT_REPORT.pdf`](docs/PROJECT_REPORT.pdf)

---

## Team Members & Contributions

| Student Name | Student ID | GitHub Account | Primary Project Contributions |
|---|---|---|---|
| **Mohab Mohamed** | `24P0290` | `@M0habb` | Stateless data cleaning & stratified splitting (`src/data/`), K-Means (baseline + tuned multi-`k` sweep) & Agglomerative clustering (`src/clustering/`, with Sarah), unified CLI (`main.py`), 12-page Streamlit ML Studio (`app/`), `ModelSpec` registry, automated test suite, and `audit` integration |
| **Giovanni Ayman** | `24P0226` | `@gioo007` | Data loader & automated EDA (`src/eda/`), Linear Regression (baseline + 480-variant search, with Sama), ElasticNet (baseline + 90-grid), XGBoost Regressor & XGBoost Classifier (Stage 1 ablations + 50-trial Optuna TPE), and Milestone 1/2 branch integration |
| **Sarah Haimy** | `24P0352` | `@SarahHaimy` | Repository initialization & modular architecture, feature engineering & audit pipelines, PCA integration, MLP Neural Network Classifier (`baseline`, `tuned`, `tuned_pca90`, `tuned_lda`, ROC & confusion diagnostics), KNN Regressor (`src/regression/knn/`, baseline/tuned/PCA90), and K-Means & Agglomerative clustering (with Mohab) |
| **Sama Wael Elhady** | `24P0339` | `@samaelhady` | Linear Regression (with Giovanni) and Decision Tree Classifier (CART baseline & cost-complexity pruned tuning in `src/classification/`) |
| **Jana Hisham** | `24P0297` | `@jana-hisham` | Classification-specific cohort cleaning & splitting (`data/bayes/`), Gaussian Naive Bayes (feature pipeline, baseline, tuning, calibration, PCA/LDA, with Jana Khaled), Random Forest Regressor (with Jana Khaled), and Gaussian Mixture Model (GMM) behavioral clustering (with Jana Khaled) |
| **Jana Khaled** | `24P0295` | `@janakhaledd` | Gaussian Naive Bayes (with Jana Hisham), Random Forest Regressor (`rf_baseline`, `rf_tuned`, `rf_tuned_pca90` with 3-fold CV & full test evaluation, with Jana Hisham), and Gaussian Mixture Model (GMM) behavioral clustering (with Jana Hisham) |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.13+ (`SEED = 42` across all tracks) |
| Core ML & Optimization | `scikit-learn` (`1.9.1`), `xgboost` (`3.4.1`), `optuna` (`5.1.0`) |
| Data & Numerics | `pandas` (`3.1.0`), `numpy` (`2.5.4`), `scipy` (`1.18.1`) |
| Serialization & Config | `joblib` (`1.6.0`), `PyYAML` (`6.0.4`) |
| Interactive GUI & Charts | `streamlit` (`1.67.0`), `plotly` (`7.2.0`), `matplotlib` (`3.11.2`), `seaborn` (`0.13.2`) |
| Automated QA | `pytest` (`7.4.2`) — 95 tests across data, pipelines, CLI, KNN, MLP, Agglomerative, and all 12 GUI pages |
| Architecture Pattern | Picklable `Pipeline` / `ColumnTransformer` + central `ModelSpec` registry with zero leakage |

---

## Core Tracks & Architecture

### 1. Stateless Data Cleaning & Anti-Leakage Governance
- **Stateless Cleaning (`src/data/data_cleaning.py`):** Strips text whitespace, normalizes `"NULL"`/`""` to `NaN`, removes **25,902 exact duplicates** (dropping raw cancellation rate from `41.73%` to `30.1%–30.5%` and preventing train/test duplicate leakage), drops `Company` (`95.35%` missing), removes invalid zero-guest rows (`154`) and the single `ADR = €5,400` anomaly, and applies the documented 1-to-1 rename `Babies → HasBabies`.
- **Task-Specific Cohorts:**
  - **Regression (`data/preprocessed/`) & K-Means/Agglomerative:** `drop_zero_adr=True, keep_zero_nights=False` → **52,318** paying bookings (`36,622` train / `7,848` val / `7,848` test).
  - **Classification (`data/bayes/`):** `drop_zero_adr=False, keep_zero_nights=True` → **53,271** bookings (`37,289` train / `7,991` val / `7,991` test; exact `30.10%` cancel rate across splits), avoiding outcome-conditioned filtering.
- **Strict Booking-Creation Leakage Guards (`src/data/schema.py`):** Runtime assertions prohibit direct outcomes (`ReservationStatus`, `ReservationStatusDate`, `IsCanceled`), post-booking mutations (`AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`), and indirect outcome proxies (`DepositType` in classification/clustering — `"Non Refund"` has `>99%` cancellation due to post-hoc fee coding).

### 2. Task A — ADR Regression (`TARGET = "ADR"`, Paying Bookings `ADR > 0`)
*5 implemented model families: Linear Regression (OLS), ElasticNet (L1+L2), K-Nearest Neighbors (KNN), Random Forest Regressor, and XGBoost Regressor (Deployed).*

| Model Family | Variant | Features / Space | 5-Fold CV RMSE | Val RMSE | Val R² | Test MAE | Test MedAE | Test RMSE | Test R² |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Linear Regression (OLS)** | Baseline (`raw ADR, amf=50`) | Original (99) | €20.94 ± 0.34 | €20.83 | 0.7201 | €14.62 | €11.15 | €20.94 | 0.7269 |
| **Linear Regression (OLS)** | Variant Selected (`log1p, amf=10`, 480-grid) | Original (141) | €20.40 ± 0.32 | €20.23 | 0.7361 | €13.84 | €10.09 | €20.42 | 0.7401 |
| **ElasticNet (L1+L2)** | Baseline (`alpha=1e-3, l1=0.5`) | Original (141) | €21.00 ± 0.26 | €20.93 | 0.7175 | €14.48 | €10.74 | €21.13 | 0.7219 |
| **ElasticNet (L1+L2)** | Tuned (`alpha=2e-5, l1=0.05, amf=1`) | Original (260; 240 active) | €20.31 ± 0.27 | €20.16 | 0.7379 | €13.76 | €10.03 | €20.26 | 0.7442 |
| **KNN Regressor** | Baseline (`k=5, uniform, euclidean`) | Original (141) | €22.09 ± 0.37 | €21.73 | 0.6954 | €13.69 | €8.74 | €21.78 | 0.7044 |
| **KNN Regressor** | Tuned (`k=9, distance, manhattan`) | Original (141) | €20.54 ± 0.41 | €20.19 | 0.7370 | €12.10 | €7.19 | €20.20 | 0.7457 |
| **KNN Regressor** | Baseline + PCA (90.12% var) | PCA (23 PCs) | €25.22 ± 0.46 | €25.23 | 0.5895 | €16.42 | €10.77 | €25.31 | 0.6007 |
| **KNN Regressor** | Tuned + PCA (90.12% var) | PCA (23 PCs) | €23.08 ± 0.53 | €22.75 | 0.6662 | €14.08 | €8.71 | €23.09 | 0.6678 |
| **Random Forest** | Baseline (`100 trees`, no `DepositType`) | Original (96) | €16.00 ± 0.13* | €14.69 | 0.8608 | €8.10 | €4.22 | €15.02 | 0.8594 |
| **Random Forest** | Tuned (`200 trees, max_features=0.7`) | Original (96) | €15.64 ± 0.14* | €14.45 | 0.8654 | €8.01 | €4.24 | €14.75 | 0.8645 |
| **Random Forest** | Tuned + PCA (90.27% var) | PCA (23 PCs) | €20.60 ± 0.20* | €19.71 | 0.7495 | €12.49 | €7.93 | €20.09 | 0.7486 |
| **XGBoost Regressor** | Baseline (untuned defaults) | Original (127 OHE) | €15.63 ± 0.39 | €14.77 | 0.8594 | €9.36 | €6.24 | €14.87 | 0.8622 |
| **XGBoost Regressor** | **Optuna TPE Tuned (Deployed)** | **Native Cat (28)** | **€13.75 ± 0.40** | **€12.84** | **0.8937** | **€7.16** | **€3.95** | **€13.17** | **0.8918** |

*\*Random Forest CV uses 3 folds; all other regression models use 5-fold CV.*

### 3. Task B — Cancellation Classification (`TARGET = "IsCanceled"`, 30.10% Positive)
*4 implemented model families: Gaussian Naive Bayes, Decision Tree (CART), Multilayer Perceptron (MLP), and XGBoost Classifier (Deployed).*

| Model Family | Variant | Space / Feats | Thr | Val F1 | Val AUC | Test Prec | Test Rec | Test F1 | Test AUC | Test PR-AUC | Test Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gaussian NB** | Baseline (`vs=1e-9`) | Orig (43) | 0.50 | 0.5241 | 0.6754 | 0.3740 | 0.7929 | 0.5083 | 0.6613 | 0.4352 | 0.4194 |
| **Gaussian NB** | Tuned (`vs=1e-5`) | Orig (43) | 0.60 | 0.5326 | 0.6847 | 0.3905 | 0.7580 | 0.5155 | 0.6668 | 0.4520 | 0.3142 |
| **Gaussian NB** | Calibrated (5-fold Sigmoid) | Orig (43) | 0.30 | 0.5326 | 0.6852 | 0.3917 | 0.7509 | 0.5148 | 0.6670 | 0.4553 | 0.1961 |
| **Gaussian NB** | PCA (90.80% var) / LDA (1D) | PCA (15) / LDA (1) | 0.50 | 0.4692 / 0.2571 | 0.6788 / 0.7123 | — | — | — | — | — | — |
| **Decision Tree** | Baseline (unconstrained Gini) | Orig (43) | 0.50 | 0.4740 | 0.6203 | 0.4520 | 0.4723 | 0.4620 | 0.6157 | 0.3834 | 0.3159 |
| **Decision Tree** | Tuned (`entropy, d=10, leaf=30, ccp=5e-4, bal.`) | Orig (43) | 0.50 | 0.5767 | 0.7399 | 0.4290 | 0.7834 | 0.5544 | 0.7194 | 0.5183 | 0.2104 |
| **MLP Neural Net** | Baseline (`(100,), relu`) | Orig (43) | 0.50 | 0.3639 | 0.7464 | 0.6399 | 0.2520 | 0.3616 | 0.7397 | 0.5758 | 0.1751 |
| **MLP Neural Net** | Tuned (`(128, 64, 32), tanh`) | Orig (43) | 0.25 | 0.5714 | 0.7481 | 0.4354 | **0.7888** | 0.5611 | 0.7419 | 0.5787 | 0.1751 |
| **MLP Neural Net** | Tuned + PCA (90.80%) / LDA (1D) | PCA (15) / LDA (1) | 0.30 / 0.25 | 0.5707 / 0.5520 | 0.7483 / 0.7123 | — | — | — | — | — | — |
| **XGBoost Classifier** | Baseline (13 cols, defaults) | Orig (43) | 0.50 | 0.3884 | 0.7603 | **0.6405** | 0.2711 | 0.3810 | 0.7464 | 0.5821 | 0.1735 |
| **XGBoost Classifier** | **Optuna TPE Tuned (13 + `Agent`, Deployed)** | **Orig (127)** | **0.31** | **0.6103** | **0.7845** | 0.4877 | 0.7580 | **0.5935** | **0.7771** | **0.6208** | **0.1648** |

### 4. Task C — Unsupervised Guest Segmentation (Clustering)
*3 clustering algorithm families: K-Means Clustering (Deployed), Agglomerative Hierarchical Clustering, and Gaussian Mixture Model (GMM).*

| Algorithm / Variant | Rows (`n`) | Feature Space | `k` | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Inertia ↓ | Min Cluster % | Supports `.predict()`? |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **K-Means (`baseline_nopca`)** | 52,318 | Original (22 cols) | 3 | 0.1594 | 1.9100 | 10,035.76 | 239,173.72 | 22.21% | Yes |
| **K-Means (`baseline_pca90`, Deployed)** | 52,318 | PCA 90.63% (7 PCs) | 3 | 0.1802 | 1.7631 | 11,518.79 | 208,232.13 | 22.20% | Yes |
| **K-Means (`tuned_pca90`, `k=2..8` sweep)** | **52,318** | **PCA 90.63% (7 PCs)** | **4** | **0.1929** | **1.6391** | **10,855.12** | **184,856.53** | **15.71%** | **Yes** |
| **Agglomerative (`baseline_nopca`)** | 6,000 | Original (21 cols) | 3 | 0.1449 | 2.0626 | 945.21 | — | 26.75% | No |
| **Agglomerative (`baseline_pca90`)** | 6,000 | PCA 90.51% (7 PCs) | 3 | 0.1247 | 1.9050 | 939.39 | — | 17.78% | No |
| **Agglomerative (`tuned_pca90`, 49-grid)** | 6,000 | PCA 90.51% (7 PCs) | 2 | **0.2261** *(5-seed mean 0.1748)* | 1.7547 | 1,043.59 | — | 17.78% | No |
| **GMM (`baseline`, full cov)** | 53,053 | 11 feats → 7 PCs (90.46%) | 3 | 0.1571* | 3.0065* | — | — | — | Yes (soft) |
| **GMM (`selected`, spherical cov)** | 53,053 | 7 non-price → 4 PCs (97.09%) | 2 | **0.2301*** *(Mean ARI 0.9981)* | **1.7273*** | — | — | 23.79% | Yes (soft) |

*\*GMM Silhouette (5,000-row sample, seed 42) and Davies-Bouldin are evaluated in the 21-column non-price feature space.*

*Tuned K-Means (`k = 4`, 90% PCA) discovers four sharply separated personas (post-hoc cancellation rate spans **14.8% to 43.2%**, a 2.9× spread without ever seeing `IsCanceled` during fitting):*
- **Cluster 0 (30.7%)**: Long-Lead, Low-Commitment Online TA (`104.5`d lead, `3.64` nights, `€97.57` ADR, `0.01` special requests — **43.2% cancel rate**).
- **Cluster 1 (33.7%)**: Mid-Lead, High-Engagement Couples (`94.8`d lead, `3.62` nights, `€107.57` ADR, `1.42` special requests — **24.6% cancel rate**).
- **Cluster 2 (15.7%)**: Premium Family / Group Leisure (`82.7`d lead, `3.18` guests, `€167.87` ADR, `48%` with children — **38.0% cancel rate**).
- **Cluster 3 (19.9%)**: Last-Minute Short-Stay Business / Repeat (`8.1`d lead, `1.62` nights, `11%` repeat guests, `6%` parking — **14.8% cancel rate**).

---

## Project Structure

```text
City-Hotel-Booking-Demand/
├── app/                                      # 12-page Streamlit + Plotly/Bklit ML Studio
│   ├── streamlit_app.py                      # Main multipage entry point
│   ├── views/                                # Executive Overview, Data Explorer, Leakage Audit,
│   │                                         # Model Catalog, Compare, Tuning Lab, Predict,
│   │                                         # Batch Evaluate, Train Studio, Clustering, PCA/LDA, Artifacts
│   └── components/                           # Reusable UI cards, charts, forms, job monitor
├── artifacts/                                # Serialized pipelines, model cards & deployed.json
│   ├── deployed.json                         # Active production pointers per track
│   ├── regression/{linear_regression,elastic_net,random_forest_reg,xgboost_reg}/
│   ├── classification/{gaussian_nb,decision_tree,mlp_clf,xgboost_clf}/
│   ├── clustering/{kmeans,agglomerative}/
│   └── user/                                 # User-trained bundles persisted from Train Studio
├── data/
│   ├── H2.csv                                # Raw City Hotel dataset (79,330 × 31)
│   ├── preprocessed/                         # Regression 70/15/15 splits (52,318 paying rows)
│   ├── bayes/                                # Classification 70/15/15 splits (53,271 rows)
│   └── samples/                              # Sample labeled & unlabeled CSVs for GUI/CLI demos
├── docs/
│   ├── PROJECT_REPORT.md                     # Comprehensive whole-project technical report
│   ├── PROJECT_REPORT.pdf                    # Styled PDF whole-project report
│   ├── CLI_REFERENCE.md                      # Full unified CLI documentation
│   ├── MODEL_CONTRACT.md                     # ModelSpec plugin registration contract
│   ├── DEMO_SCRIPT.md                        # 10-minute live discussion walkthrough
│   └── random_forest_regression.md           # Random Forest ADR experiment notes
├── outputs/
│   ├── eda/{figures,tables}/                 # Automated EDA charts & statistical audit tables
│   ├── experiments/results.csv               # Unified flat experiment log across all saved bundles
│   ├── regression/{linear_regression,elastic_net,xgboost_reg}/
│   ├── random_forest_regression/             # Random Forest validation/test diagnostics
│   ├── classification/{mlp,xgboost_clf}/     # MLP diagnostics/plots & XGBoost Stage 1/2 logs
│   └── clustering/{figures,tables}/          # K-Means (baseline + tuned k-sweep) & Agglomerative outputs
├── src/
│   ├── data/                                 # loader, data_cleaning, data_split, schema, validation
│   ├── registry/                             # specs, registry, artifacts, model_card, experiments
│   ├── regression/                           # models, linear_regression/, elasticNet/, random_forest/, xgboost_reg/
│   ├── classification/                       # models, gaussian_nb_*, decision_tree_*, mlp*, xgboost_clf/
│   ├── clustering/                           # models, k_means/, agglomerative/
│   ├── training/                             # Unified training/tuning service & background job runner
│   ├── tuning/                               # GridSearchCV, RandomizedSearchCV & Optuna TPE engine
│   ├── evaluation/                           # Metrics, threshold sweeps, segment audits, Plotly figures
│   ├── inference/                            # Deployed single-booking & batch scoring utilities
│   └── cli/                                  # Interactive menu & safe run-directory management
├── tests/                                    # 68 pytest tests (data, pipelines, CLI, MLP, Agglom., 12 GUI pages)
├── config.yaml                               # Central seed, paths, cleaning flags & sampling caps
├── main.py                                   # Unified CLI entry point
└── requirements.txt                          # Pinned dependencies
```

---

## Execution Guide

### 1. Environment Setup

```bash
git clone https://github.com/SarahHaimy/City-Hotel-Booking-Demand.git
cd City-Hotel-Booking-Demand
python -m venv .venv
source .venv/bin/activate       # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Interactive ML Studio (Streamlit)

```bash
# Build official artifact bundles on a fresh clone (if .joblib binaries are omitted from ZIP)
python main.py build-artifacts --resume

# Launch the 12-page Streamlit ML Studio
python main.py gui
# Equivalent direct command:
streamlit run app/streamlit_app.py
```

### 3. Unified CLI Reference (`main.py`)

```bash
python main.py                                                                    # Interactive guided menu
python main.py list-models                                                        # List all registered models
python main.py analyze                                                            # Run automated EDA suite
python main.py train --task regression --model xgboost --mode tuned_preset        # Train regression model
python main.py tune  --task regression --model xgboost --method optuna --n-iter 20
python main.py tune  --task classification --model xgboost --method optuna --n-iter 20
python main.py evaluate --task regression --model all --run-name all --split test
python main.py evaluate --task classification --model all --run-name all --split test
python main.py cluster --algorithm kmeans --mode tune --pca 0.90 --run-name tuned_pca90
python main.py cluster --algorithm agglomerative --mode tune --pca 0.90
python main.py predict --task all                                                 # Run deployed inference pipelines
```

### 4. Automated Test Suite

```bash
python -m pytest -v
```

*(Note: Per CSE382 §17, exclude `.joblib` files from the submitted ZIP archive while retaining them locally for the live demonstration walkthrough in [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).)*

---

## Dataset Reference

Nuno António, Ana de Almeida, and Luís Nunes. *"Hotel booking demand datasets."* **Data in Brief**, Volume 22, 2019, pp. 41–49. https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
