# City Hotel Booking Demand: Machine Learning & Predictive Modeling

An end-to-end machine learning repository analyzing booking demand patterns, room pricing, and cancellation behavior on the **City Hotel (H2)** dataset (`79,330` bookings, `31` source variables). The project implements reproducible, leakage-free data pipelines alongside three core analytical tracks: **ADR (Average Daily Rate) regression** (4 model families), **cancellation classification** (4 model families), and **unsupervised customer segmentation** (2 clustering families), unified under a central `ModelSpec` registry, CLI (`main.py`), and Streamlit + Bklit ML Studio (`app/`).

> [!NOTE]
> **Project Status**: **Complete across all three analytical tracks (10 registered model families, 30 saved artifact bundles).** Includes baseline-vs-tuned benchmarks, Optuna/Grid/Random CV hyperparameter tuning, PCA/LDA dimensionality reduction experiments, anti-leakage verification, and interactive deployment routing.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.13+ |
| Core ML & Boosting | scikit-learn (`1.9.1`), XGBoost (`3.4.1`), Optuna (`5.1.0`) |
| Data Processing | pandas (`3.1.0`), numpy (`2.5.4`), scipy (`1.18.1`) |
| Model Serialization | joblib (`1.6.0`) |
| GUI & Interactive Charts | Streamlit (`1.67.0`), Bklit React/SVG chart bundle (`app/assets/`), matplotlib (`3.11.2`), seaborn (`0.13.2`) |
| Testing | pytest (`7.4.2`) |
| Architecture Pattern | Scikit-learn `Pipeline` & `ColumnTransformer` with strict pre-booking leakage isolation |

---

## Core Tracks & Pipeline Architecture

### 1. Data Cleaning & Anti-Leakage Pipeline
- **Strict Separation of Concerns**: Preprocessing is partitioned into stateless structural cleaning (`clean_data()` before splitting) and data-dependent transformations (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `PCA`, `LDA`) fitted exclusively on the training split.
- **Stratified Partitioning**: Disjoint 70% train / 15% validation / 15% test splits stratified on `IsCanceled` (`seed=42`) to preserve outcome distributions across sets (`data/preprocessed/` for regression: `36,622 / 7,848 / 7,848`; `data/bayes/` for classification: `37,289 / 7,991 / 7,991`).
- **Leakage Guards**: Automated assertions prohibit downstream outcome and post-booking fields (`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, plus `DepositType` in classification/clustering) from entering feature matrices.
- **Normalization & Cleansing**: Whitespace stripping, explicit type coercion (`Agent`/`Company` to nullable string IDs), guest count validation, zero-night filtering, `Babies -> HasBabies` mapping, and dropping sparse fields (`Company` ~95% missing).

### 2. Regression: ADR Prediction (`TARGET = "ADR"`)
- **Objective**: Forecast the Average Daily Rate (ADR, EUR/night) of paying bookings at reservation entry to support revenue management.
- **Registered Models (`src/regression/`)**:
  - `linear_regression`: OLS inside `TransformedTargetRegressor` (`log1p`/`expm1`) with 6-stage variant ablation (5-fold CV RMSE `20.40`, Test RMSE `20.42`, $R^2 = 0.740$).
  - `elastic_net`: L1 + L2 regularized linear model tuning `alpha`, `l1_ratio`, and `agent_min_frequency=1` (Test RMSE `20.26`, $R^2 = 0.744$).
  - `random_forest_reg`: 100/200-tree `RandomForestRegressor` with `DepositType` conservatively withheld and PCA-90% comparison (Tuned Test RMSE `14.75`, $R^2 = 0.865$).
  - `xgboost_reg` *(Deployed)*: `XGBRegressor` with `tree_rich` features, native categorical splits, and 50-trial Optuna TPE tuning (Test RMSE `13.17`, MAE `7.16`, $R^2 = 0.892$).

### 3. Classification: Booking Cancellation (`TARGET = "IsCanceled"`)
- **Objective**: Predict whether a booking will be canceled (`0 = No`, `1 = Yes`) using only reservation-entry attributes (`DepositType` and `ADR` excluded).
- **Registered Models (`src/classification/`)**:
  - `gaussian_nb`: `GaussianNB` with `var_smoothing=1e-5`, optional 5-fold Sigmoid `CalibratedClassifierCV`, decision-threshold tuning, and Original vs PCA vs 1D LDA comparison.
  - `decision_tree`: CART `DecisionTreeClassifier` with pre-pruning (`max_depth=10`, `min_samples_leaf=30`), cost-complexity pruning (`ccp_alpha=5e-4`), and balanced class weighting (Test F1 `0.5544`).
  - `mlp_clf`: Multi-layer perceptron (`(128, 64, 32)`, `tanh`, `alpha=1e-5`, early stopping) with Original, PCA-90%, and 1D LDA comparisons (Tuned Test F1 `0.5611`, ROC-AUC `0.7419`).
  - `xgboost_clf` *(Deployed)*: `XGBClassifier` adopting `Agent` via Stage 1 ablation (`+4.5%` Val F1) and 50-trial Optuna TPE + threshold `0.31` (Test F1 `0.5935`, ROC-AUC `0.7771`, PR-AUC `0.6208`, Brier `0.1648`).

### 4. Clustering: Customer Segmentation
- **Objective**: Discover distinct behavioral guest cohorts without target labels (`IsCanceled` strictly excluded).
- **Registered Models (`src/clustering/`)**:
  - `kmeans` *(Deployed: `baseline_pca90`)*: `log1p` + `StandardScaler` + frequency-filtered `OneHotEncoder` + 90% variance PCA (`7` components) + Lloyd's `KMeans` ($k=3$, Silhouette `0.1802`, Calinski-Harabasz `11,518.79`).
  - `agglomerative`: Bottom-up hierarchical clustering (`ward`/`complete`/`average` linkages, `euclidean`/`manhattan`/`cosine` metrics, truncated dendrogram export) fitted on a deterministic 6,000-row representative sample.

---

## Project Structure

```text
City-Hotel-Booking-Demand/
├── app/                                      # Multipage Streamlit + Bklit ML Studio
│   ├── streamlit_app.py                      # App entry point & navigation (12 pages)
│   ├── components/                           # Booking form, model cards, Bklit chart bridge, param editor
│   └── views/                                # Home, Data Explorer, Leakage Audit, Catalog, Compare, Tuning Lab, Predict, Batch Evaluate, Train Studio, Clustering, PCA/LDA, Artifacts
├── artifacts/                                # Serialized ArtifactStore bundles (pipeline.joblib + model_card.json)
│   ├── deployed.json                         # Active production routing pointers per task
│   ├── regression/                           # linear_regression, elastic_net, random_forest_reg, xgboost_reg
│   ├── classification/                       # gaussian_nb, decision_tree, mlp_clf, xgboost_clf
│   └── clustering/                           # kmeans, agglomerative
├── config.yaml                               # Single source of truth for paths, cleaning flags, seeds, sampling caps
├── data/
│   ├── H2.csv                                # Raw City Hotel dataset (79,330 rows)
│   ├── bayes/                                # Classification splits (drop_zero_adr=False, keep_zero_nights=True)
│   ├── preprocessed/                         # Regression splits (drop_zero_adr=True, keep_zero_nights=False)
│   └── samples/                              # 250-row labeled & unlabeled sample slices
├── docs/
│   ├── CLI_REFERENCE.md                      # Complete CLI flags, options, and model aliases
│   ├── DEMO_SCRIPT.md                        # 10-minute live walkthrough guide
│   ├── MODEL_CONTRACT.md                     # Guide for registering new models via ModelSpec
│   └── random_forest_regression.md           # Random Forest regression experiment notes
├── outputs/
│   ├── clustering/                           # Clustering summary tables & plots
│   ├── eda/                                  # Automated EDA tables & PNG figures
│   ├── experiments/results.csv               # Unified flat leaderboard synced from all bundles
│   ├── random_forest_regression/             # Random Forest validation/test diagnostics
│   └── regression/ & classification/         # Model-specific ablation, Optuna trial, and diagnostic outputs
├── src/
│   ├── cli/                                  # Interactive CLI menu & run-name/option validation
│   ├── classification/                       # GNB, Decision Tree, MLP, and XGBoost Classifier tracks
│   ├── clustering/                           # K-Means and Agglomerative Clustering tracks
│   ├── config.py                             # Config loader (config.yaml)
│   ├── data/                                 # Loader, stateless cleaning, stratified splitting, schema & validation
│   ├── eda/                                  # Automated EDA script (run_eda1.py)
│   ├── evaluation/                           # Metrics, Bklit chart payloads, narrative summary, HTML/MD reports
│   ├── inference/                            # Single booking, batch scoring, consensus, and What-If sweeps
│   ├── registry/                             # ModelSpec, ModelCard, ArtifactStore, and experiment log sync
│   ├── regression/                           # Linear Regression, ElasticNet, Random Forest, and XGBoost Regressor tracks
│   ├── training/                             # Unified training service & background JobRunner
│   └── tuning/                               # GridSearchCV, RandomizedSearchCV, Optuna TPE, and unsupervised grid search
├── tests/                                    # Pytest suite (data pipelines, CLI, pipelines, MLP, Agglomerative, AppTest GUI)
├── main.py                                   # Unified CLI & GUI launcher
└── requirements.txt                          # Python dependencies
```

---

## Execution Guide

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/SarahHaimy/City-Hotel-Booking-Demand.git
cd City-Hotel-Booking-Demand

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Build Artifacts & Launch the Interactive GUI (Streamlit + Bklit ML Studio)

```bash
# Build all official baseline, tuned, and PCA/LDA artifact bundles (first run or fresh clone)
python main.py build-artifacts

# Launch the multipage GUI application
python main.py gui
# Equivalent direct command:
streamlit run app/streamlit_app.py
```

The GUI exposes 12 integrated workspaces:
- **Executive Overview**: Active deployed inference pipelines, validation/test KPIs, and track readiness matrix.
- **Data Explorer & Anti-Leakage Audit**: Interactive H2 profiling, `clean_data()` step audit, stratified split verification, and 31-variable leakage timing matrix.
- **Model Catalog, Compare & Tuning Lab**: Architecture specs, baseline-vs-tuned leaderboards, Bklit ROC/PR/calibration/parity/residual overlays, CV stability boxplots, and search-space trial landscapes.
- **Predict, Batch Evaluate & Train Studio**: Single-booking prediction + What-If simulator, CSV/XLSX batch scoring & shift-aware evaluation, and custom-data model training/tuning persisted across sessions in `artifacts/user/`.
- **Guest Segmentation, PCA/LDA & Artifacts**: K-Means & Agglomerative (Ward dendrogram) guest personas, 90% PCA scree & 1D LDA projections, bundle ZIP import/export, and background job history.

See [`docs/MODEL_CONTRACT.md`](docs/MODEL_CONTRACT.md) for registering new models, [`docs/CLI_REFERENCE.md`](docs/CLI_REFERENCE.md) for the full CLI reference, and [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) for the live demonstration walkthrough.

### 3. Unified CLI Reference (`main.py`)

```bash
python main.py list-models
python main.py analyze
python main.py train --task regression --model linear_regression --variants
python main.py train --task classification --model gaussian_nb --var-smoothing 1e-5 --threshold 0.60
python main.py tune  --task classification --model mlp_clf --method random --n-iter 12
python main.py evaluate --task classification --model all --run-name all --split val
python main.py cluster --algorithm kmeans --pca 0.90
python main.py predict --task all
```

### 4. Exploratory Data Analysis (Direct Script)

Run the automated EDA suite to generate summary statistics, distribution plots, and correlation matrices under `outputs/eda/`:

```bash
python src/eda/run_eda1.py
```

### 5. Data Ingestion & Splitting

Clean raw bookings and generate stratified 70/15/15 partitions:

```bash
python -c "from src.data.loader import load_h2; from src.data.data_cleaning import clean_data; from src.data.data_split import split_data, save_splits; df, _ = clean_data(load_h2()); tr, va, te = split_data(df); save_splits(tr, va, te, 'data/preprocessed')"
```

### 6. Running Standalone Track Scripts

```bash
# Linear Regression variant ablation & test evaluation
python src/regression/linear_regression/train.py --variants --run-name tuned
python src/regression/linear_regression/train.py --base --run-name base
python src/regression/linear_regression/test.py --run-name base

# Classification standalone experiment scripts
python src/classification/prepare_bayes_data.py
python src/classification/gaussian_nb_baseline.py
python src/classification/gaussian_nb_experiments.py
python src/classification/final_gaussian_nb.py

# Random Forest ADR experiment
python -m src.regression.random_forest.experiment
python -m src.regression.random_forest.experiment --final

# K-Means clustering
python -m src.clustering.k_means.learn --pca 0.90 --k 3
```

### 7. Running Tests

Execute the full unit, integration, CLI, and headless Streamlit AppTest suite:

```bash
python -m pytest -v
```

---

## Current Experimental Results

All metrics below match the saved `ArtifactStore` bundles and `outputs/experiments/results.csv`.

### Regression: ADR Prediction Benchmark (Val $N = 7,848$, Test $N = 7,848$)

| Model | Variant | Feature Space | Val RMSE | Val $R^2$ | Test MAE | Test RMSE | Test $R^2$ |
|---|---|---|---|---|---|---|---|
| **XGBoost Regressor** *(Deployed)* | `tuned` | `original` | **12.84** | **0.8937** | **7.16** | **13.17** | **0.8918** |
| Random Forest Regressor | `rf_tuned` | `original` | 14.45 | 0.8654 | 8.01 | 14.75 | 0.8645 |
| Random Forest Regressor | `rf_baseline` | `original` | 14.69 | 0.8608 | 8.10 | 15.02 | 0.8594 |
| XGBoost Regressor | `baseline` | `original` | 14.77 | 0.8594 | 9.36 | 14.87 | 0.8622 |
| Random Forest Regressor | `rf_tuned_pca90` | `pca` | 19.71 | 0.7495 | 12.49 | 20.09 | 0.7486 |
| ElasticNet Regression | `tuned` | `original` | 20.16 | 0.7379 | 13.76 | 20.26 | 0.7442 |
| Linear Regression (OLS) | `variant_selected` | `original` | 20.23 | 0.7361 | 13.84 | 20.42 | 0.7401 |
| Linear Regression (OLS) | `baseline` | `original` | 20.83 | 0.7201 | 14.62 | 20.94 | 0.7269 |
| ElasticNet Regression | `baseline` | `original` | 20.93 | 0.7175 | 14.48 | 21.13 | 0.7219 |

### Classification: Cancellation Prediction Benchmark (Val $N = 7,991$, Test $N = 7,991$)

| Model | Variant | Space | Thr | Val F1 | Val ROC-AUC | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|---|---|
| **XGBoost Classifier** *(Deployed)* | `tuned` | `original` | 0.31 | **0.6103** | **0.7845** | **0.5935** | **0.7771** | **0.6208** |
| Decision Tree | `tuned` | `original` | 0.50 | 0.5767 | 0.7399 | 0.5544 | 0.7194 | 0.5183 |
| Neural Network (MLP) | `tuned` | `original` | 0.25 | 0.5714 | 0.7481 | 0.5611 | 0.7419 | 0.5787 |
| Neural Network (MLP) | `tuned_pca90` | `pca` | 0.30 | 0.5707 | 0.7483 | — | — | — |
| Neural Network (MLP) | `tuned_lda` | `lda` | 0.25 | 0.5520 | 0.7123 | — | — | — |
| Gaussian Naive Bayes | `tuned` | `original` | 0.60 | 0.5326 | 0.6847 | 0.5155 | 0.6668 | 0.4520 |
| Gaussian Naive Bayes | `calibrated` | `original` | 0.30 | 0.5326 | 0.6852 | 0.5148 | 0.6670 | 0.4553 |
| Gaussian Naive Bayes | `baseline` | `original` | 0.50 | 0.5241 | 0.6754 | 0.5083 | 0.6613 | 0.4352 |
| Decision Tree | `baseline` | `original` | 0.50 | 0.4740 | 0.6203 | 0.4620 | 0.6157 | 0.3834 |
| XGBoost Classifier | `baseline` | `original` | 0.50 | 0.3884 | 0.7603 | 0.3810 | 0.7464 | 0.5821 |
| Neural Network (MLP) | `baseline` | `original` | 0.50 | 0.3639 | 0.7464 | 0.3616 | 0.7397 | 0.5758 |

### Clustering: Customer Segmentation Benchmark

| Algorithm | Variant | Space | $k$ | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|---|---|
| Agglomerative Hierarchical | `tuned_pca90` | `pca` (7 PCs) | 2 | **0.2261** | **1.7547** | 1,043.59 |
| Agglomerative Hierarchical | `tuned_nopca` | `original` | 2 | 0.1924 | 2.1699 | 976.26 |
| **K-Means** *(Deployed)* | `baseline_pca90` | `pca` (7 PCs) | 3 | **0.1802** | **1.7632** | **11,518.79** |
| K-Means | `baseline_nopca` | `original` | 3 | 0.1594 | 1.9100 | 10,035.76 |
| Agglomerative Hierarchical | `baseline_nopca` | `original` | 3 | 0.1449 | 2.0626 | 945.21 |
| Agglomerative Hierarchical | `baseline_pca90` | `pca` (7 PCs) | 3 | 0.1247 | 1.9050 | 939.39 |
