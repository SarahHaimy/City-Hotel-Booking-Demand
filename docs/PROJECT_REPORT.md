# City Hotel Booking Demand (H2): End-to-End Machine Learning Project Report

**Course:** CSE382 — Introduction to Machine Learning (End-to-End ML Project)  
**Dataset:** Hotel Booking Demand — City Hotel (`data/H2.csv` only; Lisbon, July 1, 2015 – August 31, 2017; `79,330` raw bookings, `31` source variables; `H1.csv` never merged)  
**Repository:** `City-Hotel-Booking-Demand` (`README.md`, `config.yaml`)  
**Core Stack:** Python 3.13+, scikit-learn 1.9.1, XGBoost 3.4.1, Optuna 5.1.0, pandas, SciPy, Streamlit + Plotly/Bklit, pytest (`SEED = 42` across all tracks)

---

## 1. Executive Summary

This report synthesizes the complete design, exploratory analysis, anti-leakage governance, modeling experiments, hyperparameter optimization, dimensionality reduction, software architecture, and operational conclusions for the **City Hotel (`H2.csv`)** machine learning project. Across **three analytical tracks**, the team implemented, audited, tuned, and compared **11 model families** (4 regressors, 4 classifiers, and 3 clustering algorithms) integrated into a unified `ModelSpec` registry, command-line interface (`main.py`), and 12-page interactive Streamlit ML Studio (`app/streamlit_app.py`).

All supervised tasks operate strictly at **booking creation time** (initial PMS entry), enforcing programmatic zero-leakage contracts that exclude final outcomes (`ReservationStatus`, `ReservationStatusDate`), post-booking operational mutations (`AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`), and indirect outcome proxies (`DepositType` in classification and clustering).

### Production-Deployed Winners (`artifacts/deployed.json`)

| Analytical Track | Target / Objective | Deployed Model Bundle | Selection Criterion | Validation Score | Holdout Test Score | Key Gain Over Milestone 1 Baseline |
|---|---|---|---|---|---|---|
| **Task A: ADR Regression** | Paying `ADR` (€/night, `ADR > 0`) | `regression/xgboost_reg/tuned` | Lowest Val RMSE | RMSE **€12.84**, R² **0.8937** | RMSE **€13.17**, MAE **€7.16**, MedAE **€3.95**, R² **0.8918** | **−35.5%** Test RMSE vs Tuned OLS (€20.42); **+0.1517** R² |
| **Task B: Cancellation Classification** | Binary `IsCanceled` (30.10% pos.) | `classification/xgboost_clf/tuned` | Highest Val F1 | F1 **0.6107**, AUC **0.7845**, Brier **0.1636** (`thr=0.30`) | F1 **0.5966**, AUC **0.7771**, PR-AUC **0.6208**, Brier **0.1648** | **+15.7%** rel. Test F1 vs Tuned GNB (`0.5155`); **−47.5%** Brier; **−901** test false alarms |
| **Task C: Guest Segmentation** | Unsupervised booking cohorts | `clustering/kmeans/baseline_pca90` *(deployed)*; `tuned_pca90` *(best internal)* | Unsupervised Silhouette + operational utility | Tuned (`k=4`, 7 PCs): Silhouette **0.1929**, DBI **1.6391**, Inertia **184.9k** *(Baseline `k=3`: 0.1802 / 1.7631)* | N/A (unsupervised; post-hoc cancel spread **14.8%–43.2%** tuned; **16.1%–40.0%** baseline) | Full `52,318`-row fit; **+7.0%** Silhouette & **−7.0%** DBI over baseline `k=3`; native live `.predict()` |

### End-to-End System Architecture

```mermaid
flowchart LR
    RAW["H2.csv (79,330 x 31)"] --> CLEAN["Stateless Cleaning (clean_data)"]
    CLEAN --> REG_DATA["Task A: 52,318 paying rows<br/>70/15/15 stratified"]
    CLEAN --> CLF_DATA["Task B: 53,271 rows<br/>70/15/15 stratified"]
    CLEAN --> CLU_DATA["Task C: 52,318 / 53,053 rows<br/>No target labels"]

    REG_DATA --> REG_M["OLS · ElasticNet · RF · XGBoost"]
    CLF_DATA --> CLF_M["GNB · Decision Tree · MLP · XGBoost"]
    CLU_DATA --> CLU_M["K-Means · Agglomerative · GMM"]

    REG_M --> REGISTRY["Central ModelSpec Registry + ArtifactStore"]
    CLF_M --> REGISTRY
    CLU_M --> REGISTRY

    REGISTRY --> CLI["Unified CLI (main.py)"]
    REGISTRY --> GUI["12-Page Streamlit ML Studio (app/)"]
    REGISTRY --> TESTS["61 Automated Tests (tests/)"]
```

---

## 2. Dataset, Exploratory Data Analysis & Data Quality Audit

### 2.1 Source Schema & EDA Findings

The dataset originates from António, de Almeida, and Nunes (*Data in Brief*, 2019) and records **79,330 raw reservations** across **31 variables** for a Lisbon City Hotel arriving between July 1, 2015 and August 31, 2017. Automated exploratory analysis (`src/eda/run_eda1.py`, `outputs/eda/`) revealed six structural characteristics that directly shaped cleaning, modeling, and leakage prevention:

1. **Severe Duplicate Volume (32.7% of raw rows):** After stripping whitespace padding (e.g., `'HB       '`, `'A      '`) and normalizing `"NULL"` / `""` to `NaN`, **25,902 exact duplicate rows** exist in `H2.csv` (largely multi-room group reservations). Retaining duplicates would inflate raw cancellation rate (`41.73%` raw vs `30.10%–30.46%` deduplicated) and leak identical reservations across train, validation, and test splits.
2. **Targeted Missingness (`outputs/eda/tables/missing_values.csv`):** Only four columns contain missing values: `Company` (**75,641 / 95.35%** missing — dropped deterministically), `Agent` (**8,131 / 10.25%** — treated as nullable string ID), `Country` (**24 / 0.03%**), and `Children` (**4 / 0.01%** — imputed to `0`).
3. **Anomalies & Data Errors (`outputs/eda/tables/unusual_values.csv`):**
   - **Zero guests** (`Adults + Children + Babies == 0`): `167` raw rows (`0.21%`) — invalid reservations.
   - **Zero nights stayed**: `331` raw rows (`0.42%`).
   - **Zero ADR** (`ADR == 0`): `1,208` raw rows (`1.52%`) — complimentary / house-use bookings.
   - **Extreme ADR outlier**: Single booking at `ADR = €5,400.00` (next highest valid rate is ~€510); filtered via `MAX_ADR = 1000.0`.
   - **Room reassignments**: `ReservedRoomType != AssignedRoomType` on `7,192` raw bookings (`9.07%`), confirming `AssignedRoomType` reflects post-booking operational changes.
4. **Heavy Right-Skewness:** `LeadTime` (mean `109.7`d, median `74.0`d, max `629`d, skew `1.39`), `ADR` (mean `€105.30`, median `€99.90`, skew `23.16`), `PreviousCancellations` (skew `16.59`), `PreviousBookingsNotCanceled` (skew `23.12`), and `Babies` (skew `44.78`) require `log1p` compression for linear and distance-based models.
5. **Channel & Product Concentration:** `Online TA` accounts for `48.8%` of raw bookings, `TA/TO` `86.9%` of distribution, `Transient` `74.9%` of customers, `BB` (Bed & Breakfast) `78.5%` of meals, and Room `A` `78.9%` of reserved rooms. `Agent` has `223` unique IDs (led by `Agent 9` at `40.3%`).
6. **Direct Target Identity (`outputs/eda/tables/status_vs_iscanceled.csv`):** `ReservationStatus` encodes `IsCanceled` with 100% determinism (`Canceled = 32,186` and `No-Show = 916` → `IsCanceled = 1`; `Check-Out = 46,228` → `IsCanceled = 0`; zero inconsistencies).

![Target Distributions (IsCanceled and ADR)](../outputs/eda/figures/targets.png)
![ADR Patterns and Seasonality](../outputs/eda/figures/adr_patterns.png)
![Cancellation Rates by Category](../outputs/eda/figures/cancel_rate_by_category.png)

### 2.2 Stateless Cleaning Pipeline & Task-Specific Cohort Reconciliation

All pre-split cleaning in `src/data/data_cleaning.py` is strictly **stateless** (no fitted means, medians, scalers, or vocabularies), preserving zero train-to-test leakage. A single documented 1-to-1 rename maps `Babies` → `HasBabies` (binary indicator). Because each analytical task has distinct eligibility rules, the project tracks three verified cleaning configurations:

| Cleaning Step (Fixed Order) | Task A (Regression) & Task C (K-Means / Agglom.)<br/>`drop_zero_adr=True, keep_zero_nights=False` | Task B (Classification)<br/>`drop_zero_adr=False, keep_zero_nights=True` | Task C (GMM Study)<br/>`drop_zero_adr=False, keep_zero_nights=False` |
|---|---:|---:|---:|
| **Raw `H2.csv` bookings** | 79,330 | 79,330 | 79,330 |
| 1. Exact duplicate rows (post whitespace normalization) | −25,902 → 53,428 | −25,902 → 53,428 | −25,902 → 53,428 |
| 2. Zero-guest rows (`Adults + Children + Babies == 0`) | −154 → 53,274 | −154 → 53,274 | −154 → 53,274 |
| 3. Zero-night non-canceled stays (`nights==0 & IsCanceled==0`) | −218 → 53,056 | 0 *(retained)* → 53,274 | −218 → 53,056 |
| 4. `ADR < 0` or `ADR > 1000` (single €5,400 anomaly) | −1 → 53,055 | −1 → 53,273 | −1 → 53,055 |
| 5. `ADR == 0` (complimentary / zero-rate stays) | −735 → 52,320 | 0 *(retained)* → 53,273 | 0 *(retained)* → 53,055 |
| 6. Duplicates created after dropping `Company` & `Babies → HasBabies` | −2 → **52,318** | −2 → **53,271** | −2 → **53,053** |
| **Final Cleaned Cohort (`rows × cols`)** | **52,318 × 30** | **53,271 × 30** | **53,053 × 30** |
| **Final Cancellation Rate / Mean ADR** | 30.46% / €113.20 | 30.10% / €111.17 | 30.22% / €111.63 |

> **Why Task B keeps zero-night and zero-ADR bookings:** Removing rows only when `nights == 0 & IsCanceled == 0` uses the cancellation outcome to determine eligibility. Setting `keep_zero_nights=True` and `drop_zero_adr=False` for Task B eliminates outcome-conditioned filtering and keeps complimentary bookings inside the cancellation model's domain. Conversely, Task A intentionally scopes pricing prediction to **paying stays (`ADR > 0`)**.

### 2.3 Stratified 70 / 15 / 15 Partitioning (`SEED = 42`)

Both supervised tracks split cleaned data into disjoint **70% Train / 15% Validation / 15% Holdout Test** partitions stratified on `IsCanceled`:

| Supervised Track | Split Directory | Train (70%) | Validation (15%) | Holdout Test (15%) | Target Parity Across Splits |
|---|---|---:|---:|---:|---|
| **Task A (Regression)** | `data/preprocessed/` | 36,622 | 7,848 | 7,848 | `IsCanceled`: 30.46% / 30.47% / 30.47%; Mean ADR: €113.08 / €113.44 / €113.49 |
| **Task B (Classification)** | `data/bayes/` (`sha256: 9e7cbc56f0291737`) | 37,289 | 7,991 | 7,991 | `IsCanceled`: **30.10%** exact (Val & Test: 2,405 canceled / 5,586 kept) |

---

## 3. Dedicated Leakage Audit & Prediction-Point Contract

### 3.1 Stated Prediction Point
All supervised models predict at **booking creation time** — the exact moment a reservation enters the hotel PMS, prior to deposit collection, room assignment, waitlist progression, reservation amendments, check-in ID registration, or cancellation events.

### 3.2 Complete 31-Variable Governance Matrix (`src/data/schema.py`)

| Leakage / Governance Category | Source Columns (`H2.csv`) | Task A (ADR) | Task B (Cancel) | Task C (Cluster) | Rationale |
|---|---|---|---|---|---|
| **Direct Outcome Leakage** | `ReservationStatus`, `ReservationStatusDate` | Forbidden | Forbidden | Forbidden | 1-to-1 encoding of final status and outcome timestamp. |
| **Cross-Task Outcome** | `IsCanceled` | Forbidden | **Target** | Forbidden *(post-hoc check only)* | Future cancellation outcome; strictly excluded from clustering fit and ADR inputs. |
| **Post-Booking Operational Mutations** | `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList` | Forbidden | Forbidden | Forbidden | Updated by front desk or guest lifecycle between booking entry and arrival. |
| **Indirect Outcome Proxy** | `DepositType` | Used *(OLS, ElasticNet, XGBoost)*; Withheld *(RF)* | **Forbidden** | **Forbidden** | In H2 PMS exports, `"Non Refund"` exhibits **>99% cancellation** due to post-hoc fee/group coding — massive indirect leakage for cancellation/clustering. |
| **Sparse / Structural Drop** | `Company` | Excluded | Excluded | Excluded | 95.35% missing in H2; dropped deterministically in `clean_data()`. |
| **Check-In Asymmetry / Mutable / Collinear** | `Country`, `ArrivalDateWeekNumber`, `TotalOfSpecialRequests`, `RequiredCarParkingSpaces`, `Babies` | Excluded | Excluded | `SpecialRequests`, `HasParking`, `HasBabies` used *(behavioral)* | `Country` suffers check-in ID missingness asymmetry; `TotalOfSpecialRequests` & parking can be modified post-booking so excluded from strict booking-entry supervised models; `WeekNumber` is collinear with Month+Day. |
| **Price & Year Generalization** | `ADR`, `ArrivalDateYear`, `ArrivalDateDayOfMonth`, `DistributionChannel` | `ADR` = **Target**; Year/Day/Channel **Used** | Excluded | `ADR` used in K-Means/Agglom.; **Excluded in GMM** | `ADR` is excluded from Task B so cancellation scoring does not require an unknown price; `ArrivalDateYear` excluded from Task B/C for cross-year generalization. |
| **Core Pre-Booking Predictors** | `LeadTime`, `ArrivalDateMonth`, `StaysInWeekNights`, `StaysInWeekendNights`, `Adults`, `Children`, `Meal`, `MarketSegment`, `ReservedRoomType`, `CustomerType`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `Agent` | 17 cols *(16 in RF)*; excludes `PrevBookingsNotCanceled` | 13 core cols *(GNB, DT, MLP)*; **13 + `Agent`** *(XGBoost)* | Engineered into 11 *(K-Means/Agglom.)* or 7 non-price *(GMM)* features | Recorded at initial booking creation or reflect prior completed stays strictly predating the current reservation. |

### 3.3 Programmatic Safeguards & Benchmark Integrity
1. **Runtime Assertions:** Every supervised training path asserts `set(required_inputs) & set(forbidden_inputs) == ∅` (`TASK_FORBIDDEN_COLUMNS` in `src/data/schema.py`); XGBoost feature modules run `assert_no_leakage()` on every output feature name; clustering pipelines assert `FORBIDDEN & set(cols) == ∅`; and MLP permutation importance confirmed **exact `0.0`** importance for all 17 excluded/forbidden columns.
2. **Pipeline-Internal Fitting:** Median imputers, `StandardScaler`, `OneHotEncoder`, target encoders, IQR bounds, PCA, and LDA live strictly inside `sklearn.pipeline.Pipeline` objects fit exclusively on `X_train` (and within each fold during 5-fold CV).
3. **Holdout Test Isolation:** All ablations, hyperparameter searches, and decision-threshold sweeps occurred strictly on `train` / `val`; `test.csv` was evaluated only after configurations were locked.

> **Why our holdout classification F1 (~0.60) is lower than public Kaggle notebooks (0.85–0.90):** Public notebooks routinely retain `DepositType` (which alone inflates F1 by +0.15–0.20 via >99% `"Non Refund"` cancellation artifacts), post-booking `BookingChanges`/`AssignedRoomType`/`TotalOfSpecialRequests`, and undeduplicated rows (leaking identical group bookings across train and test). Under strict deduplicated booking-creation inputs, two identical bookings legitimately experience unobserved guest life/travel disruptions — placing **~0.60–0.62 F1** and **~0.78–0.79 ROC-AUC** near the true single-model Bayes ceiling.

---

## 4. Task A — ADR Regression Track

**Objective:** Predict Average Daily Rate (`ADR`, EUR/night) for paying City Hotel reservations (`n = 52,318`: `36,622` train / `7,848` val / `7,848` test). **Selection Rule:** Lowest Validation RMSE on the original EUR ADR scale.

### 4.1 Cross-Family Regression Leaderboard

| Model Family | Variant | Space / Feats | 5-Fold CV RMSE | Val MAE | Val RMSE | Val R² | Test MAE | Test MedAE | Test RMSE | Test R² | Fit / Tune Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Linear Regression (OLS)** | Baseline (`raw ADR, amf=50`) | Original (99) | €20.94 ± 0.34 | €14.79 | €20.83 | 0.7201 | €14.62 | €11.15 | €20.94 | 0.7269 | 1.26 s |
| **Linear Regression (OLS)** | Variant Selected (`log1p, amf=10`) | Original (141) | €20.40 ± 0.32 | €13.98 | €20.23 | 0.7361 | €13.84 | €10.09 | €20.42 | 0.7401 | 1.43 s |
| **ElasticNet (L1+L2)** | Baseline (`α=1e-3, l1=0.5, amf=10`) | Original (141) | €21.00 ± 0.26 | €14.54 | €20.93 | 0.7175 | €14.48 | €10.74 | €21.13 | 0.7219 | 0.51 s |
| **ElasticNet (L1+L2)** | Tuned (`α=2e-5, l1=0.05, amf=1`) | Original (260; 240 active) | €20.31 ± 0.27 | €13.92 | €20.16 | 0.7379 | €13.76 | €10.03 | €20.26 | 0.7442 | 173.9 s *(90-grid)* |
| **Random Forest** | Baseline (`100 trees, max_feat=1.0`)* | Original (96) | €16.46 ± 0.19† | €8.15 | €14.69 | 0.8608 | — | — | — | — | 42.4 s |
| **Random Forest** | Tuned (`200 trees, max_feat=0.7`)* | Original (96) | €16.09 ± 0.23† | €8.05 | €14.45 | 0.8654 | €8.01 | €4.24 | €14.75 | 0.8645 | 81.6 s |
| **Random Forest** | Tuned + PCA (90.27% var)* | PCA (23 PCs) | €21.15 ± 0.25† | €12.54 | €19.71 | 0.7495 | — | — | — | — | 26.2 s |
| **XGBoost Regressor** | Baseline (untuned defaults) | Original (127 OHE) | €15.63 ± 0.39 | €9.55 | €14.77 | 0.8594 | €9.36 | €6.24 | €14.87 | 0.8622 | 1.27 s |
| **XGBoost Regressor** | **Optuna TPE Tuned (DEPLOYED)** | **Native Cat (28)** | **€13.75 ± 0.40** | **€7.26** | **€12.84** | **0.8937** | **€7.16** | **€3.95** | **€13.17** | **0.8918** | 9.75 s refit *(50 trials)* |

*\*Random Forest strictly withholds `DepositType` (16 source cols vs 17 in OLS/ElasticNet/XGBoost). †Random Forest CV logged with 2 folds in `outputs/experiments/results.csv`; all other models use 5-fold CV.*

### 4.2 Family-by-Family Findings & Analytical Progression

#### 1. Linear Regression (OLS) — Exhaustive Feature Strategy Benchmark
- **Protocol:** Because plain OLS has no hyperparameters, the team evaluated a full **480-combination Cartesian grid** (`2 target × 3 outlier × 2 seasonality × 2 nights × 5 agent_min_freq × 4 flags`) alongside sequential 6-stage ablation tests (`src/regression/linear_regression/`).
- **Variance Decomposition Across All 480 Runs:** An additive model of the six design choices explains **96.7%** of validation RMSE variation, proving interactions are minimal: `log1p(ADR)` target transform accounts for **43.0%** of variation, `agent_min_frequency` **24.3%**, outlier filtering **17.2%** (driven by harmful `IQR 1.5` trimming high-ADR training rows), seasonality **10.6%** (month one-hot beats Fourier day-of-year harmonics), guest flags **1.6%**, and night encoding **0.0%**.
- **Statistical Significance & Insights:** The selected strategy (`log1p(ADR)`, no outlier filter, month OHE, `log_share` nights, `agent_min_frequency=10`, repeated-guest flag only; 141 features) reduced Test RMSE from **€20.94 to €20.42** (−2.4%) and MAE from **€14.62 to €13.84** (−5.3%), winning **100%** of 3,000 paired bootstrap resamples (RMSE gain `+0.5124`, 95% CI `[0.302, 0.729]`). Learned coefficients quantify strong pricing seasonality (**September +23%**, **May +16%** vs **January −19%**, **February −17%**), annual trend (**+8.9% per SD** of `DaysSinceStart`), early-booking discount (**−7.3% per SD** of `log(LeadTime)`), and repeat-guest discount (**−13.5%**). Back-transforming `log1p` introduced a mild mean under-prediction (**+2.23 ADR** actual minus predicted) consistent with Jensen's inequality.

#### 2. ElasticNet (L1 + L2) — Regularized Linear Ceiling
- **Protocol:** Built atop OLS's winning feature pipeline (`src/regression/elasticNet/`), searching a **90-combination 5-fold CV grid** over `alpha ∈ [2e-5, 1e-3]`, `l1_ratio ∈ [0.05, 1.00]`, and `agent_min_frequency ∈ {1, 5, 10}`. Enabling Gram precomputation (`precompute=True`) accelerated coordinate descent by **~1,500×** (from ~75s to 0.05–0.20s per fit).
- **Key Finding:** Because `n = 36,622 ≫ p = 260` and `std(log1p(ADR)) ≈ 0.35`, OLS already has low variance. Heavy baseline regularization (`alpha=1e-3, l1_ratio=0.50`) over-pruned 90/141 features and degraded Test RMSE to **€21.13**. Conversely, light Ridge-leaning regularization (`alpha=2e-5, l1_ratio=0.05`) safely unlocked **`agent_min_frequency=1`** (expanding to 260 features while L1 zeroed 20 low-signal columns, 7.69% sparsity), beating OLS Selected across every metric (**Test RMSE €20.26**, **R² 0.7442**, **MAE €13.76**, 100% bootstrap win rate, 95% CI `[0.039, 0.356]`). Crucially, both OLS and ElasticNet missed the same 19 of top-20 extreme bookings (worst 5% of rows carry ~53% of squared error), proving additive linear models plateau near **~€20 RMSE**.

#### 3. Random Forest Regressor — Breaking the Linear Ceiling Without `DepositType`
- **Protocol:** Implemented in `src/regression/random_forest/` with an intentionally stricter 16-column input contract (withholding `DepositType`). Eight configurations varied tree count (`100–200`), `max_depth` (`12, 16, unlimited`), `min_samples_leaf` (`1, 2, 4`), and `max_features` (`1.0, 0.7`).
- **Key Finding:** Capping tree depth (`12` → Val RMSE `16.66`; `16` → `15.35`) or increasing leaf size (`2/4`) consistently hurt accuracy, whereas expanding to **200 unrestricted trees** with **`max_features=0.7`** lowered Val RMSE from `14.69` to `14.45` and achieved **Test RMSE €14.75**, **MAE €8.01**, **MedAE €4.24**, and **R² 0.8645** — slashing Test RMSE by **27.8%** vs Tuned OLS even without `DepositType`. Half of predictions fell within €4.24 and 90% within €18.84 (95th percentile €28.11; 99th €54.67). However, Training RMSE (`5.85`) vs Validation (`14.45`) highlighted residual variance, and applying 90% PCA (23 PCs) severely degraded Val RMSE to **€19.71** (confirming orthogonal projections blur axis-aligned splits).

#### 4. XGBoost Regressor (Deployed Winner) — Ablations & Optuna TPE Optimization
- **Protocol:** Built on the exact same 17 booking-time columns as OLS (`src/regression/xgboost_reg/`), executing controlled **Stage 1 ablations** followed by a **50-trial Stage 2 Optuna Bayesian TPE study** (5-fold CV on `train.csv` with per-fold early stopping at 40 rounds).
- **Controlled Ablation Progression (Validation RMSE):**
  1. Untuned defaults (`tree_basic` + OHE, 127 feats): **€14.77** (already beating Tuned OLS €20.23 by 27%).
  2. **Stage 1A (`tree_rich` calendar & party ratios):** Adding `ArrivalDayOfYear`, `BookingDaysSinceStart`, `TotalGuests`, `HasChildren`, `ChildrenShare` dropped Val RMSE to **€14.34** (`PreviousBookingsNotCanceled` added only +0.015% and was rejected to preserve exact 17-column parity).
  3. **Stage 1B (`native_cat` categorical splits):** Replacing 136 sparse OHE columns with XGBoost native categorical partitioning (**28 compact features**) dropped Val RMSE from **€14.34 → €13.91** (and CV RMSE `14.97 → 14.50`).
  4. **Stage 1C (Target Space — Opposite of OLS):** `log1p(ADR)` *hurt* XGBoost by **+€0.82 Val RMSE** (`€14.73 vs €13.91`), because boosted trees directly model multiplicative interactions without `expm1` Jensen retransformation bias; raw EUR `reg:squarederror` won decisively.
  5. **Stage 2 (Optuna TPE Trial #45):** Selected `n_estimators=1322`, `learning_rate=0.03652`, `max_depth=9`, `min_child_weight=1.125`, `gamma=1.482`, `subsample=0.836`, `colsample_bytree=0.762`, `reg_lambda=11.93`, `max_cat_threshold=24`, achieving **Val RMSE €12.84** and **Holdout Test RMSE €13.17**, **MAE €7.16**, **MedAE €3.95**, and **R² 0.8918**.
- **Error Diagnostics & Feature Drivers:** Top gain importances are `ReservedRoomType` (**23.7%**), engineered `TotalGuests` (**22.9%**), `ArrivalDateYear` (**11.1%**), `Meal` (**6.4%**), and `Agent` (**4.3%**); 5 of the top 9 drivers are tree-engineered features. Relative to Tuned OLS on holdout test, XGBoost cuts RMSE by **−58.5%** in `Groups` (`€30.73 → €12.75`), **−42.9%** in `Online TA` (`€18.01 → €10.28`), and **−51.1%** in the `€160–€220` Premium tier (`€34.32 → €16.78`). Core bookings (`€80–€160`, ~69% of demand) achieve **MAE €5.68–€7.46**, while the sparse `€220+` luxury tail (2.1% of bookings) retains €38.13 RMSE due to unmeasured live occupancy and local Lisbon events.

![OLS vs XGBoost Validation and Holdout Test RMSE and R2](../outputs/regression/xgboost_reg/tuned/model_comparison_ols_vs_xgb.png)
![XGBoost Tuned Holdout Test Predicted vs Actual ADR](../outputs/regression/xgboost_reg/tuned/test_predicted_vs_actual.png)
![XGBoost Tuned Top 15 Gain Feature Importances](../outputs/regression/xgboost_reg/tuned/feature_importances_top15.png)

---

## 5. Task B — Cancellation Classification Track

**Objective:** Predict whether a booking will be canceled (`IsCanceled = 1`, base rate **30.10%**) strictly from reservation-entry features (`n = 53,271`: `37,289` train / `7,991` val / `7,991` test; `data/bayes/`). **Selection Rule:** Highest Validation F1-score, evaluated alongside threshold-free ROC-AUC, PR-AUC, and Brier calibration score.

### 5.1 Cross-Family Classification Leaderboard

| Model Family | Variant | Space / Feats | Thr | Val F1 | Val AUC | Val Brier | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC | Test PR-AUC | Test Brier | Train Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gaussian NB** | Baseline (`vs=1e-9`) | Orig (43) | 0.50 | 0.5241 | 0.6754 | 0.4088 | 0.5382 | 0.3740 | 0.7929 | 0.5083 | 0.6613 | 0.4352 | 0.4194 | 0.13 s |
| **Gaussian NB** | Tuned (`vs=1e-5`) | Orig (43) | 0.60 | 0.5326 | 0.6847 | 0.3042 | 0.5711 | 0.3905 | 0.7580 | 0.5155 | 0.6668 | 0.4520 | 0.3142 | 3.99 s |
| **Gaussian NB** | Calibrated (5-fold Sigmoid) | Orig (43) | 0.30 | 0.5326 | 0.6852 | 0.1923 | 0.5740 | 0.3917 | 0.7509 | 0.5148 | 0.6670 | 0.4553 | 0.1961 | 0.31 s |
| **Gaussian NB** | Comparison — PCA (90.8% var) | PCA (15) | 0.50 | 0.4692 | 0.6788 | 0.2149 | — | — | — | — | — | — | — | 0.77 s |
| **Gaussian NB** | Comparison — Supervised LDA | LDA (1) | 0.50 | 0.2571 | 0.7123 | 0.1872 | — | — | — | — | — | — | — | 1.37 s |
| **Decision Tree** | Baseline (unconstrained Gini) | Orig (43) | 0.50 | 0.4740 | 0.6203 | 0.3112 | 0.6689 | 0.4520 | 0.4723 | 0.4620 | 0.6157 | 0.3834 | 0.3159 | 0.40 s |
| **Decision Tree** | Tuned (`entropy, d=10, leaf=30, ccp=5e-4, bal.`) | Orig (43) | 0.50 | 0.5767 | 0.7399 | 0.2042 | 0.6209 | 0.4290 | **0.7834** | 0.5544 | 0.7194 | 0.5183 | 0.2104 | 7.85 s |
| **MLP Neural Net** | Baseline (`test1`, `(100,)`) | Orig (43) | 0.50 | 0.3639 | 0.7464 | 0.1753 | 0.7322 | 0.6399 | 0.2520 | 0.3616 | 0.7397 | 0.5758 | 0.1751 | 6.99 s |
| **MLP Neural Net** | Tuned (`tune1`, `(128,), relu`) | Orig (43) | 0.25 | 0.5717 | 0.7470 | 0.1772 | 0.6512 | 0.4510 | 0.7306 | 0.5577 | 0.7385 | 0.5704 | 0.1777 | 4,628.3 s *(480-grid)* |
| **XGBoost Classifier** | Baseline (13 core cols, defaults) | Orig (43) | 0.50 | 0.3884 | 0.7603 | 0.1711 | **0.7348** | **0.6405** | 0.2711 | 0.3810 | 0.7464 | 0.5821 | 0.1735 | 0.56 s |
| **XGBoost Classifier** | **Optuna TPE Tuned (13 + `Agent`, DEPLOYED)** | **Orig (127)** | **0.30** | **0.6107** | **0.7845** | **0.1636** | 0.6871 | 0.4875 | 0.7688 | **0.5966** | **0.7771** | **0.6208** | **0.1648** | 4.21 s refit *(50 trials)* |

*Note: A trivial majority-class rule ("always predict kept") achieves 69.90% accuracy with 0.000 F1, confirming why F1, ROC-AUC, PR-AUC, and Brier score govern model selection.*

### 5.2 Family-by-Family Findings & Error Dynamics

#### 1. Gaussian Naive Bayes (Milestone 1 Baseline)
- **Tuning & Calibration:** Sweeping `var_smoothing` (`1e-9` to `1e-4`) selected `1e-5`, and raising the decision threshold from `0.50 → 0.60` removed 349 validation false alarms (`3,148 → 2,799`) at a cost of 83 missed cancellations, raising Val F1 from `0.5241 → 0.5326` (**Test F1 `0.5155`**). Because Naive Bayes violates conditional independence across correlated one-hot indicators, raw probabilities are severely overconfident (**Test Brier `0.3142`**); 5-fold Sigmoid calibration (`thr=0.30`) cut Brier to **`0.1961`** while matching F1.
- **Ablation & Segment Audit:** Drop-one ablations confirmed `MarketSegment` is the largest driver (**−5.41 pp** Val F1 when removed), followed by `CustomerType` (**−1.90 pp**) and `PreviousCancellations` (**−0.17 pp**). Crucially, **95.39%** of validation false alarms (`2,670 / 2,799`) concentrated inside `Online TA` (where 85.2% of bookings were flagged vs 36.7% actual cancellations).

#### 2. Decision Tree Classifier (CART — Repo Artifact Suite)
- **Regularization & Pruning Impact:** The unconstrained Gini baseline (`max_depth=unlimited, min_samples_leaf=1`) severely overfit, yielding only `0.4620` Test F1 and `0.6157` Test ROC-AUC (`0.3159` Brier). A 15-candidate 5-fold randomized search (`artifacts/classification/decision_tree/tuned/`) combining pre-pruning (`max_depth=10, min_samples_split=25, min_samples_leaf=30`), minimal cost-complexity post-pruning (`ccp_alpha=0.0005`), `criterion="entropy"`, and `class_weight="balanced"` delivered a massive leap to **Val F1 `0.5767` / Test F1 `0.5544`**, **Test ROC-AUC `0.7194`**, and **Test Brier `0.2104`** in just **7.85 seconds** — outperforming tuned GNB by **+3.9 pp** Test F1 while producing transparent rules led by `LeadTime` (41.3% impurity importance), `MarketSegment_Online TA` (17.0%), and `PreviousCancellations` (15.8%).

#### 3. Multilayer Perceptron (MLP) Neural Network
- **Exhaustive Grid Search & Key Analytical Discovery:** Standardized inputs (`43` features) were tuned via exhaustive 5-fold `GridSearchCV` over **480 architectures** (`2,400` fits, 77.1 minutes), selecting a single hidden layer `(128,)`, `relu`, `alpha=0.001`, `learning_rate_init=0.005`, `batch_size=128`, early stopping at 33 epochs, and validation threshold **`0.25`**.
- **Threshold vs. Architecture Attribution:** Almost the entire F1 jump (`0.3616 → 0.5577` Test F1) came from **lowering the decision threshold from `0.50 → 0.25` to match the 30.1% class imbalance**, not from the 77-minute grid search. Threshold-free Test ROC-AUC was virtually identical (`0.7397` baseline vs `0.7385` tuned), and the baseline MLP at `thr=0.25` already reached `0.5738` Val F1. Nevertheless, MLP delivered dramatic probability-calibration and ranking gains over GNB (**Test Brier `0.1777` vs `0.3142`**, **Test AUC `0.7385` vs `0.6668`**) with tight Val-to-Test generalization. Permutation importances highlighted `LeadTime`, `ReservedRoomType`, `StaysInWeekNights`, `MarketSegment`, and `Meal`.

#### 4. XGBoost Classifier (Deployed Winner)
- **Stage 1 Controlled Ablations:** Holding tree capacity fixed, ablations established four disciplined choices:
  1. `gnb_exact` raw counts beat engineered ratios (`tree_rich_13`: `0.5831 vs 0.5850`).
  2. Adopting pre-booking **`Agent`** (`min_freq=10` → 127 OHE features) cleared the >0.5% adoption bar with a **+4.50% relative Val F1 leap** (`0.5850 → 0.6113`, Val AUC `0.7621 → 0.7828`); `DistributionChannel` (−0.38%) and `ArrivalDateDayOfMonth` (−0.40%) were rejected.
  3. Plain `ohe` (127 feats, Val F1 `0.6113`, Brier `0.1641`) outperformed both `native_cat` (`0.6091`) and binary `target_ohe` (`0.6060`).
  4. **Unweighted log-loss (`scale_pos_weight=1.0`) + threshold sweep** beat class reweighting (`scale_pos_weight=2.32`), which degraded Brier (`0.1641 → 0.1875`) and swept F1 (`0.6113 → 0.6087`).
- **Stage 2 Optuna TPE Optimization:** 50 Bayesian TPE trials optimizing 5-fold StratifiedKFold OOF threshold-swept F1 (with per-fold `logloss` early stopping) selected Trial #27 (`n_estimators=825, lr=0.01836, max_depth=9, min_child_weight=1.94, gamma=0.89, subsample=0.864, colsample_bytree=0.627, reg_lambda=0.16, thr=0.30`). Post-tuning checks confirmed native `binary:logistic` probabilities (**Val Brier `0.1636`**) needed no post-hoc Sigmoid/Isotonic wrapper.
- **Holdout Test Impact & Segment Error Reduction:** On `7,991` unseen bookings, `xgboost_clf/tuned` reaches **F1 `0.5966`**, **ROC-AUC `0.7771`**, **PR-AUC `0.6208`**, and **Brier `0.1648`** (`TN=3,642, FP=1,944, FN=556, TP=1,849`). Compared with deployed Milestone 1 `gaussian_nb/tuned`, it simultaneously catches **+26 more real cancellations** while eliminating **−901 false alarms** on test (and cuts `Online TA` validation false alarms by **−876**, lowering `Online TA` FAR from `80.9%` to `54.3%`). `Agent` indicators occupy **6 of the top 15 gain importances**, led by `Agent_9` (**11.5%**), `PreviousCancellations` (**6.6%**), and `CustomerType_Transient` (**3.9%**).

| Operating Threshold (`xgboost_clf/tuned`, Val) | Accuracy | Precision | Recall | F1-Score | False Alarm Rate | Recommended Hospitality Use Case |
|---:|---:|---:|---:|---:|---:|---|
| **0.20** | 64.7% | 45.4% | 85.9% | 0.5942 | 44.4% | Aggressive overbooking protection buffer |
| **0.30 (Default)** | 69.9% | 50.0% | 78.4% | **0.6107** | 33.8% | F1-optimal balanced alert policy |
| **0.35** | 71.2% | 51.5% | 73.6% | 0.6060 | 29.9% | Balanced F1 with reduced outreach cost |
| **0.45** | **74.3%** | 58.8% | 49.0% | 0.5348 | 14.8% | Peak overall accuracy / selective review |
| **0.50** | 74.0% | 63.3% | 32.1% | 0.4259 | 8.0% | High-precision retention outreach |
| **0.65** | 73.3% | **83.9%** | 13.9% | 0.2377 | **1.1%** | Automated high-confidence reconfirmation triggers |

---

## 6. Task C — Unsupervised Guest Segmentation (Clustering)

**Objective:** Partition City Hotel bookings into actionable behavioral customer segments **without using `IsCanceled` or any downstream outcome** during fitting, feature selection, or tuning. Post-hoc cancellation rates are inspected strictly *after* cluster assignments are finalized to verify operational relevance.

### 6.1 Cross-Algorithm Clustering Comparison

| Algorithm / Variant | Cohort `n` | Input & Eval Space | `k` | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Stability | Fit Time | Live `.predict()`? |
|---|---:|---|---:|---:|---:|---:|---|---:|---|
| **K-Means (`baseline_nopca`)** | 52,318 | 11 feats (incl. ADR) → 22 cols | 3 | 0.1594 | 1.9100 | 10,035.76 | High (`n_init=10`) | 0.91 s | **Yes** |
| **K-Means (`baseline_pca90`, DEPLOYED)** | 52,318 | 11 feats → 7 PCs (90.63% var) | 3 | 0.1802 | 1.7631 | **11,518.79** | Balanced (min 22.2%) | **0.49 s** | **Yes** |
| **K-Means (`tuned_pca90`, `k=2..8` sweep)** | **52,318** | **11 feats → 7 PCs (90.63% var)** | **4** | **0.1929** | **1.6391** | 10,855.12 | Balanced (min 15.7%) | 42.4 s *(7-k search)* | **Yes** |
| **Agglomerative (`baseline_nopca`)** | 6,000* | 11 feats → 21 cols (`ward/eucl`) | 3 | 0.1449 | 2.0626 | 945.21 | Deterministic | 2.59 s | No (transductive) |
| **Agglomerative (`baseline_pca90`)** | 6,000* | 11 feats → 7 PCs (90.51% var) | 3 | 0.1247 | 1.9050 | 939.39 | Deterministic | 2.13 s | No (transductive) |
| **Agglomerative (`tuned_pca90`)** | 6,000* | 11 feats → 7 PCs (`ward/eucl`, 49-grid) | 2 | **0.2261** *(seed 42)* | **1.7547** | 1,043.59 | 5-seed mean **0.1748 ± 0.0294** | 114.3 s *(search)* | No (transductive) |
| **GMM (`baseline`, PDF study)** | 53,053† | 11 feats → 7 PCs (90.46% var, `full`) | 3 | 0.1571‡ | 3.0065‡ | — | Single start (`n_init=1`) | — | Yes (probabilistic) |
| **GMM (`selected`, PDF study)** | 53,053† | **7 non-price feats → 4 PCs (97.09% var, `spherical`)** | **2** | **0.2301**‡ | **1.7273**‡ | — | 5-seed Mean ARI **0.9981** (min `0.9961`) | — | **Yes (probabilistic)** |

*\*Agglomerative uses a deterministic 6,000-row uniform subsample (`11.5%`) because full `O(n²)` pairwise distances at `n=52,318` exceed 20 GB RAM. †GMM retained zero-ADR stays (`53,053` rows). ‡GMM Silhouette (5,000-row sample, seed 42) and Davies-Bouldin are evaluated in the 21-column non-price feature space, so raw scores are not directly interchangeable with ADR-inclusive PCA-space metrics; Calinski-Harabasz scales with `n`.*

### 6.2 Algorithm Deep Dives & Discovered Guest Personas

#### 1. K-Means Clustering (Full `52,318` Paying Cohort — Baseline `k=3` & Tuned `k=4`)
- **Feature & PCA Impact:** Eleven booking-time behavioral features (`log1p` + `StandardScaler` on 5 skewed numerics, 3 binary flags, and `OneHotEncoder(min_frequency=0.01)` on `MarketSegment`, `CustomerType`, `Meal` → 22 encoded columns) were compressed via 90% PCA into **7 principal components (90.63% variance)**. PCA simultaneously improved **every** internal metric (`Silhouette +13.0%`, `DBI −7.7%`, `CH +14.8%`) and cut baseline fit time nearly in half (`0.91s → 0.49s`).
- **Multi-`k` Hyperparameter Optimization (`k = 2..8`, 90% PCA):** Sweeping `n_clusters ∈ {2, 3, 4, 5, 6, 7, 8}` (`artifacts/clustering/kmeans/tuned_pca90/`, `outputs/clustering/tables/kmeans_tuned_pca90_grid_results.csv`) strictly on unsupervised Silhouette selected **`k = 4`**, improving Silhouette by **+7.0%** (`0.1802 → 0.1929`), lowering Davies-Bouldin by **−7.0%** (`1.7631 → 1.6391`, best across all tested `k`), and cutting inertia by **−11.2%** (`208,232 → 184,857`) while keeping every cluster well-balanced (minimum share `15.7%`):

| `k` | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Inertia (SSE) ↓ | Min Cluster % |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.1886 | 1.9426 | 12,357.10 | 242,622.6 | 40.13% |
| 3 *(baseline)* | 0.1802 | 1.7631 | 11,518.79 | 208,232.1 | 22.20% |
| **4 *(tuned winner)*** | **0.1929** | **1.6391** | **10,855.12** | **184,856.5** | **15.71%** |
| 5 | 0.1890 | 1.6404 | 9,709.41 | 172,134.9 | 13.77% |
| 6 | 0.1711 | 1.6881 | 8,949.29 | 161,654.7 | 12.64% |
| 7 | 0.1675 | 1.6927 | 8,347.06 | 153,228.9 | 9.41% |
| 8 | 0.1727 | 1.6645 | 7,880.00 | 145,987.9 | 6.34% |

- **Four Tuned Guest Personas (`k = 4`, `outputs/clustering/tables/kmeans_tuned_pca90_profile.csv`):** Splitting `k=3` into `k=4` cleanly separates **high-engagement vs. low-commitment** mid/long-lead online travelers — widening the post-hoc cancellation spread from `16.1%–40.0%` (2.5×) to **`14.8%–43.2%` (2.9×)**:

| Cluster | Share (`n`) | Tuned Persona (`k = 4`) | Avg LeadTime | Avg Nights | Avg Guests | Avg ADR | Special Req. | Children / Repeat / Parking | Post-Hoc `IsCanceled` |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|
| **Cluster 0** | **30.7%** (16,041) | **Long-Lead · Low-Commitment Online TA** | **104.5 d** | **3.64** | 1.84 | **€97.57** | **0.01** | 2% kids / 1% repeat / 2% park | **43.2% (highest — 2.9× C3)** |
| **Cluster 1** | **33.7%** (17,656) | **Mid-Lead · High-Engagement Couples** | 94.8 d | 3.62 | 1.97 | €107.57 | **1.42** | 4% kids / 0% repeat / 3% park | 24.6% (low-moderate) |
| **Cluster 2** | **15.7%** (8,221) | **Premium-ADR · Family / Group Leisure** | 82.7 d | 3.27 | **3.18** | **€167.87** | 0.90 | **48% kids** / 0% repeat / 5% park | 38.0% (elevated) |
| **Cluster 3** | **19.9%** (10,400) | **Last-Minute · Short-Stay Business / Repeat** | **8.1 d** | **1.62** | 1.50 | €103.64 | 0.44 | 2% kids / **11% repeat** / **6% park** | **14.8% (lowest)** |

*(For reference, deployed `baseline_pca90` at `k = 3` groups bookings into Cluster 0: 41.5% Premium Family/Leisure at €134.12 ADR & 29.8% cancel; Cluster 1: 22.2% Short-Lead Business/Repeat at 10.6d lead & 16.1% cancel; Cluster 2: 36.3% Long-Lead Budget at 108.3d lead & 40.0% cancel.)*

#### 2. Agglomerative Hierarchical Clustering — Dendrogram & Subsample Sensitivity
- **Exhaustive 49-Config Search & Balance Guard:** Sweeping `k ∈ {2..8}` across all 7 valid `(linkage, metric)` pairs (excluding `single` linkage to prevent chaining) demonstrated a vital unsupervised pitfall: **without a minimum cluster-size constraint, the top 12 raw Silhouette scores (up to `0.5783`) all isolated 1–24 extreme outlier bookings (<0.4% of rows) with collapsed Calinski-Harabasz (~187)**. Enforcing `min_cluster_pct >= 5%` (`≥300` rows) selected **`k = 2, linkage = "ward", metric = "euclidean"`** in 7D PCA space (`Silhouette 0.2261`, `+81%` over baseline PCA `k=3`; `DBI 1.7547`; `CH 1,043.59`).
- **Stability & Profiles:** Cluster 1 (`17.8%`) isolated solo, shorter-stay, lower-ADR repeat travelers (`1.02` guests, `10%` repeat, `€96.18` ADR, **24.5% post-hoc cancel**) versus Cluster 0 (`82.2%`) multi-guest leisure stays (`2.26` guests, `12%` children, `€116.04` ADR, **32.4% cancel**). Crucially, a **5-seed subsample stability check** exposed Ward's sensitivity on overlapping tabular data: seed 42 produced an `82/18` split (`Silhouette 0.2261`), whereas seeds 101–404 consistently yielded a balanced `~55/45` split (`Silhouette 0.156–0.172`, higher CH `1,151–1,262`; 5-seed mean `0.1748 ± 0.0294`). Because Agglomerative is transductive (cannot score unseen bookings) and requires subsampling, K-Means remains the superior production choice.

#### 3. Gaussian Mixture Model (GMM) — Price-Artifact Discovery & High Stability
- **Critical Diagnostic Insight:** Evaluating GMM on the `53,053`-row cohort (retaining zero-rate stays), an exploratory 2-component spherical fit *with* `ADR` reached an apparent **Silhouette of `0.6003`**, but inspection revealed it merely isolated **813 bookings (1.53%, mean ADR €0.45, 90.41% zero-rate)** from the remaining 98.47%. Rejecting that degenerate price split, the study removed price from both model inputs and scoring space and screened **952 configurations across 10 feature sets**, refitting 22 full-cohort candidates and testing 8 finalists across 5 seeds.
- **Selected Model & Stability:** A **2-component spherical GMM** on **7 non-price planning features** compressed via PCA to **4 components (`97.09%` variance)** with `n_init=10` lifted Silhouette from `0.1571 → 0.2301` and dropped Davies-Bouldin from `3.0065 → 1.7273`, with extraordinary cross-seed stability (**Mean ARI `0.99806`**, minimum pairwise ARI `0.99609`). It separates **Cluster 0 (23.79%, 12,619 bookings)** — short-lead (`14.6`d), short-stay (`1.69` nights), small-party (`1.49` guests), high-repeat (`11.03%`) stays (post-hoc mean ADR `€101.14`) — from **Cluster 1 (76.21%, 40,434 bookings)** — advance-planned (`97.8`d), longer-stay (`3.61` nights), larger-party (`2.19` guests, `11.87%` with children), first-time (`0.37%` repeat) stays (post-hoc mean ADR `€114.90`, +€13.76/night).

![K-Means Multi-k Sweep: Silhouette and Elbow Curve](../outputs/clustering/figures/kmeans_tuned_pca90_k_sweep.png)
![Tuned K-Means 2D PCA Cluster Projection (k=4, 90% PCA)](../outputs/clustering/figures/kmeans_tuned_pca90_pca.png)
![Agglomerative Hierarchical Dendrogram (Ward/Euclidean, Last 30 Merges)](../outputs/clustering/figures/agglomerative_dendrogram.png)
![Agglomerative 2D PCA Cluster Scatter (Ward/Euclidean, k=2)](../outputs/clustering/figures/agglomerative_pca.png)

---

## 7. Dimensionality Reduction Synthesis: PCA & LDA Across All Tracks

To satisfy CSE382 §9, dimensionality reduction was fitted strictly inside training pipelines and evaluated against original feature spaces across every track:

| Track & Model | Original Space | PCA (≥90% Variance) | Supervised LDA (`C − 1 = 1`D) | Empirical Verdict |
|---|---|---|---|---|
| **Task A: Random Forest Reg.** | 96 feats → Val RMSE **€14.45** (`R² 0.865`, 81.6s) | 23 PCs (`90.27%` var) → Val RMSE **€19.71** (`R² 0.750`, 26.2s) | N/A (regression) | **Original wins decisively:** PCA cuts fit time 3× but destroys axis-aligned categorical/threshold splits (+€5.26 RMSE). |
| **Task B: Gaussian NB** | 43 feats → Val F1 **0.5241**, AUC **0.6754**, Brier **0.4088** (`thr=0.50`) | 15 PCs (`90.80%` var) → Val F1 **0.4692**, AUC **0.6788**, Brier **0.2149** | 1D (`LD1`) → Val F1 **0.2571** (`thr=0.50`), **AUC 0.7123**, **Brier 0.1872** | **Nuanced tradeoff:** Decorrelating features via PCA/LDA drastically fixes GNB's overconfidence (Brier `0.409 → 0.187`), and 1D LDA boosts ranking AUC by **+0.037**, though its F1 at fixed `0.50` cutoff drops due to class-imbalance conservatism (threshold tuning required). |
| **Task C: K-Means (`k=3` / tuned `k=4`)** | 22 feats → Sil **0.1594**, DBI **1.9100**, CH **10,035.8** (`0.91s`) | **7 PCs (`90.63%` var)** → `k=3`: Sil **0.1802**, DBI **1.7631** (`0.49s`); `k=4` tuned: Sil **0.1929**, DBI **1.6391** | N/A (unsupervised) | **PCA wins on every metric:** Denoises 15 sparse one-hot directions, lifting Silhouette +13% at `k=3` and unlocking `k=4` (`0.1929` Silhouette, `1.639` DBI). |
| **Task C: Agglomerative (`tuned`)** | 21 feats → Sil **0.1924**, DBI **2.1699**, CH **976.3** (`k=2`) | **7 PCs (`90.51%` var)** → Sil **0.2261**, DBI **1.7547**, CH **1,043.6** (`k=2`) | N/A (unsupervised) | **PCA improves tuned separation:** +17.5% Silhouette and −19.1% Davies-Bouldin vs tuned no-PCA. |
| **Task C: GMM (7 non-price)** | 7 inputs (baseline 11 → 7 PCs) | **4 PCs (`97.09%` var)** → Sil **0.2301**, DBI **1.7273**, Mean ARI **0.9981** | N/A (unsupervised) | **Compact PCA excels:** 4 uncorrelated components capture 97.1% of behavioral planning variance with near-perfect stability. |

**Cross-Track Takeaway:** Unsupervised PCA is highly beneficial for Euclidean/spherical **clustering** (removing sparse dummy noise), harmful for **tree-based regression** (obfuscating sharp room/date/agent splits), and beneficial for **probability calibration** in naive generative classifiers (`GaussianNB`), while supervised 1D LDA maximizes linear class separability (`+0.037` AUC on GNB).

---

## 8. Software Engineering, End-to-End Platform & Verification

Beyond standalone experiments, the project is engineered as a production-grade ML platform:

1. **Central Model Integration Contract (`docs/MODEL_CONTRACT.md`):** Every model registers a `ModelSpec` in `src/registry/registry.py` with picklable top-level pipeline builders (no lambdas), typed `ParamSpec` schemas, required/forbidden column contracts, and CLI options. Adding a new model automatically exposes it across all CLI subcommands and all 12 Streamlit views with zero UI code edits.
2. **Immutable Provenance & Non-Destructive Run Store (`src/registry/artifacts.py`):** Every saved bundle writes `pipeline.joblib`, `model_card.json` (recording hyperparameters, CV/val/test metrics, SHA-256 training hash, cleaning flags, sklearn/Python versions, and git commit), `cv_scores.json`, `predictions_{val,test}.csv`, `tuning_results.csv`, and diagnostic `extras/` tables, while auto-syncing the unified experiment log at `outputs/experiments/results.csv`.
3. **Unified Tuning Backend (`src/tuning/search.py`):** Supports `GridSearchCV`, `RandomizedSearchCV`, and **Optuna Bayesian TPE** (`--method optuna`) strictly on training folds with automatic validation-set threshold optimization for classifiers.
4. **Unified CLI (`main.py`, `docs/CLI_REFERENCE.md`):** Exposes both an interactive guided menu (`python main.py`) and 10 direct commands (`list-models`, `analyze`, `build-artifacts`, `train`, `tune`, `evaluate`, `cluster`, `predict`, `gui`, `menu`) with non-overwriting timestamped defaults.
5. **12-Page Streamlit ML Studio (`app/streamlit_app.py`):** Loads serialized pipelines directly from disk (zero startup retraining) across 5 navigation groups:
   - *Overview & Data:* Executive Overview, Data Explorer & EDA, Anti-Leakage Audit.
   - *Models & Comparisons:* Model Catalog & Specs, Compare Models (ROC/PR/calibration/parity/residual overlays), Tuning Lab (Optuna/Grid trial landscapes).
   - *Predict, Test & Train:* Predict Booking (instant ADR + cancellation + cluster persona + What-If simulator), Batch Predict & Evaluate (CSV/XLSX scoring with shift detection), Train Studio (non-blocking background training jobs persisted to `artifacts/user/`).
   - *Segmentation & Reduction:* Guest Segmentation (personas + Ward dendrogram), PCA & LDA Analysis.
   - *System:* Artifacts & Jobs (ZIP bundle export/import, live deployment switcher, job log inspector).
6. **Automated QA Test Suite (`tests/`):** **61 automated pytest tests** covering data pipelines (`21` tests in `test_data_pipelines.py`), run-directory safety (`12` in `test_run_dirs.py`), CLI workflows (`9` in `test_cli.py`), ML pipelines (`9` in `test_pipelines.py`), MLP (`4` in `test_mlp.py`), Agglomerative clustering (`4` in `test_agglomerative.py`), and end-to-end rendering of all 12 Streamlit pages via `AppTest` (`2` suites in `test_app_pages.py`).

---

## 9. Business Recommendations, Honest Limitations & Pre-Submission Checklist

### 9.1 Actionable Hospitality Strategy
1. **Dynamic Pricing & Rate Integrity (Task A):** Deploy `xgboost_reg/tuned` (€3.95 median error; €5.68–€7.46 MAE on core €80–€160 bookings) at booking entry to benchmark agency-quoted rates (`Agent` + `ReservedRoomType` + `TotalGuests` + calendar day), flagging mispriced group or OTA contracts before inventory locks.
2. **Tiered Cancellation Risk Controls (Task B):** Instead of a single binary cutoff that over-flags `Online TA` (54.3% FAR at `thr=0.30`), operationalize `xgboost_clf/tuned`'s calibrated probabilities (`Brier 0.1648`) into **three risk tiers**: **Low (`<0.25`)** standard confirmation; **Medium (`0.25–0.50`)** automated email/SMS reminder 14 days pre-arrival; **High (`≥0.50`, 63%–84% precision)** proactive deposit/reconfirmation policy or targeted overbooking buffer.
3. **Persona-Driven Marketing & Retention (Task C):** Pair tuned K-Means (`k=4`, `tuned_pca90`) with Task B risk scores: concentrate reconfirmation and deposit policies on **Cluster 0** (Long-Lead Low-Commitment Online TA, `0.01` special requests, **43.2% cancel**); nurture **Cluster 1** (Mid-Lead High-Engagement Couples, `1.42` requests, **24.6% cancel**) with personalized stay add-ons; upsell family/suite packages to **Cluster 2** (Premium Family/Group, **€167.87 ADR**, 48% with children); and protect loyalty & express check-in for **Cluster 3** (Last-Minute Business/Repeat, **8.1d lead**, **14.8% cancel**).

### 9.2 Honest Limitations & Future Work
- **No Post-2017 Linear Inflation Extrapolation:** Tree regressors (`xgboost_reg`, `random_forest_reg`) split on historical thresholds of `DaysSinceStart`/`ArrivalDateYear` (2015–2017) and flatten on future years without periodic retraining or a hybrid linear-trend + boosted-residual model.
- **Unmeasured Pricing Drivers & Point Estimates:** `H2.csv` lacks live hotel occupancy/remaining room inventory, competitor prices, and Lisbon event calendars — explaining €38.13 RMSE in the `€220+` luxury tail. Adding **split conformal prediction / quantile intervals** and per-booking **SHAP TreeExplainer** attributions would strengthen decision trust.
- **Static `Agent` Vocabulary Drift:** New travel agencies unseen during training route safely to `NaN`/infrequent buckets without crashing, but lose agency-specific signal until retrained.
- **Cross-Track & Ensemble Ceiling:** Future leakage-free upgrades include cross-track stacking (feeding `xgboost_reg`'s booking-time predicted ADR into `xgboost_clf`) and multi-family ensembling (XGBoost + LightGBM/CatBoost + MLP).
- **Single-Hotel Scope & Clustering Generalization:** Findings apply strictly to Lisbon City Hotel (`H2.csv`) and were not validated on Resort Hotel (`H1.csv`) or out-of-time future seasons; clustering models were selected and profiled on the same historical cohort.

### 9.3 Repository Status & Packaging Checklist

1. **K-Means Multi-`k` Tuned Run (`tuned_pca90`):** **Completed.** Executed `k ∈ {2..8}` sweep on all `52,318` bookings, saved `artifacts/clustering/kmeans/tuned_pca90/`, mirrored tables/figures into `outputs/clustering/`, and updated `outputs/experiments/results.csv`.
2. **MLP Feature Space:** Kept intentionally in **original feature space** (`test1` baseline + `tune1` 480-candidate tuned grid), matching project decision.
3. **GMM Code/Artifact Integration:** Verified across all local and remote Git branches (`origin/*`) that no `gmm` / `GaussianMixture` implementation has been committed or merged into the repository yet (`main.py` only lists `gmm` in CLI help text). The GMM study results (53,053 rows, 7 non-price features, 4 PCs, `k=2` spherical, Mean ARI `0.9981`) are incorporated in full from the standalone GMM model report PDF; once the teammate pushes/merges their GMM module into `src/clustering/models.py`, running `python main.py cluster --algorithm gmm` will automatically populate `artifacts/clustering/gmm/`.
4. **Documentation & Submission Packaging:** `README.md`, `docs/PROJECT_REPORT.md`, and `docs/PROJECT_REPORT.pdf` are synchronized with `outputs/experiments/results.csv`. Exclude `.joblib` binaries from the final submission ZIP per CSE382 §17 while retaining them locally for live demonstration (`docs/DEMO_SCRIPT.md`).

---

## 10. References & Key Artifact Index

- **Dataset Reference:** Nuno António, Ana de Almeida, and Luís Nunes. *"Hotel booking demand datasets."* **Data in Brief**, Volume 22, 2019, pp. 41–49. https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
- **Core Project Files:**
  - Unified Experiment Log: `outputs/experiments/results.csv`
  - Deployed Production Pointers: `artifacts/deployed.json`
  - Schema & Leakage Matrix: `src/data/schema.py` & `src/data/data_cleaning.py`
  - Model Registries: `src/regression/models.py`, `src/classification/models.py`, `src/classification/mlp.py`, `src/clustering/models.py`
  - Documentation: `docs/MODEL_CONTRACT.md`, `docs/CLI_REFERENCE.md`, `docs/DEMO_SCRIPT.md`, `docs/random_forest_regression.md`
