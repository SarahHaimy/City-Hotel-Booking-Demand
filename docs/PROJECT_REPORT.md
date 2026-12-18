# City Hotel Booking Demand (H2): End-to-End Machine Learning Project Report

**Institution:** Faculty of Engineering, Ain Shams University — International Credit Hours Engineering Programs (ICHEP)  
**Course:** CSE382 — Introduction to Machine Learning (End-to-End Machine Learning Project, Milestone 2)  
**Submitted to:** Dr. Mahmoud Khalil · Eng. Ahmed Nezar  
**Submitted by:** Mohab Mohamed (`24P0290`) · Giovanni Ayman (`24P0226`) · Sarah Haimy (`24P0352`) · Sama Wael Elhady (`24P0339`) · Jana Hisham (`24P0297`) · Jana Khaled (`24P0295`)  
**GitHub Repository:** https://github.com/SarahHaimy/City-Hotel-Booking-Demand (`main` commit SHA: `646b6cf`)  
**Submission Date:** December 18, 2026  
**Dataset:** Hotel Booking Demand — City Hotel (`data/H2.csv` only; Lisbon, July 1, 2015 – August 31, 2017; `79,330` raw bookings, `31` source variables; `H1.csv` never merged)  
**Core Stack:** Python 3.13+, scikit-learn 1.9.1, XGBoost 3.4.1, Optuna 5.1.0, pandas 3.1.0, NumPy 2.5.4, SciPy 1.18.1, Streamlit 1.67.0 + Plotly 7.2.0, pytest 7.4.2 (`SEED = 42` across all tracks)

---

## 1. Introduction & Executive Summary

This report documents the complete methodology, exploratory data analysis, preprocessing pipelines, anti-leakage governance, modeling experiments, dimensionality reduction studies, hyperparameter optimization, software architecture, reproducibility instructions, and operational conclusions for the **City Hotel (`H2.csv`)** end-to-end machine learning project. Across **three analytical tracks**, the team implemented, audited, tuned, and benchmarked **12 model families** (5 regressors, 4 classifiers, and 3 clustering algorithms) unified behind a central `ModelSpec` registry, a modular command-line interface (`main.py`), and a 12-page interactive Streamlit ML Studio (`app/streamlit_app.py`).

All supervised tasks operate strictly at **booking creation time** (initial Property Management System entry), enforcing programmatic zero-leakage contracts that exclude final outcomes (`ReservationStatus`, `ReservationStatusDate`), post-booking operational mutations (`AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`), and indirect outcome proxies (`DepositType` in classification and clustering).

### 1.1 Production-Deployed Winners (`artifacts/deployed.json`)

| Analytical Track | Target / Objective | Deployed Model Bundle | Selection Criterion | Validation Score | Holdout Test Score | Key Gain Over Milestone 1 Baseline |
|---|---|---|---|---|---|---|
| **Task A: ADR Regression** | Paying `ADR` (€/night, `ADR > 0`) | `regression/xgboost_reg/tuned` | Lowest Val RMSE | RMSE **€12.84**, R² **0.8937** | RMSE **€13.17**, MAE **€7.16**, MedAE **€3.95**, R² **0.8918** | **−35.5%** Test RMSE vs Tuned OLS (€20.42); **+0.1517** R² |
| **Task B: Cancellation Classification** | Binary `IsCanceled` (30.10% pos.) | `classification/xgboost_clf/tuned` | Highest Val F1 | F1 **0.6103**, AUC **0.7845**, Brier **0.1636** (`thr=0.31`) | F1 **0.5935**, AUC **0.7771**, PR-AUC **0.6208**, Brier **0.1648** | **+15.1%** rel. Test F1 vs Tuned GNB (`0.5155`); **−47.5%** Brier; **−930** test false alarms |
| **Task C: Guest Segmentation** | Unsupervised booking cohorts | `clustering/kmeans/baseline_pca90` *(deployed)*; `tuned_pca90` *(best internal)* | Unsupervised Silhouette + operational utility | Tuned (`k=4`, 7 PCs): Silhouette **0.1929**, DBI **1.6391**, Inertia **184.9k** *(Baseline `k=3`: 0.1802 / 1.7631)* | N/A (unsupervised; post-hoc cancel spread **14.8%–43.2%** tuned; **16.1%–40.0%** baseline) | Full `52,318`-row fit; **+7.0%** Silhouette & **−7.0%** DBI over baseline `k=3`; native live `.predict()` |

---

## 2. Dataset Understanding, EDA & Preprocessing

### 2.1 Source Schema & Automated EDA Findings

The dataset originates from António, de Almeida, and Nunes (*Data in Brief*, 2019) and records **79,330 raw reservations** across **31 verified source variables** for a Lisbon City Hotel (`H2.csv` exclusively; `H1.csv` is never merged) arriving between July 1, 2015 and August 31, 2017. Automated exploratory analysis (`src/eda/run_eda1.py`, `outputs/eda/`) established six foundational data quality findings:

1. **Severe Duplicate Volume (32.7% of raw rows):** After stripping whitespace padding (e.g., `'HB       '`, `'A      '`) and normalizing `"NULL"` / `""` to `NaN`, **25,902 exact duplicate rows** exist in `H2.csv` (predominantly multi-room group reservations). Retaining duplicates inflates the raw cancellation rate (`41.73%` raw vs. `30.10%–30.46%` deduplicated) and leaks identical bookings across train, validation, and test partitions.
2. **Targeted Missingness (`outputs/eda/tables/missing_values.csv`):** Exactly four source variables contain missing entries: `Company` (**75,641 / 95.35%** missing — dropped deterministically), `Agent` (**8,131 / 10.25%** — retained as nullable categorical ID `"Missing"` / `NaN`), `Country` (**24 / 0.03%** — excluded due to check-in ID asymmetry), and `Children` (**4 / 0.01%** — imputed to `0`).
3. **Anomalies & Data Errors (`outputs/eda/tables/unusual_values.csv`):**
   - **Zero guests** (`Adults + Children + Babies == 0`): `167` raw rows (`0.21%`) — invalid bookings dropped across all tracks.
   - **Zero nights stayed**: `331` raw rows (`0.42%`).
   - **Zero ADR** (`ADR == 0`): `1,208` raw rows (`1.52%`) — complimentary / house-use bookings; zero rows have `ADR < 0`.
   - **Extreme ADR outlier**: Single booking at `ADR = €5,400.00` (next highest valid rate is ~€510); filtered via `MAX_ADR = 1000.0`.
   - **Room reassignments**: `ReservedRoomType != AssignedRoomType` on `7,192` raw bookings (`9.07%`), confirming `AssignedRoomType` captures post-booking front-desk mutations.
4. **Heavy Right-Skewness (`outputs/eda/tables/numeric_summary.csv`):** `LeadTime` (mean `109.7`d, median `74.0`d, max `629`d, skew `1.39`), `ADR` (mean `€105.30`, median `€99.90`, skew `23.16`), `StaysInWeekNights` (skew `2.96`), `Children` (skew `4.34`), `PreviousCancellations` (skew `16.58`), `PreviousBookingsNotCanceled` (skew `23.12`), and `Babies` (skew `44.78`) require `log1p` compression for linear and Euclidean distance-based pipelines.
5. **Channel & Product Concentration (`outputs/eda/tables/categorical_cardinality.csv`):** `Online TA` represents `48.8%` of raw bookings, `TA/TO` `86.9%` of distribution channels, `Transient` `74.9%` of customer types, `BB` (Bed & Breakfast) `78.5%` of meals, and Room `A` `78.9%` of reserved rooms. `Agent` has `223` unique IDs led by `Agent 9` (`40.3%`).
6. **Direct Target Identity (`outputs/eda/tables/status_vs_iscanceled.csv`):** `ReservationStatus` deterministically encodes `IsCanceled` (`Canceled = 32,186` and `No-Show = 916` → `IsCanceled = 1`; `Check-Out = 46,228` → `IsCanceled = 0`; zero discrepancies).

![Target Distributions (IsCanceled and ADR)](../outputs/eda/figures/targets.png)
![ADR Patterns and Seasonality](../outputs/eda/figures/adr_patterns.png)
![Cancellation Rates by Category](../outputs/eda/figures/cancel_rate_by_category.png)

### 2.2 Stateless Cleaning Pipeline, Rename Mapping & Task-Specific Cohorts

All pre-split cleaning in `src/data/data_cleaning.py` is strictly **stateless** (no fitted statistics, scalers, or vocabularies), guaranteeing zero train-to-test leakage. All **31 verified source labels** from CSE382 §4 are preserved verbatim throughout the codebase except for one documented 1-to-1 transformation: `Babies` → `HasBabies` (binary indicator `Babies > 0`, addressing extreme skew `44.78` where >99% of values are zero). Engineered features are constructed strictly inside `Pipeline` / `ColumnTransformer` objects:
- **Regression (Task A):** `DaysSinceStart` (continuous trend from July 1, 2015), `TotalNights`, `LogTotalNights`, `WeekendShare`, `TotalGuests`, `HasChildren`, `ChildrenShare`, `ArrivalDayOfYear`, `BookingDaysSinceStart`, `HasPriorCancel`, `LogLeadTime`.
- **Classification (Task B):** `OneHotEncoder(handle_unknown="ignore")` on booking-entry categoricals; `Agent` frequency-grouped (`min_frequency=10`) inside XGBoost; `StandardScaler` inside MLP and PCA/LDA pipelines.
- **Clustering (Task C):** `TotalNights`, `WeekendShare`, `TotalGuests`, `HasChildren`, `HasParking` (`RequiredCarParkingSpaces > 0`), `log1p` + `StandardScaler` on skewed numerics, and `OneHotEncoder(min_frequency=0.01)` on `MarketSegment`, `CustomerType`, and `Meal`.

| Cleaning Step (Fixed Order) | Task A (Regression) & Task C (K-Means / Agglom.)<br/>`drop_zero_adr=True, keep_zero_nights=False` | Task B (Classification)<br/>`drop_zero_adr=False, keep_zero_nights=True` | Task C (GMM)<br/>`drop_zero_adr=False, keep_zero_nights=False` |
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

> **Why Task B keeps zero-night and zero-ADR bookings:** Dropping rows conditioned on `nights == 0 & IsCanceled == 0` uses the target outcome to define cohort membership. Setting `keep_zero_nights=True` and `drop_zero_adr=False` for Task B eliminates outcome-conditioned filtering and keeps complimentary stays inside the classifier's operational domain. Conversely, Task A intentionally scopes pricing prediction to **paying stays (`ADR > 0`)**.

### 2.3 Stratified 70 / 15 / 15 Partitioning (`SEED = 42`)

Both supervised tracks partition cleaned bookings into disjoint **70% Train / 15% Validation / 15% Holdout Test** sets stratified on `IsCanceled`:

| Supervised Track | Split Directory | Train (70%) | Validation (15%) | Holdout Test (15%) | Target Parity Across Splits |
|---|---|---:|---:|---:|---|
| **Task A (Regression)** | `data/preprocessed/` | 36,622 | 7,848 | 7,848 | `IsCanceled`: 30.46% / 30.47% / 30.47%; Mean ADR: €113.08 / €113.44 / €113.49 |
| **Task B (Classification)** | `data/bayes/` (`sha256: 9e7cbc56f0291737`) | 37,289 | 7,991 | 7,991 | `IsCanceled`: **30.10%** exact (Val & Test: 2,405 canceled / 5,586 kept) |

---

## 3. Dedicated Leakage Audit & Prediction-Point Contract

### 3.1 Stated Prediction Point
All supervised models predict strictly at **booking creation time** — the moment a reservation is first logged in the hotel PMS, prior to deposit settlement, room assignment, waitlist progression, reservation amendments, check-in ID registration, or cancellation events.

### 3.2 Complete 31-Source-Variable Governance Matrix (`src/data/schema.py`)

| Leakage / Governance Category | Exact Source Labels (`H2.csv`, all 31 columns accounted for) | Task A (ADR) | Task B (Cancel) | Task C (Cluster) | Booking-Point Justification |
|---|---|---|---|---|---|
| **Direct Outcome Leakage (2)** | `ReservationStatus`, `ReservationStatusDate` | Forbidden | Forbidden | Forbidden | 1-to-1 encoding of final status (`Canceled`/`No-Show`/`Check-Out`) and resolution timestamp. |
| **Cross-Task Target Outcome (1)** | `IsCanceled` | Forbidden | **Target** | Forbidden *(post-hoc check only)* | Future cancellation event; strictly excluded from ADR inputs and unsupervised fitting/tuning. |
| **Post-Booking Operational Mutations (3)** | `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList` | Forbidden | Forbidden | Forbidden | Mutated by front-desk upgrades, guest amendments, or waitlist clearing after initial PMS entry. |
| **Indirect Outcome Proxy (1)** | `DepositType` | Used *(OLS, ElasticNet, KNN, XGBoost)*; Withheld *(RF)* | **Forbidden** | **Forbidden** | In H2 PMS exports, `"Non Refund"` exhibits **99.8% cancellation** (12,868 rows) due to post-hoc fee/group billing semantics — severe indirect leakage for cancellation and clustering. |
| **Structural Sparse Drop (1)** | `Company` | Excluded | Excluded | Excluded | 95.35% missing in `H2.csv`; removed deterministically in `clean_data()`. |
| **Check-In Asymmetry / Mutable / Collinear (5)** | `Country`, `ArrivalDateWeekNumber`, `TotalOfSpecialRequests`, `RequiredCarParkingSpaces`, `Babies` *(→ `HasBabies`)* | Excluded | Excluded | `SpecialRequests`, `HasParking`, `HasBabies` used *(behavioral)* | `Country` suffers check-in ID missingness bias; `TotalOfSpecialRequests` & parking can be modified post-booking so excluded from strict booking-entry supervised models; `WeekNumber` is collinear with Month+Day. |
| **Price & Year Generalization (4)** | `ADR`, `ArrivalDateYear`, `ArrivalDateDayOfMonth`, `DistributionChannel` | `ADR` = **Target**; Year/Day/Channel **Used** | Excluded | `ADR` used in K-Means/Agglom.; **Excluded in GMM** | `ADR` excluded from Task B so cancellation scoring does not depend on unknown pricing; `ArrivalDateYear` excluded from Tasks B/C to preserve cross-year generalization. |
| **Core Pre-Booking Predictors (14)** | `LeadTime`, `ArrivalDateMonth`, `StaysInWeekNights`, `StaysInWeekendNights`, `Adults`, `Children`, `Meal`, `MarketSegment`, `ReservedRoomType`, `CustomerType`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `Agent` | 17 cols *(16 in RF)*; excludes `PrevBookingsNotCanceled` | 13 core cols *(GNB, DT, MLP)*; **13 + `Agent`** *(XGBoost)* | Engineered into 11 *(K-Means/Agglom.)* or 7 non-price *(GMM)* features | Known verbatim at reservation entry or reflect completed historical stays strictly preceding the current booking. |

### 3.3 Separation of Preprocessing, Feature Engineering, PCA/LDA, Tuning & Evaluation
1. **Runtime Leakage Assertions:** Every training entry point asserts `set(required_inputs) & set(forbidden_inputs) == ∅` (`TASK_FORBIDDEN_COLUMNS` in `src/data/schema.py`); XGBoost feature modules verify `assert_no_leakage()` on every generated feature; clustering pipelines assert `FORBIDDEN & set(cols) == ∅`; and MLP permutation checks confirmed **exact `0.0`** importance on all 17 excluded columns.
2. **Pipeline-Internal Fitting:** Imputers, `StandardScaler`, `OneHotEncoder`, target encoders, PCA, and LDA reside strictly inside `sklearn.pipeline.Pipeline` objects fit exclusively on `X_train` (and independently inside each CV fold during `GridSearchCV` / `RandomizedSearchCV` / Optuna CV).
3. **Holdout Test Isolation:** All ablations, hyperparameter searches, and decision-threshold sweeps were performed strictly on `train` / `val`. `test.csv` was evaluated only once configurations were frozen.

> **Benchmark Context:** Public Kaggle notebooks on Hotel Booking Demand routinely report 0.85–0.90 F1 by retaining `DepositType` (>99% `"Non Refund"` cancel artifact), post-booking `BookingChanges`/`AssignedRoomType`/`TotalOfSpecialRequests`, and undeduplicated rows (leaking identical group bookings across train and test). Under strict deduplicated booking-creation inputs, two identical bookings legitimately face unobserved guest life disruptions — placing **~0.60–0.62 F1** and **~0.78–0.79 ROC-AUC** near the true single-model Bayes ceiling.

---

## 4. Task A — ADR Regression

**Objective:** Predict Average Daily Rate (`ADR`, EUR/night) for paying City Hotel reservations (`n = 52,318`: `36,622` train / `7,848` val / `7,848` test). **Selection Criterion:** Lowest Validation RMSE on the original EUR ADR scale.

### 4.1 Cross-Family Regression Comparison

| Model Family | Variant | Space / Feats | CV RMSE (5-Fold) | Val MAE | Val RMSE | Val R² | Test MAE | Test MedAE | Test RMSE | Test R² | Fit / Tune Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Linear Regression (OLS)** | Baseline (`raw ADR, amf=50`) | Original (99) | €20.94 ± 0.34 | €14.79 | €20.83 | 0.7201 | €14.62 | €11.15 | €20.94 | 0.7269 | 1.26 s |
| **Linear Regression (OLS)** | Variant Selected (`log1p, amf=10`) | Original (141) | €20.40 ± 0.32 | €13.98 | €20.23 | 0.7361 | €13.84 | €10.09 | €20.42 | 0.7401 | 1.43 s |
| **ElasticNet (L1+L2)** | Baseline (`α=1e-3, l1=0.5, amf=10`) | Original (141) | €21.00 ± 0.26 | €14.54 | €20.93 | 0.7175 | €14.48 | €10.74 | €21.13 | 0.7219 | 0.51 s |
| **ElasticNet (L1+L2)** | Tuned (`α=2e-5, l1=0.05, amf=1`) | Original (260; 240 active) | €20.31 ± 0.27 | €13.92 | €20.16 | 0.7379 | €13.76 | €10.03 | €20.26 | 0.7442 | 173.9 s *(90-grid)* |
| **KNN Regressor** | Baseline (`k=5, uniform, euclidean`) | Original (141) | €22.09 ± 0.37 | €13.82 | €21.73 | 0.6954 | €13.69 | €8.74 | €21.78 | 0.7044 | 0.71 s |
| **KNN Regressor** | Tuned (`k=9, distance, manhattan`) | Original (141) | €20.54 ± 0.41 | €12.21 | €20.19 | 0.7370 | €12.10 | €7.19 | €20.20 | 0.7457 | 96.3 s *(15-rand)* |
| **KNN Regressor** | Baseline + PCA (90.12% var) | PCA (23 PCs) | €25.22 ± 0.46 | €16.40 | €25.23 | 0.5895 | €16.42 | €10.77 | €25.31 | 0.6007 | 0.64 s |
| **KNN Regressor** | Tuned + PCA (90.12% var) | PCA (23 PCs) | €23.08 ± 0.53 | €13.98 | €22.75 | 0.6662 | €14.08 | €8.71 | €23.09 | 0.6678 | 52.2 s *(15-rand)* |
| **Random Forest** | Baseline (`100 trees, max_feat=1.0`)* | Original (96) | €16.00 ± 0.13† | €8.15 | €14.69 | 0.8608 | €8.10 | €4.22 | €15.02 | 0.8594 | 20.0 s |
| **Random Forest** | Tuned (`200 trees, max_feat=0.7`)* | Original (96) | €15.64 ± 0.14† | €8.05 | €14.45 | 0.8654 | €8.01 | €4.24 | €14.75 | 0.8645 | 33.5 s |
| **Random Forest** | Tuned + PCA (90.27% var)* | PCA (23 PCs) | €20.60 ± 0.20† | €12.54 | €19.71 | 0.7495 | €12.49 | €7.93 | €20.09 | 0.7486 | 9.9 s |
| **XGBoost Regressor** | Baseline (untuned defaults) | Original (127 OHE) | €15.63 ± 0.39 | €9.55 | €14.77 | 0.8594 | €9.36 | €6.24 | €14.87 | 0.8622 | 1.27 s |
| **XGBoost Regressor** | **Optuna TPE Tuned (DEPLOYED)** | **Native Cat (28)** | **€13.75 ± 0.40** | **€7.26** | **€12.84** | **0.8937** | **€7.16** | **€3.95** | **€13.17** | **0.8918** | 9.75 s refit *(50 trials)* |

*\*Random Forest strictly withholds `DepositType` (16 source cols vs 17 in OLS/ElasticNet/KNN/XGBoost). †Random Forest CV uses 3 folds in `outputs/experiments/results.csv`; all other regression models use 5-fold CV.*

### 4.2 Family-by-Family Analysis

#### 4.2.1 Linear Regression (OLS) — 480-Combination Feature Strategy Study
Because plain OLS has no regularization hyperparameters, an exhaustive **480-combination Cartesian grid** (`2 target × 3 outlier × 2 seasonality × 2 nights × 5 agent_min_freq × 4 flags`) was evaluated (`src/regression/linear_regression/`). An additive variance decomposition across all 480 runs explained **96.7%** of validation RMSE variation: `log1p(ADR)` target transformation accounted for **43.0%**, `agent_min_frequency` **24.3%**, outlier filtering **17.2%** (harmful `IQR 1.5` trimming), seasonality **10.6%** (month OHE outperforming Fourier harmonics), guest flags **1.6%**, and night encoding **0.0%**. The selected strategy (`log1p(ADR)`, no outlier filter, month OHE, `log_share` nights, `agent_min_frequency=10`, repeated-guest flag; 141 features) reduced Test RMSE from **€20.94 to €20.42** (−2.4%) and MAE from **€14.62 to €13.84** (−5.3%), winning **100%** of 3,000 paired bootstrap resamples (95% CI `[0.302, 0.729]`). Learned coefficients confirmed strong seasonality (**September +23%**, **May +16%** vs. **January −19%**, **February −17%**), annual trend (**+8.9% per SD** of `DaysSinceStart`), early-booking discount (**−7.3% per SD** of `log(LeadTime)`), and repeat-guest discount (**−13.5%**).

#### 4.2.2 ElasticNet (L1 + L2) — Regularized Linear Ceiling
Built atop OLS's winning feature pipeline (`src/regression/elasticNet/`), a **90-combination 5-fold CV grid** swept `alpha ∈ [2e-5, 1e-3]`, `l1_ratio ∈ [0.05, 1.00]`, and `agent_min_frequency ∈ {1, 5, 10}` with Gram precomputation (`precompute=True`, ~1,500× speedup). Heavy baseline regularization (`alpha=1e-3, l1_ratio=0.50`) over-pruned 90/141 features and worsened Test RMSE to **€21.13**. Light Ridge-leaning regularization (`alpha=2e-5, l1_ratio=0.05`) unlocked **`agent_min_frequency=1`** (260 features, 240 active / 7.69% sparsity), improving Test RMSE to **€20.26** (`R² 0.7442`, `MAE €13.76`, 100% bootstrap win rate). Both OLS and ElasticNet missed 19 of the same top-20 extreme bookings (worst 5% of rows carry ~53% of squared error), confirming additive linear models plateau near **~€20 RMSE**.

#### 4.2.3 K-Nearest Neighbors (KNN) Regressor — Local Non-Parametric Baseline & PCA Study
Implemented in `src/regression/knn/` reusing OLS's 141-feature leakage-free contract inside `TransformedTargetRegressor(log1p)`, baseline KNN (`k=5, uniform, euclidean`) achieved **Test RMSE €21.78** (`R² 0.7044`, `MedAE €8.74`). A **15-candidate 5-fold randomized search** selected **`k=9, weights="distance", metric="manhattan"`** (all top-4 candidates used distance-weighted Manhattan), reducing Test RMSE by **7.2%** to **€20.20** (`MAE €12.10`, `MedAE €7.19`, `R² 0.7457`) — slightly edging out Tuned ElasticNet on RMSE and sharply cutting median error (`€7.19` vs. `€10.03`). Compressing to 90% PCA (23 PCs, `90.12%` var) nearly halved tuning time (`96.3s → 52.2s`) but increased tuned Test RMSE to **€23.09** (`+€2.89`), showing that dropping ~9.9% tail variance blurs rare `Agent` and room-tier neighbor distinctions.

#### 4.2.4 Random Forest Regressor — Breaking the Linear Ceiling Without `DepositType`
Implemented in `src/regression/random_forest/` on a stricter 16-column input contract (excluding `DepositType`), Random Forest tuning compared tree counts (`100–200`), `max_depth` (`12, 16, None`), `min_samples_leaf` (`1, 2, 4`), and `max_features` (`1.0, 0.7`). Expanding to **200 unrestricted trees** with **`max_features=0.7`** lowered Val RMSE from `€14.69` to `€14.45` and achieved **Test RMSE €14.75**, **MAE €8.01**, **MedAE €4.24**, and **R² 0.8645** — cutting Test RMSE by **27.8%** vs. Tuned OLS even without `DepositType`. Half of all test errors lay within €4.24 and 90% within €18.84. Applying 90% PCA (23 PCs) degraded Test RMSE to **€20.09** (`R² 0.7486`), proving orthogonal linear projections degrade axis-aligned tree splits.

#### 4.2.5 XGBoost Regressor (Deployed Winner) — Stage 1 Ablations & Stage 2 Optuna TPE
Using the exact same 17 booking-time columns as OLS (`src/regression/xgboost_reg/`), Stage 1 ablations improved Val RMSE step-by-step: untuned defaults (`127 OHE`, **€14.77**) → `tree_rich` calendar & party ratios (**€14.34**) → XGBoost `native_cat` categorical partitioning (`28` compact features, **€13.91**). Unlike OLS, `log1p(ADR)` *degraded* XGBoost by **+€0.82 Val RMSE** (`€14.73 vs €13.91`) due to Jensen retransformation bias; raw EUR `reg:squarederror` won decisively. Stage 2 **50-trial Optuna Bayesian TPE** (5-fold CV with 40-round early stopping) selected Trial #45 (`n_estimators=1322, lr=0.03652, max_depth=9, min_child_weight=1.125, gamma=1.482, subsample=0.836, colsample_bytree=0.762, reg_lambda=11.93, max_cat_threshold=24`), delivering **Val RMSE €12.84 (`R² 0.8937`)** and **Holdout Test RMSE €13.17**, **MAE €7.16**, **MedAE €3.95**, and **R² 0.8918**. Top gain drivers are `ReservedRoomType` (**23.7%**), engineered `TotalGuests` (**22.9%**), `ArrivalDateYear` (**11.1%**), `Meal` (**6.4%**), and `Agent` (**4.3%**). Relative to Tuned OLS, XGBoost cuts test RMSE by **−58.5%** in `Groups` (`€30.73 → €12.75`), **−42.9%** in `Online TA` (`€18.01 → €10.28`), and **−51.1%** in the `€160–€220` tier (`€34.32 → €16.78`).

![OLS vs XGBoost Validation and Holdout Test RMSE and R2](../outputs/regression/xgboost_reg/tuned/model_comparison_ols_vs_xgb.png)
![XGBoost Regressor Optuna Optimization History](../outputs/regression/xgboost_reg/tuned/optuna_optimization_history.png)
![XGBoost Tuned Holdout Test Predicted vs Actual ADR](../outputs/regression/xgboost_reg/tuned/test_predicted_vs_actual.png)
![XGBoost Tuned Top 15 Gain Feature Importances](../outputs/regression/xgboost_reg/tuned/feature_importances_top15.png)

---

## 5. Task B — Cancellation Classification

**Objective:** Predict binary booking cancellation (`IsCanceled = 1`, base rate **30.10%**) strictly from booking-creation inputs (`n = 53,271`: `37,289` train / `7,991` val / `7,991` test; `data/bayes/`). **Selection Criterion:** Highest Validation F1-score, audited alongside threshold-free ROC-AUC, PR-AUC, Brier calibration score, and holdout test confusion matrices.

### 5.1 Cross-Family Classification Comparison

| Model Family | Variant | Space / Feats | Thr | 5-Fold CV F1* | Val F1 | Val AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC | Test PR-AUC | Test Brier | Train Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gaussian NB** | Baseline (`vs=1e-9`) | Orig (43) | 0.50 | 0.5156 ± 0.004 | 0.5241 | 0.6754 | 0.5382 | 0.3740 | 0.7929 | 0.5083 | 0.6613 | 0.4352 | 0.4194 | 0.13 s |
| **Gaussian NB** | Tuned (`vs=1e-5`) | Orig (43) | 0.60 | 0.5185 ± 0.004 | 0.5326 | 0.6847 | 0.5711 | 0.3905 | 0.7580 | 0.5155 | 0.6668 | 0.4520 | 0.3142 | 3.99 s |
| **Gaussian NB** | Calibrated (5-fold Sigmoid) | Orig (43) | 0.30 | — | 0.5326 | 0.6852 | 0.5740 | 0.3917 | 0.7509 | 0.5148 | 0.6670 | 0.4553 | 0.1961 | 0.31 s |
| **Gaussian NB** | PCA (90.80%) / LDA (1D) | PCA (15) / LDA (1) | 0.50 | 0.442 / 0.264† | 0.4692 / 0.2571 | 0.6788 / 0.7123 | — | — | — | — | — | — | — | 0.77 / 1.37 s |
| **Decision Tree** | Baseline (unconstrained Gini) | Orig (43) | 0.50 | 0.4584 ± 0.010 | 0.4740 | 0.6203 | 0.6689 | 0.4520 | 0.4723 | 0.4620 | 0.6157 | 0.3834 | 0.3159 | 0.40 s |
| **Decision Tree** | Tuned (`entropy, d=10, leaf=30, ccp=5e-4, bal.`) | Orig (43) | 0.50 | **0.5604 ± 0.005** | 0.5767 | 0.7399 | 0.6209 | 0.4290 | 0.7834 | 0.5544 | 0.7194 | 0.5183 | 0.2104 | 7.85 s |
| **MLP Neural Net** | Baseline (`(100,), relu`) | Orig (43) | 0.50 | 0.3418 ± 0.013 | 0.3639 | 0.7464 | 0.7322 | 0.6399 | 0.2520 | 0.3616 | 0.7397 | 0.5758 | 0.1751 | 3.69 s |
| **MLP Neural Net** | Tuned (`(128, 64, 32), tanh`) | Orig (43) | 0.25 | 0.3852 ± 0.022 | 0.5714 | 0.7481 | 0.6286 | 0.4354 | **0.7888** | 0.5611 | 0.7419 | 0.5787 | 0.1751 | 169.0 s |
| **MLP Neural Net** | Tuned + PCA (90.80%) / LDA (1D) | PCA (15) / LDA (1) | 0.30 / 0.25 | 0.323 / 0.222 | 0.5707 / 0.5520 | 0.7483 / 0.7123 | — | — | — | — | — | — | — | 7.45 / 6.03 s |
| **XGBoost Classifier** | Baseline (13 core cols, defaults) | Orig (43) | 0.50 | 0.3810 ± 0.005 | 0.3884 | 0.7603 | **0.7348** | **0.6405** | 0.2711 | 0.3810 | 0.7464 | 0.5821 | 0.1735 | 0.56 s |
| **XGBoost Classifier** | **Optuna TPE Tuned (13 + `Agent`, DEPLOYED)** | **Orig (127)** | **0.31** | 0.4319 ± 0.004 *(OOF swept: **0.6016**)* | **0.6103** | **0.7845** | 0.6875 | 0.4877 | 0.7580 | **0.5935** | **0.7771** | **0.6208** | **0.1648** | 2.48 s refit *(50 trials)* |

*\*Standard `cv_scores.json` computes 5-fold CV F1 at fixed threshold `0.50`; because MLP and XGBoost emit well-calibrated probabilities centered around the 30.1% positive prior, sweeping the validation threshold to `0.25` (MLP) and `0.31` (XGBoost) unlocks their full F1 performance (XGBoost 5-fold Optuna OOF swept F1 = `0.6016`). †GNB PCA/LDA comparison bundles used 2-fold CV.*

### 5.2 Holdout Test Confusion Matrices (`n = 7,991`: `5,586` Kept / `2,405` Canceled)

| Classification Model & Variant | Threshold | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) | False Alarm Rate (FPR) | Operational Reading |
|---|---:|---:|---:|---:|---:|---:|---|
| **Gaussian NB — Baseline** | 0.50 | 2,394 | 3,192 | 498 | 1,907 | 57.1% | Excessive false alarms (>57% of kept stays flagged) |
| **Gaussian NB — Tuned** | 0.60 | 2,741 | 2,845 | 582 | 1,823 | 50.9% | Milestone 1 benchmark; heavy `Online TA` false positives |
| **Gaussian NB — Calibrated** | 0.30 | 2,781 | 2,805 | 599 | 1,806 | 50.2% | Fixes Brier (`0.314 → 0.196`) with near-identical boundary |
| **Decision Tree — Baseline** | 0.50 | 4,209 | 1,377 | 1,269 | 1,136 | 24.7% | Overfit unconstrained tree; misses >52% of cancellations |
| **Decision Tree — Tuned** | 0.50 | 3,078 | 2,508 | 521 | 1,884 | 44.9% | Balanced pruning boosts recall to 78.3% (+9.2 pp F1) |
| **MLP Neural Net — Baseline** | 0.50 | 5,245 | 341 | 1,799 | 606 | 6.1% | High precision (64.0%) but misses 74.8% of cancellations |
| **MLP Neural Net — Tuned** | 0.25 | 3,126 | 2,460 | **508** | **1,897** | 44.0% | Highest tuned recall (78.9%), well-calibrated (`Brier 0.175`) |
| **XGBoost — Baseline** | 0.50 | 5,220 | 366 | 1,753 | 652 | 6.6% | Conservative cutoff at 0.50; strong ranking (`AUC 0.746`) |
| **XGBoost — Tuned (DEPLOYED)** | **0.31** | **3,671** | **1,915** | 582 | 1,823 | **34.3%** | **Matches Tuned GNB's 1,823 caught cancellations with −930 fewer false alarms** |

### 5.3 Family-by-Family Findings & Threshold Operating Policies

1. **Gaussian Naive Bayes (`src/classification/gaussian_nb_*`):** Sweeping `var_smoothing` selected `1e-5` (`thr=0.60`, Test F1 `0.5155`). Because one-hot indicators violate conditional independence, raw probabilities are overconfident (`Test Brier 0.3142`); 5-fold Sigmoid calibration (`thr=0.30`) lowered Test Brier to `0.1961`. Drop-one ablations ranked `MarketSegment` (**−5.41 pp** Val F1) and `CustomerType` (**−1.90 pp**) highest, while **95.39%** of validation false alarms (`2,670 / 2,799`) fell inside `Online TA`.
2. **Decision Tree Classifier (`src/classification/decision_tree_*`):** Constraining the overfit Gini baseline (`Test F1 0.4620`, `AUC 0.6157`) via a 15-candidate 5-fold randomized search (`criterion="entropy", max_depth=10, min_samples_split=25, min_samples_leaf=30, ccp_alpha=5e-4, class_weight="balanced"`) jumped performance to **Val F1 `0.5767` / Test F1 `0.5544`**, **Test AUC `0.7194`**, and **Test Brier `0.2104`** in `7.85s`, driven by `LeadTime` (`41.3%`), `MarketSegment_Online TA` (`17.0%`), and `PreviousCancellations` (`15.8%`).
3. **Multilayer Perceptron (`src/classification/mlp.py`):** Standardizing the 43 features and running a 12-candidate 5-fold randomized search selected **`(128, 64, 32)`, `tanh`, `alpha=1e-5`, `lr=1e-3`, `batch_size=256`** at validation threshold **`0.25`**, achieving **Test F1 `0.5611`**, **Recall `0.7888`**, **ROC-AUC `0.7419`**, **PR-AUC `0.5787`**, and **Brier `0.1751`**. Evaluating on reduced spaces confirmed **90% PCA (`15` PCs, `thr=0.30`) matches full-space accuracy** (`Val F1 0.5707`, `AUC 0.7483`, `Brier 0.1744`) while **1D LDA (`thr=0.25`) retains `0.5520` Val F1** (`AUC 0.7123`).
4. **XGBoost Classifier (Deployed Winner, `src/classification/xgboost_clf/`):** Controlled Stage 1 ablations proved that adding pre-booking **`Agent`** (`min_freq=10` → 127 OHE features) lifted Val F1 by **+4.50% relative** (`0.5850 → 0.6113`, Val AUC `0.7621 → 0.7828`), while `DistributionChannel` (−0.38%) and `ArrivalDateDayOfMonth` (−0.40%) were rejected; plain `ohe` beat `native_cat` and `target_ohe`; and unweighted log-loss (`scale_pos_weight=1.0`) + threshold sweep preserved calibration (`Brier 0.1641 vs 0.1875`). Stage 2 **50-trial Optuna TPE** selected Trial #27 (`n_estimators=825, lr=0.01836, max_depth=9, min_child_weight=1.94, gamma=0.89, subsample=0.864, colsample_bytree=0.627, reg_lambda=0.16, thr=0.31`), reaching **Val F1 `0.6103` (`AUC 0.7845`, `Brier 0.1636`)** and **Test F1 `0.5935` (`AUC 0.7771`, `PR-AUC 0.6208`, `Brier 0.1648`)**, slashing `Online TA` validation false alarms by **−909** (`80.9% → 53.3%` FAR).

![MLP Validation ROC Comparison Across Original, PCA 90%, and LDA 1D](../outputs/classification/mlp/figures/roc_val_all_variants.png)

| Operating Threshold (`xgboost_clf/tuned`, Val) | Accuracy | Precision | Recall | F1-Score | False Alarm Rate | Recommended Hospitality Policy |
|---:|---:|---:|---:|---:|---:|---|
| **0.20** | 64.7% | 45.4% | 85.9% | 0.5942 | 44.4% | Aggressive overbooking protection buffer |
| **0.30 / 0.31 (Deployed)** | 69.9% | 50.0% | 78.4% | **0.6107** | 33.8% | F1-optimal balanced alert policy |
| **0.35** | 71.2% | 51.5% | 73.6% | 0.6060 | 29.9% | Balanced F1 with lower guest outreach volume |
| **0.45** | **74.3%** | 58.8% | 49.0% | 0.5348 | 14.8% | Peak overall accuracy / selective review |
| **0.50** | 74.0% | 63.3% | 32.1% | 0.4259 | 8.0% | High-precision retention outreach |
| **0.65** | 73.3% | **83.9%** | 13.9% | 0.2377 | **1.1%** | Automated high-confidence reconfirmation triggers |

---

## 6. Task C — Unsupervised Guest Segmentation (Clustering)

**Objective:** Discover natural City Hotel booking segments **without exposing `IsCanceled` or any post-booking outcome** during fitting, feature selection, or parameter tuning. Post-hoc cancellation rates are checked strictly *after* cluster assignments are frozen to evaluate business utility.

### 6.1 Cross-Algorithm Clustering Comparison

| Algorithm / Variant | Cohort `n` | Input & Evaluation Space | `k` | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Stability | Fit / Search Time | Live `.predict()`? |
|---|---:|---|---:|---:|---:|---:|---|---:|---|
| **K-Means (`baseline_nopca`)** | 52,318 | 11 feats (incl. ADR) → 22 cols | 3 | 0.1594 | 1.9100 | 10,035.76 | High (`n_init=10`) | 0.91 s | **Yes** |
| **K-Means (`baseline_pca90`, DEPLOYED)** | 52,318 | 11 feats → 7 PCs (90.63% var) | 3 | 0.1802 | 1.7631 | **11,518.79** | Balanced (min 22.2%) | **0.49 s** | **Yes** |
| **K-Means (`tuned_pca90`, `k=2..8`)** | **52,318** | **11 feats → 7 PCs (90.63% var)** | **4** | **0.1929** | **1.6391** | 10,855.12 | Balanced (min 15.7%) | 42.4 s *(7-k search)* | **Yes** |
| **Agglomerative (`baseline_nopca`)** | 6,000* | 11 feats → 21 cols (`ward/eucl`) | 3 | 0.1449 | 2.0626 | 945.21 | Deterministic | 2.59 s | No (transductive) |
| **Agglomerative (`baseline_pca90`)** | 6,000* | 11 feats → 7 PCs (90.51% var) | 3 | 0.1247 | 1.9050 | 939.39 | Deterministic | 2.13 s | No (transductive) |
| **Agglomerative (`tuned_pca90`)** | 6,000* | 11 feats → 7 PCs (`ward/eucl`, 49-grid) | 2 | **0.2261** *(seed 42)* | **1.7547** | 1,043.59 | 5-seed mean **0.1748 ± 0.0294** | 114.3 s *(search)* | No (transductive) |
| **GMM (`baseline`)** | 53,053† | 11 feats → 7 PCs (90.46% var, `full`) | 3 | 0.1571‡ | 3.0065‡ | — | Single start (`n_init=1`) | — | Yes (probabilistic) |
| **GMM (`selected`)** | 53,053† | **7 non-price → 4 PCs (97.09% var, `spherical`)** | **2** | **0.2301**‡ | **1.7273**‡ | — | 5-seed Mean ARI **0.9981** (min `0.9961`) | — | **Yes (probabilistic)** |

*\*Agglomerative uses a deterministic 6,000-row uniform subsample (`11.5%`, seed 42) because full `O(n²)` pairwise distances at `n=52,318` exceed 20 GB RAM. †GMM retains zero-ADR stays (`53,053` rows). ‡GMM Silhouette (5,000-row sample, seed 42) and Davies-Bouldin are computed in the 21-column non-price feature space; Calinski-Harabasz scales with `n`.*

### 6.2 Algorithm Deep Dives & Discovered Guest Personas

1. **K-Means Clustering (Full `52,318` Paying Cohort — Baseline `k=3` & Tuned `k=4`):** Compressing 22 scaled/encoded features into **7 PCs (`90.63%` variance)** improved every internal baseline metric (`Silhouette +13.0%`, `DBI −7.7%`, `CH +14.8%`) and halved fit time (`0.91s → 0.49s`). Sweeping `k ∈ {2..8}` strictly on unsupervised Silhouette selected **`k = 4`** (`Silhouette 0.1929`, `DBI 1.6391`, `CH 10,855.12`, `Inertia 184,856.5`, min cluster `15.71%`), expanding post-hoc cancellation separation from `16.1%–40.0%` (`k=3`) to **`14.8%–43.2%` (2.9× spread)**:

| Cluster | Share (`n`) | Tuned Persona (`k = 4`, 7 PCs) | Avg LeadTime | Avg Nights | Avg Guests | Avg ADR | Special Req. | Children / Repeat / Parking | Post-Hoc `IsCanceled` |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|
| **Cluster 0** | **30.7%** (16,041) | **Long-Lead · Low-Commitment Online TA** | **104.5 d** | **3.64** | 1.84 | **€97.57** | **0.01** | 2% kids / 1% repeat / 2% park | **43.2% (highest — 2.9× C3)** |
| **Cluster 1** | **33.7%** (17,656) | **Mid-Lead · High-Engagement Couples** | 94.8 d | 3.62 | 1.97 | €107.57 | **1.42** | 4% kids / 0% repeat / 3% park | 24.6% (low-moderate) |
| **Cluster 2** | **15.7%** (8,221) | **Premium-ADR · Family / Group Leisure** | 82.7 d | 3.27 | **3.18** | **€167.87** | 0.90 | **48% kids** / 0% repeat / 5% park | 38.0% (elevated) |
| **Cluster 3** | **19.9%** (10,400) | **Last-Minute · Short-Stay Business / Repeat** | **8.1 d** | **1.62** | 1.50 | €103.64 | 0.44 | 2% kids / **11% repeat** / **6% park** | **14.8% (lowest)** |

2. **Agglomerative Hierarchical Clustering (`n = 6,000` Subsample):** Searching 49 valid `(k, linkage, metric)` combinations demonstrated that unconstrained raw Silhouette (up to `0.5783`) degenerately isolates 1–24 outlier rows (<0.4%). Enforcing `min_cluster_pct >= 5%` selected **`k = 2, linkage="ward", metric="euclidean"`** in 7D PCA space (`Silhouette 0.2261`, `DBI 1.7547`, `CH 1,043.6`), separating solo shorter-stay repeat travelers (`17.8%`, `1.02` guests, `10%` repeat, `24.5%` cancel) from multi-guest leisure (`82.2%`, `2.26` guests, `32.4%` cancel). A 5-seed stability check revealed Ward subsample sensitivity (`5-seed mean 0.1748 ± 0.0294`), reinforcing K-Means for live `.predict()` deployment.
3. **Gaussian Mixture Model (GMM, Full `53,053` Cohort):** An initial 2-component spherical fit *including* `ADR` produced a misleading `0.6003` Silhouette by isolating only `813` zero-rate bookings (`1.53%`, `90.41%` zero-ADR). Removing price from both inputs and evaluation and screening **952 configurations across 10 feature sets** selected a **2-component spherical GMM** on **7 non-price planning features → 4 PCs (`97.09%` variance, `n_init=10`)**, improving Silhouette `0.1571 → 0.2301` and DBI `3.0065 → 1.7273` with near-perfect stability (**5-seed Mean ARI `0.9981`**, min `0.9961`). Cluster 0 (`23.79%`, `12,619` stays) captures short-lead (`14.6`d), short-stay (`1.69` nights), high-repeat (`11.03%`) travelers (`€101.14` post-hoc ADR), while Cluster 1 (`76.21%`, `40,434` stays) captures advance-planned (`97.8`d), longer (`3.61` nights), larger-party (`2.19` guests, `11.87%` with children) first-time travelers (`€114.90` post-hoc ADR).

![K-Means Multi-k Sweep: Silhouette and Elbow Curve](../outputs/clustering/figures/kmeans_tuned_pca90_k_sweep.png)
![Tuned K-Means 2D PCA Cluster Projection (k=4, 90% PCA)](../outputs/clustering/figures/kmeans_tuned_pca90_pca.png)
![Agglomerative Hierarchical Dendrogram (Ward/Euclidean, Last 30 Merges)](../outputs/clustering/figures/agglomerative_dendrogram.png)
![Agglomerative 2D PCA Cluster Scatter (Ward/Euclidean, k=2)](../outputs/clustering/figures/agglomerative_pca.png)

---

## 7. Dimensionality Reduction: PCA & LDA Synthesis

Per CSE382 §9, PCA and supervised LDA were integrated strictly inside training pipelines (`fit` on `X_train` only), with retained component counts justified via ≥90% cumulative variance thresholds (and `C − 1 = 1` component for binary LDA):

| Track & Model | Original Feature Space | PCA (≥90% Explained Variance) | Supervised LDA (`C − 1 = 1`D) | Empirical Verdict |
|---|---|---|---|---|
| **Task A: Random Forest Reg.** | 96 feats → Val **€14.45** / Test **€14.75** (`R² 0.865`, 33.5s) | 23 PCs (`90.27%` var) → Val **€19.71** / Test **€20.09** (`R² 0.749`, 9.9s) | N/A (regression) | **Original wins decisively:** PCA cuts fit time 3.4× but destroys axis-aligned splits (+€5.34 Test RMSE). |
| **Task A: KNN Regressor** | 141 feats → Val **€20.19** / Test **€20.20** (`R² 0.746`, 96.3s) | 23 PCs (`90.12%` var) → Val **€22.75** / Test **€23.09** (`R² 0.668`, 52.2s) | N/A (regression) | **Original wins:** PCA cuts tuning time 1.8× but drops sparse category nuance (+€2.89 Test RMSE). |
| **Task B: Gaussian NB** | 43 feats → Val F1 **0.5241**, AUC **0.6754**, Brier **0.4088** (`thr=0.50`) | 15 PCs (`90.80%` var) → Val F1 **0.4692**, AUC **0.6788**, Brier **0.2149** | 1D (`LD1`) → Val F1 **0.2571** (`thr=0.50`), **AUC 0.7123**, **Brier 0.1872** | **Calibration & ranking gain:** Decorrelating features via PCA/LDA fixes GNB overconfidence (`Brier 0.409 → 0.187`); 1D LDA adds **+0.037 AUC**. |
| **Task B: MLP Neural Net** | 43 feats → Val F1 **0.5714**, AUC **0.7481**, Brier **0.1746** (`thr=0.25`) | **15 PCs (`90.80%` var)** → Val F1 **0.5707**, **AUC 0.7483**, **Brier 0.1744** (`thr=0.30`) | **1D (`LD1`)** → Val F1 **0.5520**, AUC **0.7123**, Brier **0.1868** (`thr=0.25`) | **PCA matches full space:** 15 PCs retain 99.9% of Val F1 with 65% fewer inputs and marginally lower Brier; 1D LDA retains 96.6% of Val F1. |
| **Task C: K-Means** | 22 feats → `k=3`: Sil **0.1594**, DBI **1.9100**, CH **10,035.8** (`0.91s`) | **7 PCs (`90.63%` var)** → `k=3`: Sil **0.1802**, DBI **1.7631**; `k=4`: **0.1929 / 1.6391** | N/A (unsupervised) | **PCA wins on every metric:** Removes sparse dummy noise, boosting `k=3` Silhouette +13% and unlocking `k=4`. |
| **Task C: Agglomerative (`tuned`)** | 21 feats → Sil **0.1924**, DBI **2.1699**, CH **976.3** (`k=2`) | **7 PCs (`90.51%` var)** → Sil **0.2261**, DBI **1.7547**, CH **1,043.6** (`k=2`) | N/A (unsupervised) | **PCA boosts separation:** +17.5% Silhouette and −19.1% Davies-Bouldin vs. tuned no-PCA. |
| **Task C: GMM (7 non-price)** | Baseline 11 → 7 PCs (`90.46%`) | **4 PCs (`97.09%` var)** → Sil **0.2301**, DBI **1.7273**, Mean ARI **0.9981** | N/A (unsupervised) | **Compact PCA excels:** 4 orthogonal axes capture 97.1% of behavioral planning variance with near-unity stability. |

---

## 8. Hyperparameter Optimization Summary

Per CSE382 §11, every selected model family across all three tracks was systematically tuned strictly on training/validation folds (or unsupervised internal criteria for Task C) with zero test-set leakage:

| Track & Model | Optimizer & Budget | Optimization Metric | Search Space Summary | Best Configuration Selected |
|---|---|---|---|---|
| **Task A: Linear Reg.** | Exhaustive Cartesian Grid (`480` runs) | Val RMSE (`EUR`) | `target ∈ {raw, log1p}`, `outlier ∈ {none, IQR1.5, IQR3.0}`, `seasonality ∈ {month, sincos}`, `nights ∈ {raw, log_share}`, `amf ∈ {1,5,10,20,50}`, `4` guest-flag modes | `log1p(ADR), no outlier filter, month OHE, log_share nights, amf=10, repeated_guest=True` |
| **Task A: ElasticNet** | 5-Fold `GridSearchCV` (`90` cands) | Neg. RMSE (`EUR`) | `alpha ∈ {2e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3}`, `l1_ratio ∈ {0.05, 0.25, 0.5, 0.75, 1.0}`, `amf ∈ {1, 5, 10}` | `alpha=2e-5, l1_ratio=0.05, amf=1, log1p=True, max_iter=15000` |
| **Task A: KNN Regressor** | 5-Fold `RandomizedSearchCV` (`15` cands) | Neg. RMSE (`EUR`) | `n_neighbors ∈ {3, 5, 9, 15, 25, 35, 51}`, `weights ∈ {uniform, distance}`, `metric ∈ {euclidean, manhattan, cosine}` | `k=9, weights="distance", metric="manhattan", log1p=True, amf=10` |
| **Task A: Random Forest** | Structured Grid (`8` configs + PCA) | Val RMSE / 3-Fold CV | `n_estimators ∈ {100, 200}`, `max_depth ∈ {12, 16, None}`, `min_samples_leaf ∈ {1, 2, 4}`, `max_features ∈ {1.0, 0.7}` | `n_estimators=200, max_depth=None, min_samples_leaf=1, max_features=0.7` |
| **Task A: XGBoost Reg.** | **Optuna TPE** (`50` trials, 5-fold CV) | 5-Fold CV RMSE | `n_estimators ∈ [300,1400]`, `lr ∈ [0.03,0.12]`, `max_depth ∈ [5,9]`, `min_child_weight ∈ [1,15]`, `gamma ∈ [0,1.5]`, `subsample ∈ [0.75,1]`, `colsample ∈ [0.65,1]`, `reg_lambda ∈ [1,12]` | `native_cat (28), n_est=1322, lr=0.03652, depth=9, mcw=1.125, gamma=1.482, sub=0.836, col=0.762, lam=11.93` |
| **Task B: Gaussian NB** | 5-Fold Random/Grid (`6` cands) + Thr | 5-Fold CV F1 + Val Thr | `var_smoothing ∈ [1e-9 .. 1e-3]`, `threshold ∈ [0.25 .. 0.90]`, 5-fold Sigmoid calibration | `var_smoothing=1e-5, threshold=0.60` *(Calibrated: `thr=0.30`)* |
| **Task B: Decision Tree** | 5-Fold `RandomizedSearchCV` (`15` cands) | 5-Fold CV F1 | `criterion ∈ {gini, entropy}`, `max_depth ∈ {4..16, None}`, `min_samples_split ∈ {2..50}`, `min_samples_leaf ∈ {1..30}`, `ccp_alpha ∈ {0..5e-3}`, `class_weight ∈ {None, balanced}` | `criterion="entropy", max_depth=10, min_samples_split=25, min_samples_leaf=30, ccp_alpha=5e-4, class_weight="balanced"` |
| **Task B: MLP Clf.** | 5-Fold `RandomizedSearchCV` (`12` cands) + Thr | 5-Fold CV F1 + Val Thr | `hidden_layer_sizes ∈ {(64),(128),(64,32),(128,64),(128,64,32)}`, `activation ∈ {relu, tanh}`, `alpha ∈ [1e-5..1e-2]`, `lr ∈ [5e-4..1e-2]`, `batch_size ∈ {128,256,512}` | `hidden=(128,64,32), activation="tanh", alpha=1e-5, lr=1e-3, batch_size=256, thr=0.25` |
| **Task B: XGBoost Clf.** | **Optuna TPE** (`50` trials, 5-fold OOF) | 5-Fold OOF Swept F1 | `n_estimators ∈ [200,825]`, `lr ∈ [0.02,0.10]`, `max_depth ∈ [4,9]`, `mcw ∈ [1,10]`, `subsample ∈ [0.75,1]`, `colsample ∈ [0.6,1]`, `gamma ∈ [0,1]` + Stage 1 feature ablations | `gnb_exact + Agent (127 OHE), n_est=825, lr=0.01836, depth=9, mcw=1.94, gamma=0.89, sub=0.864, col=0.627, lam=0.16, thr=0.31` |
| **Task C: K-Means** | Unsupervised Grid (`7` configs, PCA 90%) | Internal Silhouette | `n_clusters ∈ {2, 3, 4, 5, 6, 7, 8}` (`k-means++`, `n_init=10`, `max_iter=300`) | `n_clusters=4, PCA 90% (7 PCs)` *(Silhouette 0.1929, DBI 1.6391)* |
| **Task C: Agglomerative** | Unsupervised Grid (`49` valid configs) | Silhouette + `≥5%` min size | `n_clusters ∈ {2..8}`, `linkage ∈ {ward, complete, average}`, `metric ∈ {euclidean, manhattan, cosine}` | `n_clusters=2, linkage="ward", metric="euclidean", PCA 90% (7 PCs)` |
| **Task C: GMM** | 2-Stage Unsupervised Screen (`952` → `22` → `8`) | Silhouette, DBI & 5-Seed ARI | `10` feature sets, `covariance_type ∈ {full, tied, diag, spherical}`, `k ∈ {2..6}`, `PCA ∈ {none, 90%, 95%}`, `n_init=10` | `7 non-price feats → 4 PCs (97.09%), k=2, covariance="spherical", n_init=10` |

---

## 9. End-to-End Platform Architecture & Reproducibility Instructions

### 9.1 Modular Software Engineering & Live Application
1. **Central `ModelSpec` Registry (`src/registry/registry.py`, `docs/MODEL_CONTRACT.md`):** Every model registers picklable top-level pipeline builders (no lambdas), typed `ParamSpec` schemas, required/forbidden column guards, and CLI options — automatically exposing new models across the CLI and all 12 Streamlit views.
2. **Immutable Artifact Store (`src/registry/artifacts.py`):** Every saved bundle writes `pipeline.joblib`, `model_card.json` (hyperparameters, CV/val/test metrics, SHA-256 data hash, cleaning flags, package versions, git commit), `cv_scores.json`, `predictions_{val,test}.csv`, and `tuning_results.csv`, auto-syncing `outputs/experiments/results.csv`.
3. **12-Page Streamlit ML Studio (`app/streamlit_app.py`) & Unified CLI (`main.py`):** Loads serialized `.joblib` pipelines from disk with zero startup retraining, covering all CSE382 §13 requirements: Executive Overview, Data Explorer & EDA, Anti-Leakage Audit, Model Catalog, Compare Models (ROC/PR/calibration/parity/residual overlays), Tuning Lab, Predict Booking (live ADR + `IsCanceled` + Cluster Persona + What-If simulator), Batch Predict & Evaluate, Train Studio (background jobs to `artifacts/user/`), Guest Segmentation (personas + Ward dendrogram), PCA & LDA Analysis, and Artifacts & Jobs manager.
4. **Automated QA Test Suite (`tests/`):** **95 automated pytest tests** covering data pipelines (`21`), Streamlit GUI pages via `AppTest` (`15`), ML pipelines (`14`), run-directory safety (`12`), MLP (`11`), CLI (`9`), KNN Regressor (`9`), and Agglomerative clustering (`4`).

### 9.2 Exact Reproduction Instructions

```bash
# 1. Clone repository & install pinned dependencies
git clone https://github.com/SarahHaimy/City-Hotel-Booking-Demand.git
cd City-Hotel-Booking-Demand
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Regenerate all official serialized pipelines & artifacts locally (if .joblib omitted from ZIP)
python main.py build-artifacts --resume

# 3. Launch the 12-page interactive Streamlit ML Studio (loads saved artifacts; zero retraining)
python main.py gui                 # Equivalent: streamlit run app/streamlit_app.py

# 4. Run core CLI workflows (EDA, Training, Tuning, Evaluation, Clustering, Live Inference)
python main.py analyze
python main.py tune  --task regression     --model xgboost --method optuna --n-iter 20
python main.py tune  --task classification --model xgboost --method optuna --n-iter 20
python main.py evaluate --task regression     --model all --run-name all --split test
python main.py evaluate --task classification --model all --run-name all --split test
python main.py cluster --algorithm kmeans --mode tune --pca 0.90 --run-name tuned_pca90
python main.py cluster --algorithm agglomerative --mode tune --pca 0.90
python main.py predict --task all

# 5. Execute the full 68-test automated verification suite
python -m pytest -v
```

*(Packaging Note per CSE382 §17: Serialized `.joblib` model binaries are excluded from the submitted ZIP archive to keep submission size manageable while retained locally for the live demonstration walkthrough in `docs/DEMO_SCRIPT.md`.)*

---

## 10. Team Contributions, Business Recommendations & Limitations

### 10.1 Team Members & Verifiable GitHub Contributions (`main` SHA `646b6cf`)

| Student Name | Student ID | GitHub Account | Verified Repository Modules & Deliverables |
|---|---|---|---|
| **Mohab Mohamed** | `24P0290` | `@M0habb` | Stateless data cleaning & stratified splitting (`src/data/`), K-Means (baseline + tuned `k=2..8`) & Agglomerative clustering (`src/clustering/`, with Sarah), unified CLI (`main.py`), 12-page Streamlit ML Studio (`app/`), `ModelSpec` registry, pytest suite, and final `audit` integration |
| **Giovanni Ayman** | `24P0226` | `@gioo007` | Data loader & automated EDA (`src/eda/`), Linear Regression (baseline + 480-variant grid, with Sama), ElasticNet (baseline + 90-grid), XGBoost Regressor & Classifier (Stage 1 ablations + 50-trial Optuna TPE), and Milestone 1/2 branch merges |
| **Sarah Haimy** | `24P0352` | `@SarahHaimy` | Repository initialization & modular architecture, feature engineering & leakage audit helpers, PCA pipeline integration, MLP Neural Network Classifier (`baseline`, `tuned`, `tuned_pca90`, `tuned_lda`, ROC & confusion plots), KNN Regressor (`src/regression/knn/`, baseline/tuned/PCA90), and K-Means & Agglomerative clustering (with Mohab) |
| **Sama Wael Elhady** | `24P0339` | `@samaelhady` | Linear Regression (with Giovanni) and Decision Tree Classifier (unconstrained baseline & pruned/balanced tuning in `src/classification/`) |
| **Jana Hisham** | `24P0297` | `@jana-hisham` | Classification-specific cohort cleaning & splitting (`data/bayes/`), Gaussian Naive Bayes (feature pipeline, baseline training, tuning, calibration, PCA/LDA validation runs, with Jana Khaled), Random Forest Regressor (with Jana Khaled), and Gaussian Mixture Model (GMM) behavioral clustering (with Jana Khaled) |
| **Jana Khaled** | `24P0295` | `@janakhaledd` | Gaussian Naive Bayes (with Jana Hisham), Random Forest Regressor (`rf_baseline`, `rf_tuned`, `rf_tuned_pca90` with 3-fold CV & full holdout test evaluation, with Jana Hisham), and Gaussian Mixture Model (GMM) behavioral clustering (with Jana Hisham) |

### 10.2 Actionable Hospitality Strategy
1. **Dynamic Rate Benchmarking (Task A):** Deploy `xgboost_reg/tuned` (€3.95 median error; €5.68–€7.46 MAE across core €80–€160 stays) at booking creation to audit agency-quoted tariffs (`Agent` + `ReservedRoomType` + `TotalGuests` + calendar day) before inventory locks.
2. **Tiered Cancellation Risk Controls (Task B):** Operationalize `xgboost_clf/tuned`'s calibrated probabilities (`Brier 0.1648`) into three tiers instead of a single binary alarm: **Low (`<0.25`)** standard confirmation; **Medium (`0.25–0.50`)** automated email/SMS reminder 14 days pre-arrival; **High (`≥0.50`, 63%–84% precision)** proactive deposit/reconfirmation policy or controlled overbooking buffer.
3. **Persona-Targeted Retention & Upselling (Task C):** Pair tuned K-Means (`k=4`) with cancellation probabilities: target **Cluster 0** (Long-Lead Low-Commitment Online TA, **43.2% cancel**) with reconfirmation policies; nurture **Cluster 1** (Mid-Lead High-Engagement Couples, `1.42` requests, **24.6% cancel**) with stay add-ons; upsell family/suite packages to **Cluster 2** (Premium Family/Group, **€167.87 ADR**); and reward **Cluster 3** (Last-Minute Business/Repeat, **14.8% cancel**) with express check-in.

### 10.3 Honest Limitations & Future Work
- **Post-2017 Linear Inflation Extrapolation:** Tree regressors (`xgboost_reg`, `random_forest_reg`) partition historical `DaysSinceStart`/`ArrivalDateYear` (2015–2017) thresholds and flatten on future years without periodic retraining or a hybrid linear-trend + boosted-residual architecture.
- **Unmeasured Pricing Drivers & Uncertainty:** `H2.csv` omits live room occupancy, competitor pricing, and Lisbon event calendars (explaining €38.13 RMSE in the sparse `€220+` luxury tail); adding conformal prediction intervals and SHAP explanations would enhance operational trust.
- **Static `Agent` Vocabulary Drift:** Unseen future agencies route safely to `NaN`/infrequent buckets without runtime errors, but require periodic retraining to capture agency-specific pricing/cancellation risk.
- **Single-Hotel Generalization:** All evaluations are strictly scoped to City Hotel (`H2.csv`) per CSE382 §3 and were not cross-tested on Resort Hotel (`H1.csv`) or post-2017 seasons.

---

## 11. References & Key Artifact Index

- **[1] Primary Dataset Paper:** Nuno António, Ana de Almeida, and Luís Nunes. *"Hotel booking demand datasets."* **Data in Brief**, Volume 22, 2019, pp. 41–49. https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
- **[2] Direct `H2.csv` Dataset Mirror:** https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
- **[3] Core Repository Artifacts:** `outputs/experiments/results.csv` (unified experiment log), `artifacts/deployed.json` (production pointers), `src/data/schema.py` & `src/data/data_cleaning.py` (leakage guards & stateless cleaning), `docs/MODEL_CONTRACT.md`, `docs/CLI_REFERENCE.md`, `docs/DEMO_SCRIPT.md`, `docs/random_forest_regression.md`.
