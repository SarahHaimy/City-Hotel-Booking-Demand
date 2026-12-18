# Random Forest ADR experiment

## Run the comparison

From the repository root in PowerShell, using the project's virtual environment:

```powershell
.\.venv\Scripts\python.exe -m src.regression.random_forest.experiment
.\.venv\Scripts\python.exe -m src.regression.random_forest.experiment --final
```

The first command fits and saves three runs using the shared positive-ADR training
and validation splits. The second loads the saved run with the lowest validation
RMSE and scores the held-out test set. It does not refit the model. Results and
actual-versus-predicted and residual plots are under
`outputs/random_forest_regression`. The registered runs appear in the app's
Compare, PCA & LDA, and Batch & Evaluate views. The saved bundle includes the
feature importances. These indicate split usage, not causal effects.

The original 100-tree forest is the baseline. We held the split and seed fixed
during the exploratory search and selected by validation RMSE:

| Setting changed from baseline except where noted | Validation MAE | Validation RMSE |
|---|---:|---:|
| Baseline | 8.15 | 14.69 |
| Maximum depth 12 | 10.74 | 16.66 |
| Maximum depth 16 | 9.16 | 15.35 |
| Minimum leaf size 2 | 8.31 | 14.72 |
| Minimum leaf size 4 | 8.76 | 15.11 |
| 200 trees | 8.12 | 14.62 |
| 200 trees, minimum leaf size 2 | 8.27 | 14.66 |
| 200 trees, 70% of prepared features considered per split | 8.05 | 14.45 |

Levels that constrained the trees strongly increased validation error. Averaging
200 trees and sampling 70% of the prepared features per split improved validation
RMSE slightly. The main comparison records exact training and validation metrics
and fit time in `validation_comparison.csv`.

## PCA comparison

The PCA run uses the same tuned forest settings. Numeric features are standardized
for PCA so inputs with larger units do not dominate the projection. The encoder
produces a dense numeric matrix for this run. PCA keeps the smallest set of
components reaching at least 90% of the prepared training variance. The final
component count and actual retained variance are recorded with the validation
scores. High retained variance does not guarantee low prediction error.

## Leakage and scope

The experiment estimates the published ADR from an assumed pre-check-in booking
snapshot. H2's published near-arrival fields do not establish initial-booking
performance. The prepared model inputs use scheduled arrival details, booked
nights, party size, reserved room, meal, booking channel and segment, customer
type, agent, and earlier booking history. The source timing of each field must
match this prediction point when the model is used on future records.

The fitted pipeline excludes ADR from its inputs. It also excludes current
cancellation, final reservation status and date, assigned room, booking changes,
waiting-list duration, parking and special requests. DepositType is withheld
because the source derives it from payment information and stay cost. The
shared feature engineer receives a constant placeholder for that column, and the
forest's preprocessor drops it. The shared cleaning policy defines this benchmark
as positive-ADR bookings and applies its existing anomaly rules. Results are
for that cleaned population.

Encoders, imputers and PCA fit inside the training pipeline. The separate held-out
test command uses the validation winner. Keep the serialized pipelines locally
for the demo and omit them from the submission ZIP.

[H2 dataset documentation](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)

## Measured results

| Run | Training RMSE | Validation MAE | Validation RMSE | Validation R² | Fit time (s) |
|---|---:|---:|---:|---:|---:|
| Baseline, original features | 5.98 | 8.15 | 14.69 | 0.861 | 42.44 |
| Tuned, original features | 5.85 | 8.05 | 14.45 | 0.865 | 81.64 |
| Tuned, PCA | 7.59 | 12.54 | 19.71 | 0.750 | 26.21 |

PCA retained 23 components and 90.27% of the training variance. The PCA forest
fit faster, but its validation error rose. The original-feature tuned forest was
selected by validation RMSE. Its held-out scores on 7,848 bookings were
MAE 8.01, MSE 217.45, RMSE 14.75, and R² 0.865. The training-to-validation gap
suggests some overfitting remains. The strongest split importances included
arrival-date trend, reserved room category, and lead time.

For the shared dimensionality reduction comparison, Gaussian Naive Bayes was
also evaluated on the same classification validation split in all three spaces.
Validation F1 was 0.524 for original features, 0.469 with PCA, and 0.257 with
LDA at a 0.5 threshold. Classification PCA kept 15 components and 90.80% of the
training variance. The three bundles are available in the app's PCA & LDA view.
