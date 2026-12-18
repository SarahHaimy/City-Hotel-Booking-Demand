"""Run the Random Forest baseline, tuned validation comparison, and PCA experiment."""

import argparse

import pandas as pd

from src.config import path
from src.evaluation.metrics import compute_regression_metrics
from src.registry.artifacts import get_store
from src.regression.linear_regression.linear_regression import load_split, save_diagnostic_plots
from src.regression.random_forest.model import BASELINE_PARAMS, TUNED_PARAMS
from src.training.service import train_supervised_model

MODEL_ID = "random_forest_reg"
RUNS = (
    ("rf_baseline", "baseline", "original", BASELINE_PARAMS),
    ("rf_tuned", "tuned_preset", "original", TUNED_PARAMS),
    ("rf_tuned_pca90", "tuned_preset", "pca", TUNED_PARAMS),
)


def score(bundle, split):
    data = load_split(split)
    data = data.loc[data["ADR"] > 0]
    actual = data["ADR"]
    predicted = bundle.load_pipeline().predict(data.drop(columns="ADR"))
    return actual, predicted, compute_regression_metrics(actual, predicted)


def compare():
    for run, mode, feature_space, _ in RUNS:
        train_supervised_model(
            "regression", MODEL_ID, mode=mode, feature_space=feature_space,
            pca_components=0.90, cv_folds=2, evaluate_test=False,
            variant_override=run, run_name=run,
            progress_cb=lambda _, message: print(message, flush=True),
        )
    report()


def report():
    store = get_store()
    bundles = {bundle.card.variant: bundle for bundle in store.list_bundles(
        task="regression", model_id=MODEL_ID
    )}
    out = path("outputs") / "random_forest_regression"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for run, _, _, params in RUNS:
        bundle = bundles[run]
        _, _, train_metrics = score(bundle, "train")
        actual, predicted, val_metrics = score(bundle, "val")
        rows.append({
            "run": run, **params,
            "training_seconds": bundle.card.train_time_s,
            "pca_components": bundle.card.pca_info.get("components_kept"),
            "pca_variance_kept": bundle.card.pca_info.get("variance_kept"),
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        })
        if run == "rf_tuned":
            save_diagnostic_plots(actual, predicted, out, "validation")
    table = pd.DataFrame(rows)
    table.to_csv(out / "validation_comparison.csv", index=False)
    print(table.to_string(index=False))



def score_final():
    """Choose by saved validation RMSE and evaluate the winner on held-out data."""
    store = get_store()
    known_runs = {run for run, _, _, _ in RUNS}
    candidates = [
        bundle for bundle in store.list_bundles(task="regression", model_id=MODEL_ID)
        if bundle.card.variant in known_runs
    ]
    if {bundle.card.variant for bundle in candidates} != known_runs:
        raise RuntimeError("Run all three validation experiments before opening the test set.")
    winner = min(candidates, key=lambda bundle: bundle.card.metrics["val"]["RMSE"])
    actual, predicted, metrics = score(winner, "test")
    out = path("outputs") / "random_forest_regression"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"run": winner.card.variant, "rows": len(actual), **metrics}]).to_csv(
        out / "final_test_metrics.csv", index=False
    )
    pd.DataFrame({"actual_adr": actual.to_numpy(), "predicted_adr": predicted}).to_csv(
        out / "final_test_predictions.csv", index=False
    )
    save_diagnostic_plots(actual, predicted, out, "test")
    print(f"Final test ({winner.card.variant}, {len(actual):,} bookings): {metrics}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--final", action="store_true", help="Score the validation winner on test.")
    actions.add_argument("--report-only", action="store_true", help="Summarize existing runs.")
    args = parser.parse_args()
    if args.final:
        score_final()
    elif args.report_only:
        report()
    else:
        compare()


if __name__ == "__main__":
    main()

