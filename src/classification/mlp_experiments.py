"""MLP experiment suite: baseline vs tuned, then original vs PCA vs LDA feature spaces.

Protocol (identical for every variant; only the final tuned model touches the test split):
  1. baseline          - sklearn-default architecture, fixed max_iter / early stopping
  2. tuned             - RandomizedSearchCV on TRAIN folds only (scoring = F1)
  3. tuned_pca90       - best tuned hyperparameters reused, PCA(90% variance) fitted inside the pipeline
  4. tuned_lda         - best tuned hyperparameters reused, LDA(1 component) fitted inside the pipeline

Every variant gets its decision threshold picked on VAL (best F1), so differences between variants come
from architecture / hyperparameters / feature space and not from threshold choice. ROC-AUC is
threshold-free and is reported alongside F1.

Run from the repository root:
    python -m src.classification.mlp_experiments
    python -m src.classification.mlp_experiments --n-iter 20 --cv 5
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.classification.mlp import MODEL_ID, SEARCH_SPACE
from src.classification.mlp_diagnostics import plot_confusion_matrix, plot_loss_curves, plot_roc_curves
from src.config import path as cfg_path
from src.registry.artifacts import ArtifactBundle, get_store
from src.training.service import train_supervised_model

OUT_DIR = cfg_path("outputs") / "classification" / "mlp"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"


def _row(bundle: ArtifactBundle, label: str) -> dict:
    card = bundle.card
    val = card.metrics.get("val", {})
    test = card.metrics.get("test", {})
    cv = card.metrics.get("cv", {})
    return {
        "variant": label,
        "feature_space": card.feature_space,
        "n_features_in_classifier": card.n_features_out,
        "threshold": card.threshold,
        "cv_F1_mean": cv.get("F1_mean"),
        "cv_F1_std": cv.get("F1_std"),
        **{f"val_{k}": val.get(k) for k in ("Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC")},
        **{f"test_{k}": test.get(k) for k in ("Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC")},
        "train_time_s": card.train_time_s,
        "params": json.dumps(card.params, default=str),
    }


def run(n_iter: int = 12, cv_folds: int = 5, pca_components: float = 0.90) -> pd.DataFrame:
    store = get_store()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    say = lambda p, m: print(f"  [{p * 100:5.1f}%] {m}")  # noqa: E731

    print("1/4 baseline (original features)")
    baseline = train_supervised_model(
        "classification", MODEL_ID, mode="baseline", cv_folds=cv_folds, tune_threshold=True,
        variant_override="baseline", store=store, progress_cb=say,
    )

    print(f"2/4 tuning ({n_iter} random candidates x {cv_folds} folds, scoring=F1)")
    tuned = train_supervised_model(
        "classification", MODEL_ID, mode="tune", search_method="random", n_iter=n_iter, cv_folds=cv_folds,
        search_space=SEARCH_SPACE, variant_override="tuned", evaluate_test=True, store=store, progress_cb=say,
    )
    best_params = dict(tuned.card.params)

    print("3/4 tuned hyperparameters + PCA")
    pca = train_supervised_model(
        "classification", MODEL_ID, mode="custom", custom_params=best_params, feature_space="pca",
        pca_components=pca_components, tune_threshold=True, cv_folds=cv_folds,
        variant_override="tuned_pca90", store=store, progress_cb=say,
    )

    print("4/4 tuned hyperparameters + LDA")
    lda = train_supervised_model(
        "classification", MODEL_ID, mode="custom", custom_params=best_params, feature_space="lda",
        tune_threshold=True, cv_folds=cv_folds, variant_override="tuned_lda", store=store, progress_cb=say,
    )

    variants = {"baseline": baseline, "tuned": tuned, "tuned_pca90": pca, "tuned_lda": lda}
    table = pd.DataFrame([_row(b, name) for name, b in variants.items()])
    table.to_csv(TAB_DIR / "mlp_comparison.csv", index=False)
    if tuned.card.tuning_summary:
        (TAB_DIR / "mlp_best_config.json").write_text(
            json.dumps(tuned.card.tuning_summary, indent=2, default=str), encoding="utf-8"
        )
    tuning_df = tuned.read_csv("tuning_results.csv")
    if tuning_df is not None:
        tuning_df.to_csv(TAB_DIR / "mlp_tuning_trials.csv", index=False)

    make_figures(variants)
    print(f"\nTables  -> {TAB_DIR}\nFigures -> {FIG_DIR}")
    return table


def make_figures(variants: dict[str, ArtifactBundle]) -> None:
    """Confusion matrices (val for every variant, test for the final model), ROC overlay, loss curves."""
    roc_val: dict[str, tuple] = {}
    for name, bundle in variants.items():
        pred = bundle.read_csv("predictions_val.csv")
        if pred is None:
            continue
        roc_val[name] = (pred["y_true"], pred["y_proba"])
        plot_confusion_matrix(
            pred["y_true"], pred["y_pred"], FIG_DIR / f"confusion_val_{name}.png",
            title=f"Validation confusion matrix - {name} (thr={bundle.card.threshold:.2f})",
        )
    plot_roc_curves(roc_val, FIG_DIR / "roc_val_all_variants.png", title="Validation ROC - MLP feature spaces")

    final = variants["tuned"]
    pred_test = final.read_csv("predictions_test.csv")
    if pred_test is not None:
        plot_confusion_matrix(
            pred_test["y_true"], pred_test["y_pred"], FIG_DIR / "confusion_test_final_tuned.png",
            title="TEST confusion matrix - final tuned MLP",
        )
        plot_roc_curves(
            {"Tuned MLP (test)": (pred_test["y_true"], pred_test["y_proba"])},
            FIG_DIR / "roc_test_final_tuned.png", title="Test ROC - final tuned MLP",
        )

    plot_loss_curves(
        {n: variants[n].load_pipeline() for n in ("baseline", "tuned", "tuned_pca90", "tuned_lda")},
        FIG_DIR / "loss_curves.png",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-iter", type=int, default=12, help="Random-search candidates (default 12)")
    ap.add_argument("--cv", type=int, default=5, help="Stratified CV folds (default 5)")
    ap.add_argument("--pca", type=float, default=0.90, help="PCA variance ratio to keep (default 0.90)")
    args = ap.parse_args()
    table = run(n_iter=args.n_iter, cv_folds=args.cv, pca_components=args.pca)
    cols = ["variant", "n_features_in_classifier", "cv_F1_mean", "val_F1", "val_ROC_AUC", "test_F1", "train_time_s"]
    print("\n" + table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()