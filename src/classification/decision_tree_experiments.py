"""Offline Decision Tree experiments: baseline, depth sweep, cost-complexity pruning, and rule export."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
# decision tree classifier and export rules
from sklearn.tree import DecisionTreeClassifier, export_text

from src.classification.bayes_preprocessing import (
    categorical_features,
    numerical_features,
    prepare_bayes_features, # importing same features
)
from src.config import SEED


def _evaluate(name: str, y_true: pd.Series, y_proba: np.ndarray, threshold: float = 0.50) -> dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int) #probs to 0/1
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)), #how acc pred scores the less the better
    }
    print(
        f"{name:34s} | Acc={metrics['accuracy']:.4f} | P={metrics['precision']:.4f} "
        f"| R={metrics['recall']:.4f} | F1={metrics['f1']:.4f} "
        f"| AUC={metrics['roc_auc']:.4f} | Brier={metrics['brier']:.4f}"
    )
    return metrics


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "bayes" / "train.csv")
    val = pd.read_csv(ROOT / "data" / "bayes" / "val.csv")
    print(f"Training rows: {len(train):,} | Validation rows: {len(val):,}")

    X_train, X_val, y_train, y_val, encoder = prepare_bayes_features(train, val)
    feat_names = list(numerical_features) + list(encoder.get_feature_names_out(categorical_features))
    print(f"Encoded feature count: {len(feat_names)}")

    # 1. Unconstrained baseline
    print("\n--- 1. Unconstrained Baseline (Gini) ---")
    base = DecisionTreeClassifier(random_state=SEED)
    base.fit(X_train, y_train)
    print(f"Depth={base.get_depth()} | Leaves={base.get_n_leaves()}")
    _evaluate("Baseline (Train)", y_train, base.predict_proba(X_train)[:, 1])
    _evaluate("Baseline (Val)", y_val, base.predict_proba(X_val)[:, 1])

    # 2. Pre-pruning max_depth sweep
    print("\n--- 2. Pre-Pruning: max_depth Sweep (min_samples_leaf=15) ---")
    best_depth, best_val_f1 = None, -1.0
    for depth in [4, 6, 8, 10, 12, 16, None]:
        clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=15, random_state=SEED)
        clf.fit(X_train, y_train)
        m = _evaluate(f"depth={str(depth):4s} (leaves={clf.get_n_leaves():4d})", y_val, clf.predict_proba(X_val)[:, 1])
        if m["f1"] > best_val_f1:
            best_val_f1 = m["f1"]
            best_depth = depth
    print(f"Best depth by val F1: {best_depth} (F1={best_val_f1:.4f})")

    # 3. Post-pruning via Minimal Cost-Complexity Pruning (ccp_alpha)
    print("\n--- 3. Post-Pruning: Cost-Complexity Pruning (ccp_alpha) ---")
    path = base.cost_complexity_pruning_path(X_train, y_train)
    candidate_alphas = [0.0, 1e-4, 3e-4, 5e-4, 1e-3, 2e-3, 5e-3]
    print(f"Total effective alphas on path: {len(path.ccp_alphas):,}")
    best_alpha, best_alpha_f1, best_tree = 0.0, -1.0, base
    for alpha in candidate_alphas:
        clf = DecisionTreeClassifier(ccp_alpha=alpha, min_samples_leaf=10, random_state=SEED)
        clf.fit(X_train, y_train)
        m = _evaluate(f"ccp_alpha={alpha:<6g} (d={clf.get_depth():2d}, L={clf.get_n_leaves():4d})", y_val, clf.predict_proba(X_val)[:, 1])
        if m["f1"] > best_alpha_f1:
            best_alpha_f1 = m["f1"]
            best_alpha = alpha
            best_tree = clf

    # 4. Sigmoid calibration check on best pruned tree
    print("\n--- 4. Sigmoid Calibration Check ---")
    cal = CalibratedClassifierCV(
        estimator=DecisionTreeClassifier(ccp_alpha=best_alpha, min_samples_leaf=10, random_state=SEED),
        method="sigmoid",
        cv=5,
    )
    cal.fit(X_train, y_train)
    val_proba_cal = cal.predict_proba(X_val)[:, 1]
    _evaluate(f"Calibrated (alpha={best_alpha:g})", y_val, val_proba_cal)

    print("\nValidation confusion matrix (best pruned tree, thr=0.50):")
    print(confusion_matrix(y_val, best_tree.predict(X_val)))

    # 5. Human-readable top rules
    print("\n--- 5. Top Decision Rules (max_depth=3 preview) ---")
    print(export_text(best_tree, feature_names=feat_names, max_depth=3))


if __name__ == "__main__":
    main()
