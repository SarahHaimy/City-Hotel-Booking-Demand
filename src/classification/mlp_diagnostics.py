"""Static diagnostic figures for classifiers: confusion matrix, ROC curve, MLP loss curve."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import auc, confusion_matrix, roc_curve  # noqa: E402

CLASS_LABELS = ["Not canceled (0)", "Canceled (1)"]


def plot_confusion_matrix(y_true: Any, y_pred: Any, path: Path, title: str = "Confusion matrix") -> Path:
    """Counts plus row-normalized percentages (row = actual class, so the diagonal is recall per class)."""
    cm = confusion_matrix(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int), labels=[0, 1])
    row_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1], CLASS_LABELS)
    ax.set_yticks([0, 1], CLASS_LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            color = "white" if row_pct[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]:,}\n({row_pct[i, j]:.1%})", ha="center", va="center", color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of actual class")
    return _save(fig, path)


def plot_roc_curves(curves: Mapping[str, tuple[Any, Any]], path: Path, title: str = "ROC curves") -> Path:
    """`curves` maps a label to (y_true, y_proba). Each legend entry shows its AUC."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, (y_true, y_proba) in curves.items():
        fpr, tpr, _ = roc_curve(np.asarray(y_true, dtype=int), np.asarray(y_proba, dtype=float))
        ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess (AUC = 0.500)")
    ax.set_xlabel("False positive rate (false alarms)")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_loss_curves(fitted: Mapping[str, Any], path: Path, title: str = "MLP training curves") -> Path:
    """`fitted` maps a label to a fitted Pipeline (or MLPClassifier) exposing `loss_curve_`.

    Left: training loss per epoch (flat tail = converged). Right: internal validation score used by
    early stopping; falling loss with a stalled validation score signals overfitting.
    """
    fig, (ax_l, ax_v) = plt.subplots(1, 2, figsize=(11, 4.4))
    for label, model in fitted.items():
        est = model.steps[-1][1] if hasattr(model, "steps") else model
        loss = getattr(est, "loss_curve_", None)
        if loss is None:
            continue
        epochs = np.arange(1, len(loss) + 1)
        line, = ax_l.plot(epochs, loss, lw=2, label=f"{label} ({len(loss)} epochs)")
        val = getattr(est, "validation_scores_", None)
        if val is not None:
            ax_v.plot(np.arange(1, len(val) + 1), val, lw=2, color=line.get_color(), label=label)
            ax_v.axvline(int(np.argmax(val)) + 1, color=line.get_color(), ls=":", lw=1)
    ax_l.set_xlabel("Epoch")
    ax_l.set_ylabel("Training loss (log-loss)")
    ax_l.set_title("Training loss")
    ax_l.grid(alpha=0.3)
    ax_l.legend(fontsize=8)
    ax_v.set_xlabel("Epoch")
    ax_v.set_ylabel("Internal validation accuracy")
    ax_v.set_title("Validation score (dotted = best epoch)")
    ax_v.grid(alpha=0.3)
    ax_v.legend(fontsize=8)
    fig.suptitle(title)
    return _save(fig, path)


def _save(fig: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path