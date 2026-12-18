"""K-Nearest Neighbors (KNN) Regressor pipeline for City Hotel (H2) ADR prediction.

Design notes:
- Reuses the exact leakage-free `engineer_features` and `build_preprocessor` from the
  Linear Regression track (median imputation + StandardScaler + frequency-grouped
  dense OneHotEncoder) so KNN is evaluated on an identical feature contract.
- Wraps the pipeline inside `TransformedTargetRegressor` using top-level, picklable
  `log1p` / `_expm1_clip` (or `_identity` / `_clip_nonnegative`) helpers so predicted
  ADR stays non-negative and right-skewed high rates do not distort neighbor averages.
- Optional PCA (`feature_space="pca"`) sits strictly inside the pipeline so it is fit
  on training folds only and lets us study the curse of dimensionality for distance
  metrics in high-dimensional one-hot space.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import SEED
from src.regression.linear_regression.features import RegressionConfig, engineer_features
from src.regression.linear_regression.linear_regression import (
    _clip_nonnegative,
    _expm1_clip,
    _identity,
)
from src.regression.linear_regression.preprocessing import build_preprocessor
from src.registry.specs import FeatureSpace

VALID_WEIGHTS: tuple[str, ...] = ("uniform", "distance")
VALID_METRICS: tuple[str, ...] = ("euclidean", "manhattan", "cosine")

KNN_BASELINE_PARAMS: dict[str, Any] = {
    "n_neighbors": 5,
    "weights": "uniform",
    "metric": "euclidean",
    "log_target": True,
    "seasonality": "month",
    "nights": "log_share",
    "agent_min_frequency": 10,
    "other_min_frequency": 20,
    "use_repeated_guest": True,
    "use_prior_cancel": False,
}

# Best configuration found by 15-candidate 5-fold RandomizedSearchCV (seed 42).
KNN_TUNED_PARAMS: dict[str, Any] = {
    **KNN_BASELINE_PARAMS,
    "n_neighbors": 9,
    "weights": "distance",
    "metric": "manhattan",
}

# Pipeline sits inside TransformedTargetRegressor, so estimator keys use `regressor__regressor__`.
KNN_SEARCH_SPACE: dict[str, list[Any]] = {
    "regressor__regressor__n_neighbors": [3, 5, 9, 15, 25, 35, 51],
    "regressor__regressor__weights": ["uniform", "distance"],
    "regressor__regressor__metric": ["euclidean", "manhattan", "cosine"],
}


def validate_knn_params(n_neighbors: int, weights: str, metric: str) -> tuple[int, str, str]:
    """Validate KNN Regressor hyperparameters before building the estimator."""
    k = int(n_neighbors)
    if k < 1:
        raise ValueError(f"n_neighbors must be >= 1, got {k}.")
    w = str(weights).strip().lower()
    if w not in VALID_WEIGHTS:
        raise ValueError(f"Unsupported weights '{weights}'. Expected one of {VALID_WEIGHTS}.")
    m = str(metric).strip().lower()
    if m not in VALID_METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Expected one of {VALID_METRICS}.")
    return k, w, m


def build_knn_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "original",
    n_components: float | int | None = None,
) -> TransformedTargetRegressor:
    """Return an unfitted, picklable KNN ADR pipeline accepting raw H2 columns."""
    p = {**KNN_BASELINE_PARAMS, **params}
    k, weights, metric = validate_knn_params(p["n_neighbors"], p["weights"], p["metric"])

    cfg = RegressionConfig(
        log_target=bool(p["log_target"]),
        iqr_factor=None,
        seasonality=str(p["seasonality"]),
        nights=str(p["nights"]),
        agent_min_frequency=int(p["agent_min_frequency"]),
        other_min_frequency=int(p["other_min_frequency"]),
        use_repeated_guest=bool(p["use_repeated_guest"]),
        use_prior_cancel=bool(p["use_prior_cancel"]),
    )

    steps: list[tuple[str, Any]] = [
        ("engineer", FunctionTransformer(engineer_features, validate=False)),
        ("preprocess", build_preprocessor(cfg)),
    ]
    if feature_space == "pca":
        nc = 0.90 if n_components is None else n_components
        steps.append(("pca", PCA(n_components=nc, random_state=SEED)))

    steps.append(
        (
            "regressor",
            KNeighborsRegressor(
                n_neighbors=k,
                weights=weights,
                metric=metric,
                n_jobs=-1,
            ),
        )
    )
    func, inv = (np.log1p, _expm1_clip) if cfg.log_target else (_identity, _clip_nonnegative)
    return TransformedTargetRegressor(
        regressor=Pipeline(steps), func=func, inverse_func=inv, check_inverse=False
    )


def main() -> None:
    """Train a KNN variant via the shared training service and save it under artifacts/.

    Usage (from project root):
        python -m src.regression.knn.knn_reg [baseline|baseline_pca90|tuned|tuned_pca90]
    """
    import sys

    from src.training.service import train_supervised_model

    variant = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    pca = variant.endswith("pca90")
    kwargs: dict[str, Any] = dict(
        feature_space="pca" if pca else "original",
        evaluate_test=True,
        variant_override=variant,
        run_name=variant,
    )
    if pca:
        kwargs["pca_components"] = 0.90
    if variant.startswith("tuned"):
        kwargs.update(mode="tune", search_method="random", n_iter=15, cv_folds=5)
    else:
        kwargs["mode"] = "baseline"

    print(f"Training KNN regressor variant '{variant}' ...")
    bundle = train_supervised_model("regression", "knn_reg", **kwargs)
    print(f"Saved: {bundle.bundle_dir}")
    for f in sorted(bundle.bundle_dir.rglob("*")):
        if f.is_file():
            print(f"  - {f.relative_to(bundle.bundle_dir)}")


if __name__ == "__main__":
    main()
