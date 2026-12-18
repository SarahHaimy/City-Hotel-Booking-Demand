"""Sklearn Pipeline builder and parameter validation for Gaussian Mixture Model (GMM).

Design notes:
- Reuses `engineer_cluster_features` and `build_preprocessor` from the K-Means track so
  baseline GMM (`feature_set="all"`, 11 features) and tuned GMM (`feature_set="non_price_7"`,
  7 non-price planning features) share the exact leakage-free preprocessing contract.
- All callables are top-level functions (no lambdas) so `joblib.dump` / `joblib.load`
  work reliably across CLI, GUI, and ArtifactStore.
- `GaussianMixture` supports out-of-sample `.predict()` and soft posterior `.predict_proba()`.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.clustering.k_means.features import FEATURE_SET
from src.clustering.k_means.preprocessing import build_preprocessor
from src.config import SEED
from src.registry.specs import FeatureSpace

VALID_COVARIANCE_TYPES: tuple[str, ...] = ("full", "tied", "diag", "spherical")
VALID_FEATURE_SETS: tuple[str, ...] = ("all", "non_price_7")

GMM_TUNED_FEATURE_SET: dict[str, list[str]] = {
    "num": [
        "LeadTime",
        "TotalNights",
        "TotalGuests",
        "TotalOfSpecialRequests",
    ],
    "bin": [
        "HasChildren",
        "HasParking",
        "IsRepeatedGuest",
    ],
    "cat": [],
}

GMM_BASELINE_PARAMS: dict[str, Any] = {
    "n_components": 3,
    "covariance_type": "full",
    "n_init": 1,
    "max_iter": 100,
    "feature_set": "all",
}

GMM_TUNED_PARAMS: dict[str, Any] = {
    "n_components": 2,
    "covariance_type": "spherical",
    "n_init": 10,
    "max_iter": 100,
    "feature_set": "non_price_7",
}


def engineer_gmm_tuned_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the 7 non-price planning features matching `src/clustering/gmm/tuned.py`."""
    from src.clustering.models import engineer_cluster_features

    full = engineer_cluster_features(df)
    cols = GMM_TUNED_FEATURE_SET["num"] + GMM_TUNED_FEATURE_SET["bin"]
    return full[cols].copy()


def validate_gmm_params(
    k: int,
    covariance_type: str,
    feature_set: str,
) -> tuple[int, str, str]:
    """Validate GMM hyperparameters before constructing the estimator."""
    n_comp = int(k)
    if n_comp < 2:
        raise ValueError(f"n_components must be >= 2, got {n_comp}.")
    cov = str(covariance_type).strip().lower()
    if cov not in VALID_COVARIANCE_TYPES:
        raise ValueError(
            f"Unsupported covariance_type '{covariance_type}'. Expected one of {VALID_COVARIANCE_TYPES}."
        )
    fset = str(feature_set).strip().lower()
    if fset not in VALID_FEATURE_SETS:
        raise ValueError(
            f"Unsupported feature_set '{feature_set}'. Expected one of {VALID_FEATURE_SETS}."
        )
    return n_comp, cov, fset


def build_gmm_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "pca",
    n_components: float | int | None = 0.90,
) -> Pipeline:
    """Return an unfitted, picklable GMM clustering pipeline accepting raw H2 columns."""
    from src.clustering.models import engineer_cluster_features

    p = {**GMM_BASELINE_PARAMS, **params}
    raw_k = p.get("n_components", p.get("n_clusters", 3))
    k, cov, fset = validate_gmm_params(raw_k, p["covariance_type"], p["feature_set"])

    if fset == "non_price_7":
        eng_fn = engineer_gmm_tuned_features
        fs_dict = GMM_TUNED_FEATURE_SET
    else:
        eng_fn = engineer_cluster_features
        fs_dict = FEATURE_SET

    est = GaussianMixture(
        n_components=k,
        covariance_type=cov,
        n_init=int(p.get("n_init", 1)),
        max_iter=int(p.get("max_iter", 100)),
        random_state=SEED,
    )

    steps: list[tuple[str, Any]] = [
        ("engineer", FunctionTransformer(eng_fn, validate=False)),
        ("prep", build_preprocessor(fs_dict)),
    ]
    if feature_space == "pca" and n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, random_state=SEED)))
    steps.append(("clusterer", est))
    return Pipeline(steps)
