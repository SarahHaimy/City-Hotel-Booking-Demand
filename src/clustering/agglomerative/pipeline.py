"""Sklearn Pipeline builder and parameter validation for Agglomerative Hierarchical Clustering.

Design notes:
- Reuses the exact leakage-free feature engineering (`engineer_cluster_features`) and
  ColumnTransformer (`build_preprocessor(FEATURE_SET)`) from the K-Means track so all
  clustering algorithms are evaluated in an identical, apples-to-apples feature space.
- All callables passed into the Pipeline are top-level functions (no lambdas) so
  `joblib.dump` / `joblib.load` work reliably across CLI, GUI, and ArtifactStore.
- `AgglomerativeClustering` is transductive (exposes `.labels_` / `.fit_predict()`,
  no out-of-sample `.predict()`), so its registered `ModelSpec` sets
  `supports_predict_new=False` and `recommended_max_rows=6000` (from `config.yaml`).
"""
from __future__ import annotations

from typing import Any

from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.clustering.k_means.features import FEATURE_SET
from src.clustering.k_means.preprocessing import build_preprocessor
from src.config import SEED
from src.registry.specs import FeatureSpace

VALID_LINKAGES: tuple[str, ...] = ("ward", "complete", "average", "single")
VALID_METRICS: tuple[str, ...] = ("euclidean", "manhattan", "cosine")

# SciPy `hierarchy.linkage` uses "cityblock" where scikit-learn uses "manhattan".
_SKLEARN_TO_SCIPY_METRIC: dict[str, str] = {
    "euclidean": "euclidean",
    "manhattan": "cityblock",
    "cosine": "cosine",
}


def validate_agglomerative_params(linkage: str, metric: str) -> tuple[str, str]:
    """Validate `(linkage, metric)` compatibility for scikit-learn AgglomerativeClustering.

    Ward linkage minimizes within-cluster Euclidean sum-of-squares (variance) and therefore
    is mathematically defined only for Euclidean distance.
    """
    lnk = str(linkage).strip().lower()
    met = str(metric).strip().lower()
    if lnk not in VALID_LINKAGES:
        raise ValueError(f"Unsupported linkage '{linkage}'. Expected one of {VALID_LINKAGES}.")
    if met not in VALID_METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Expected one of {VALID_METRICS}.")
    if lnk == "ward" and met != "euclidean":
        raise ValueError(
            f"Invalid combination linkage='ward' with metric='{met}': "
            "Ward linkage requires metric='euclidean'."
        )
    return lnk, met


def scipy_linkage_params(linkage: str = "ward", metric: str = "euclidean") -> tuple[str, str]:
    """Convert validated sklearn `(linkage, metric)` names to SciPy `hierarchy.linkage` kwargs."""
    lnk, met = validate_agglomerative_params(linkage, metric)
    return lnk, _SKLEARN_TO_SCIPY_METRIC[met]


def build_agglomerative_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "pca",
    n_components: float | int | None = 0.90,
) -> Pipeline:
    # Deferred import avoids circular import while keeping the canonical picklable function path.
    from src.clustering.models import engineer_cluster_features

    n_clusters = int(params.get("n_clusters", 3))
    if n_clusters < 2:
        raise ValueError(f"n_clusters must be >= 2, got {n_clusters}.")

    linkage_name, metric_name = validate_agglomerative_params(
        params.get("linkage", "ward"),
        params.get("metric", "euclidean"),
    )

    est = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_name,
        metric=metric_name,
    )

    steps: list[tuple[str, Any]] = [
        ("engineer", FunctionTransformer(engineer_cluster_features, validate=False)),
        ("prep", build_preprocessor(FEATURE_SET)),
    ]
    if feature_space == "pca" and n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, random_state=SEED)))
    steps.append(("clusterer", est))
    return Pipeline(steps)
