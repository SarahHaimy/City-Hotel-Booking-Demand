"""Agglomerative Hierarchical Clustering package for City Hotel (H2) guest segmentation."""
from src.clustering.agglomerative.pipeline import (
    VALID_LINKAGES,
    VALID_METRICS,
    build_agglomerative_pipeline,
    scipy_linkage_params,
    validate_agglomerative_params,
)

__all__ = [
    "VALID_LINKAGES",
    "VALID_METRICS",
    "build_agglomerative_pipeline",
    "scipy_linkage_params",
    "validate_agglomerative_params",
]
