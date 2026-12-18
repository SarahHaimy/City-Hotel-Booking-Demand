"""Picklable preprocessing builders for the XGBoost cancellation classifier.

Supports three categorical encoding strategies:
  * "ohe": frequency-grouped OneHotEncoder (also automatic numeric fallback for PCA/LDA)
  * "native_cat": pandas CategoricalDtype transformer for XGBoost native categorical splits
  * "target_ohe": cross-fitted binary TargetEncoder for high-cardinality Agent (when enabled)
    + OneHotEncoder for low-cardinality categoricals (or TargetEncoder on categoricals when
    Agent is disabled)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.classification.xgboost_clf.features import (
    XGBClassificationConfig,
    xgb_clf_feature_groups,
)
from src.config import SEED
from src.registry.specs import FeatureSpace


class NativeCategoryTransformer(BaseEstimator, TransformerMixin):
    """Prepare numeric float64 + fixed pandas CategoricalDtype columns for XGBoost.

    Learns category vocabularies strictly on training data; unseen categories at
    inference become NaN so XGBoost routes them via its learned default branch.
    Fully picklable and exposes `get_feature_names_out()`.
    """

    def __init__(
        self,
        num_cols: tuple[str, ...] = (),
        cat_cols: tuple[str, ...] = (),
    ) -> None:
        self.num_cols = num_cols
        self.cat_cols = cat_cols

    def fit(self, X: pd.DataFrame, y: Any = None) -> "NativeCategoryTransformer":
        self.cat_dtypes_: dict[str, pd.CategoricalDtype] = {}
        for col in self.cat_cols:
            vals = X[col].astype("string").dropna().unique().tolist()
            cats = sorted({str(v) for v in vals})
            self.cat_dtypes_[col] = pd.CategoricalDtype(categories=cats)
        self.feature_names_out_ = np.asarray(
            list(self.num_cols) + list(self.cat_cols), dtype=object
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, Any] = {}
        for col in self.num_cols:
            out[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
        for col in self.cat_cols:
            s = X[col].astype("string").astype(object)
            out[col] = pd.Categorical(s, dtype=self.cat_dtypes_[col])
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_out_


def _one_hot(min_frequency: int | None) -> OneHotEncoder:
    if min_frequency is None or min_frequency <= 1:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=min_frequency,
        sparse_output=False,
    )


def build_xgb_clf_preprocessor(
    cfg: XGBClassificationConfig,
    feature_space: FeatureSpace = "original",
) -> BaseEstimator:
    """Return an unfitted preprocessing transformer for the engineered frame."""
    groups = xgb_clf_feature_groups(cfg)
    needs_dense_numeric = feature_space in ("pca", "lda")
    effective_encoding = "ohe" if needs_dense_numeric else cfg.cat_encoding

    if effective_encoding == "native_cat":
        return NativeCategoryTransformer(
            num_cols=tuple(groups["numeric"]),
            cat_cols=tuple(groups["categorical"] + groups["agent"]),
        )

    if needs_dense_numeric:
        num_step: Any = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
    elif cfg.feature_set == "gnb_exact":
        num_step = SimpleImputer(strategy="median")
    else:
        num_step = "passthrough"

    # For gnb_exact without extra min_frequency pruning, mirror GaussianNB's plain OHE
    cat_min_freq = None if cfg.feature_set == "gnb_exact" else cfg.other_min_frequency

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", num_step, list(groups["numeric"])),
    ]

    if effective_encoding == "target_ohe":
        te_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        if groups["agent"]:
            transformers.append(("cat", _one_hot(cat_min_freq), list(groups["categorical"])))
            transformers.append(
                (
                    "agent",
                    TargetEncoder(
                        target_type="binary",
                        smooth="auto",
                        cv=te_cv,
                    ),
                    list(groups["agent"]),
                )
            )
        else:
            transformers.append(
                (
                    "cat",
                    TargetEncoder(
                        target_type="binary",
                        smooth="auto",
                        cv=te_cv,
                    ),
                    list(groups["categorical"]),
                )
            )
    else:
        transformers.append(("cat", _one_hot(cat_min_freq), list(groups["categorical"])))
        if groups["agent"]:
            transformers.append(
                ("agent", _one_hot(cfg.agent_min_frequency), list(groups["agent"]))
            )

    return ColumnTransformer(transformers, remainder="drop")


__all__ = [
    "NativeCategoryTransformer",
    "build_xgb_clf_preprocessor",
]
