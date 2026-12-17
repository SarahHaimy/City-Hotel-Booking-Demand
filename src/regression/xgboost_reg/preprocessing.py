"""Picklable preprocessing builders for XGBoost ADR regression.

Supports three categorical encoding strategies:
  * "ohe": frequency-grouped OneHotEncoder (also automatic numeric fallback for PCA)
  * "target_ohe": cross-fitted TargetEncoder for high-cardinality Agent + OHE for others
  * "native_cat": pandas CategoricalDtype transformer for XGBoost native categorical splits
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.config import SEED
from src.regression.xgboost_reg.features import XGBRegressionConfig, xgb_feature_groups
from src.registry.specs import FeatureSpace


class NativeCategoryTransformer(BaseEstimator, TransformerMixin):
    """Prepare numeric float64 + fixed pandas CategoricalDtype columns for XGBoost.

    Learns the exact category vocabularies on training data only; unseen categories
    at inference map cleanly to NaN so XGBoost routes them via its learned default
    branch direction. Fully picklable and exposes `get_feature_names_out()`.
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
            dtype = self.cat_dtypes_[col]
            s = X[col].astype("string")
            s_known = s.where(s.isin(dtype.categories)).astype(object)
            out[col] = pd.Categorical(s_known, dtype=dtype)
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return self.feature_names_out_


def _one_hot(min_frequency: int) -> OneHotEncoder:
    return OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=min_frequency,
        sparse_output=False,
    )


def build_xgb_preprocessor(
    cfg: XGBRegressionConfig,
    feature_space: FeatureSpace = "original",
) -> BaseEstimator:
    """Return an unfitted preprocessing transformer for the engineered frame."""
    groups = xgb_feature_groups(cfg)
    effective_encoding = "ohe" if feature_space == "pca" else cfg.cat_encoding

    if effective_encoding == "native_cat":
        return NativeCategoryTransformer(
            num_cols=tuple(groups["numeric"]),
            cat_cols=tuple(groups["categorical"] + groups["agent"]),
        )

    if feature_space == "pca" or cfg.feature_set == "ols_exact":
        num_step: Any = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
    else:
        num_step = "passthrough"

    if effective_encoding == "target_ohe":
        agent_step: Any = TargetEncoder(
            target_type="continuous",
            smooth="auto",
            cv=KFold(n_splits=5, shuffle=True, random_state=SEED),
        )
    else:
        agent_step = _one_hot(cfg.agent_min_frequency)

    transformers = [
        ("num", num_step, list(groups["numeric"])),
        ("cat", _one_hot(cfg.other_min_frequency), list(groups["categorical"])),
        ("agent", agent_step, list(groups["agent"])),
    ]
    return ColumnTransformer(transformers, remainder="drop")
