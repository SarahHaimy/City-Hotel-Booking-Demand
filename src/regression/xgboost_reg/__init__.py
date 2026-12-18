"""XGBoost ADR regression module (feature engineering, preprocessing, ablations, and Optuna tuning)."""
from __future__ import annotations

from src.regression.xgboost_reg.features import (
    XGB_RAW_INPUT_COLUMNS,
    XGBRegressionConfig,
    assert_no_leakage,
    engineer_xgb_features,
    xgb_feature_groups,
)
from src.regression.xgboost_reg.preprocessing import (
    NativeCategoryTransformer,
    build_xgb_preprocessor,
)

__all__ = [
    "NativeCategoryTransformer",
    "XGBRegressionConfig",
    "XGB_RAW_INPUT_COLUMNS",
    "assert_no_leakage",
    "build_xgb_preprocessor",
    "engineer_xgb_features",
    "xgb_feature_groups",
]
