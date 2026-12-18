"""XGBoost cancellation classifier package (`xgboost_clf`)."""
from __future__ import annotations

from src.classification.xgboost_clf.features import (
    CLF_FORBIDDEN_COLUMNS,
    CORE_CLF_FEATURES,
    XGBClassificationConfig,
    assert_no_leakage,
    engineer_xgb_clf_features,
    xgb_clf_feature_groups,
)
from src.classification.xgboost_clf.preprocessing import (
    NativeCategoryTransformer,
    build_xgb_clf_preprocessor,
)

__all__ = [
    "CLF_FORBIDDEN_COLUMNS",
    "CORE_CLF_FEATURES",
    "NativeCategoryTransformer",
    "XGBClassificationConfig",
    "assert_no_leakage",
    "build_xgb_clf_preprocessor",
    "engineer_xgb_clf_features",
    "xgb_clf_feature_groups",
]
