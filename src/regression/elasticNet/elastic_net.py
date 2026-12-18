"""ElasticNet (L1 + L2) ADR regression pipeline and diagnostics.

Builds directly on the shared stateless feature engineering and preprocessing
from ``src/regression/linear_regression/``, defaulting to OLS's best feature
configuration from ``miscellaneous/linear_regression_baseline_report.pdf``:

    log_target=True, iqr_factor=None, seasonality="month", nights="log_share",
    agent_min_frequency=10, other_min_frequency=20,
    use_repeated_guest=True, use_prior_cancel=False

All builders are top-level functions so ``joblib`` can pickle fitted pipelines
cleanly across CLI, GUI, and ArtifactStore workflows.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import SEED
from src.regression.linear_regression.features import (
    FORBIDDEN_COLUMNS,
    NIGHTS_OPTIONS,
    RAW_INPUT_COLUMNS,
    SEASONALITY_OPTIONS,
    RegressionConfig,
    engineer_features,
)
from src.regression.linear_regression.linear_regression import (
    _clip_nonnegative,
    _expm1_clip,
    _identity,
)
from src.regression.linear_regression.preprocessing import build_preprocessor
from src.registry.specs import FeatureSpace

# Winning feature & preprocessing config from the 480-combination OLS ablation
# (miscellaneous/linear_regression_baseline_report.pdf, Section 7).
BEST_OLS_FEATURE_DEFAULTS: dict[str, Any] = {
    "log_target": True,
    "iqr_factor": None,
    "seasonality": "month",
    "nights": "log_share",
    "agent_min_frequency": 10,
    "other_min_frequency": 20,
    "use_repeated_guest": True,
    "use_prior_cancel": False,
}

# Sensible non-degenerate baseline on log1p(ADR) (std ~ 0.35, so sklearn's
# default alpha=1.0 would zero out every coefficient).
ELASTIC_NET_BASELINE_PARAMS: dict[str, Any] = {
    "alpha": 0.001,
    "l1_ratio": 0.5,
    "max_iter": 20000,
    "tol": 1e-4,
    **{k: v for k, v in BEST_OLS_FEATURE_DEFAULTS.items() if k != "iqr_factor"},
}

# Validated 5-fold CV winner on official H2 training split (Option A search):
# Val RMSE 20.1590 / R2 0.7379, Test RMSE 20.2594 / R2 0.7442 (beats OLS 20.4234).
ELASTIC_NET_TUNED_PARAMS: dict[str, Any] = {
    "alpha": 2e-5,
    "l1_ratio": 0.05,
    "max_iter": 20000,
    "tol": 1e-4,
    **{k: v for k, v in BEST_OLS_FEATURE_DEFAULTS.items() if k != "iqr_factor"},
    "agent_min_frequency": 1,
}

# Option A CV search space: tune regularization strength, L1/L2 mix, and finer
# Agent one-hot thresholds (report §11 noted Agent RMSE was still falling at 10).
ELASTIC_NET_SEARCH_SPACE: dict[str, list[Any]] = {
    "alpha": [2e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3],
    "l1_ratio": [0.05, 0.25, 0.5, 0.75, 1.0],
    "agent_min_frequency": [1, 5, 10],
}


@dataclass
class ElasticNetConfig:
    """Hyperparameters and feature configuration for ElasticNet ADR regression."""

    # ElasticNet regularization parameters
    alpha: float = 0.001
    l1_ratio: float = 0.5
    max_iter: int = 20000
    tol: float = 1e-4

    # Feature & preprocessing choices (defaulting to OLS's best configuration)
    log_target: bool = True
    iqr_factor: float | None = None
    seasonality: str = "month"
    nights: str = "log_share"
    agent_min_frequency: int = 10
    other_min_frequency: int = 20
    use_repeated_guest: bool = True
    use_prior_cancel: bool = False

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            raise ValueError("alpha must be strictly positive.")
        if not (0.0 < self.l1_ratio <= 1.0):
            raise ValueError("l1_ratio must be in (0.0, 1.0].")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be a positive integer.")
        if self.tol <= 0:
            raise ValueError("tol must be strictly positive.")
        if self.seasonality not in SEASONALITY_OPTIONS:
            raise ValueError(f"seasonality must be one of {SEASONALITY_OPTIONS}.")
        if self.nights not in NIGHTS_OPTIONS:
            raise ValueError(f"nights must be one of {NIGHTS_OPTIONS}.")
        if self.agent_min_frequency < 1:
            raise ValueError("agent_min_frequency must be >= 1.")
        if self.other_min_frequency < 1:
            raise ValueError("other_min_frequency must be >= 1.")
        if self.iqr_factor is not None and self.iqr_factor <= 0:
            raise ValueError("iqr_factor must be positive or None.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_regression_config(self) -> RegressionConfig:
        """Convert feature/preprocessing choices to the shared RegressionConfig."""
        return RegressionConfig(
            log_target=bool(self.log_target),
            iqr_factor=self.iqr_factor,
            seasonality=str(self.seasonality),
            nights=str(self.nights),
            agent_min_frequency=int(self.agent_min_frequency),
            other_min_frequency=int(self.other_min_frequency),
            use_repeated_guest=bool(self.use_repeated_guest),
            use_prior_cancel=bool(self.use_prior_cancel),
        )

    @classmethod
    def from_params(cls, params: dict[str, Any] | None = None) -> "ElasticNetConfig":
        """Build an ElasticNetConfig from a ModelSpec params dictionary."""
        raw = params or {}
        known = {f.name for f in fields(cls)}
        filtered: dict[str, Any] = {}
        for key in known:
            if key not in raw or raw[key] is None:
                continue
            val = raw[key]
            if key in ("alpha", "l1_ratio", "tol", "iqr_factor"):
                filtered[key] = float(val)
            elif key in ("max_iter", "agent_min_frequency", "other_min_frequency"):
                filtered[key] = int(val)
            elif key in ("log_target", "use_repeated_guest", "use_prior_cancel"):
                filtered[key] = bool(val)
            else:
                filtered[key] = str(val)
        return cls(**filtered)


def build_elastic_net_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "original",
    n_components: float | int | None = None,
) -> TransformedTargetRegressor:
    """Build an unfitted ElasticNet pipeline accepting raw H2 booking columns."""
    cfg = ElasticNetConfig.from_params(params)
    reg_cfg = cfg.to_regression_config()

    steps: list[tuple[str, Any]] = [
        ("engineer", FunctionTransformer(engineer_features, validate=False)),
        ("preprocess", build_preprocessor(reg_cfg)),
    ]
    if feature_space == "pca":
        nc = 0.90 if n_components is None else n_components
        steps.append(("pca", PCA(n_components=nc, random_state=SEED)))

    steps.append(
        (
            "regressor",
            ElasticNet(
                alpha=cfg.alpha,
                l1_ratio=cfg.l1_ratio,
                max_iter=cfg.max_iter,
                tol=cfg.tol,
                precompute=True,
                random_state=SEED,
            ),
        )
    )

    pipe = Pipeline(steps)
    func, inv = (np.log1p, _expm1_clip) if cfg.log_target else (_identity, _clip_nonnegative)
    return TransformedTargetRegressor(
        regressor=pipe,
        func=func,
        inverse_func=inv,
        check_inverse=False,
    )


def sparsity_summary(fitted_model: Any, eps: float = 1e-8) -> dict[str, Any]:
    """Summarize ElasticNet coefficient sparsity and regularization norms."""
    pipe = getattr(fitted_model, "regressor_", fitted_model)
    est = pipe.named_steps["regressor"]
    coef = np.asarray(est.coef_, dtype=float).ravel()

    n_features = int(coef.size)
    n_nonzero = int(np.sum(np.abs(coef) > eps))
    n_zero = n_features - n_nonzero
    sparsity_pct = (100.0 * n_zero / n_features) if n_features > 0 else 0.0

    return {
        "n_features": n_features,
        "n_nonzero": n_nonzero,
        "n_zero": n_zero,
        "sparsity_pct": round(float(sparsity_pct), 2),
        "l1_norm": float(np.sum(np.abs(coef))),
        "l2_norm": float(np.linalg.norm(coef)),
        "intercept": float(est.intercept_),
        "alpha": float(est.alpha),
        "l1_ratio": float(est.l1_ratio),
        "n_iter": int(getattr(est, "n_iter_", 0)),
    }


def coefficient_table(fitted_model: Any, eps: float = 1e-8) -> pd.DataFrame:
    """Return sorted feature coefficients with an explicit zeroed-out indicator."""
    pipe = getattr(fitted_model, "regressor_", fitted_model)
    est = pipe.named_steps["regressor"]
    coef = np.asarray(est.coef_, dtype=float).ravel()

    if "pca" in pipe.named_steps:
        names = [f"PC{i + 1}" for i in range(len(coef))]
    else:
        names = [str(f) for f in pipe.named_steps["preprocess"].get_feature_names_out()]

    table = pd.DataFrame(
        {
            "feature": names,
            "coefficient": coef,
            "is_zero": np.abs(coef) <= eps,
        }
    )
    order = table["coefficient"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


__all__ = [
    "BEST_OLS_FEATURE_DEFAULTS",
    "ELASTIC_NET_BASELINE_PARAMS",
    "ELASTIC_NET_SEARCH_SPACE",
    "ELASTIC_NET_TUNED_PARAMS",
    "FORBIDDEN_COLUMNS",
    "RAW_INPUT_COLUMNS",
    "ElasticNetConfig",
    "build_elastic_net_pipeline",
    "coefficient_table",
    "sparsity_summary",
]
