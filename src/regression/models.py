"""Registered regression model adapter wrapping the implemented Linear Regression ADR pipeline.

When teammates implement additional Milestone 2 regressors, register them here following
`docs/MODEL_CONTRACT.md` and they will appear across the GUI automatically.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from src.config import SEED
from src.regression.elasticNet.elastic_net import (
    ELASTIC_NET_BASELINE_PARAMS,
    ELASTIC_NET_SEARCH_SPACE,
    ELASTIC_NET_TUNED_PARAMS,
    build_elastic_net_pipeline,
)
from src.regression.knn.knn_reg import (
    KNN_BASELINE_PARAMS,
    KNN_SEARCH_SPACE,
    KNN_TUNED_PARAMS,
    build_knn_pipeline,
)
from src.regression.linear_regression.features import (
    FORBIDDEN_COLUMNS,
    RAW_INPUT_COLUMNS,
    RegressionConfig,
    engineer_features,
)
from src.regression.linear_regression.linear_regression import (
    _clip_nonnegative,
    _expm1_clip,
    _identity,
)
from src.regression.linear_regression.preprocessing import build_preprocessor
from src.regression.random_forest.model import (
    BASELINE_PARAMS as RF_BASELINE_PARAMS,
    TUNED_PARAMS as RF_TUNED_PARAMS,
    REQUIRED_INPUTS as RF_REQUIRED_INPUTS,
    build_pipeline as build_random_forest_pipeline,
)
from src.regression.xgboost_reg.features import (
    XGB_RAW_INPUT_COLUMNS,
    XGBRegressionConfig,
    engineer_xgb_features,
)
from src.regression.xgboost_reg.preprocessing import build_xgb_preprocessor
from src.registry.registry import register_model
from src.registry.specs import FeatureSpace, ModelOptionSpec, ModelSpec, ParamSpec


def run_linear_regression_variants(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    with_optional: bool = False,
    tol: float = 0.005,
    progress_cb: Any = None,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Run Linear Regression's sequential variant ablation (Tests 1-5, optional Test 6).

    Pure function: does not touch global output directories; returns (winning_params, extra_tables).
    """
    from dataclasses import replace

    from src.regression.linear_regression.train import VARIANT_TESTS, choose_winner, fit_and_score

    tests = [1, 2, 3, 4, 5, 6] if with_optional else [1, 2, 3, 4, 5]
    cfg = RegressionConfig()
    extra_tables: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict[str, Any]] = []

    for idx, number in enumerate(tests):
        name, options = VARIANT_TESTS[number]
        if progress_cb:
            progress_cb(idx / len(tests), f"Running variant test {number}/{len(tests)} ({name})…")
        rows: list[dict[str, Any]] = []
        for label, overrides in options:
            row, *_ = fit_and_score(replace(cfg, **overrides), train_df, val_df)
            rows.append({"variant": label, **row})

        winner = choose_winner(rows, tol)
        for i, row in enumerate(rows):
            row["selected"] = i == winner
        extra_tables[f"test{number}_{name}"] = pd.DataFrame(rows)
        cfg = replace(cfg, **options[winner][1])
        summary_rows.append(
            {
                "test": number,
                "name": name,
                "winner": options[winner][0],
                "val_RMSE": rows[winner]["val_RMSE"],
                "val_MAE": rows[winner]["val_MAE"],
                "val_R2": rows[winner]["val_R2"],
            }
        )

    extra_tables["variant_summary"] = pd.DataFrame(summary_rows)
    return cfg.to_dict(), extra_tables


def _cfg_from_params(params: dict[str, Any]) -> RegressionConfig:
    return RegressionConfig(
        log_target=bool(params.get("log_target", True)),
        iqr_factor=params.get("iqr_factor", None),
        seasonality=str(params.get("seasonality", "month")),
        nights=str(params.get("nights", "log_share")),
        agent_min_frequency=int(params.get("agent_min_frequency", 10)),
        other_min_frequency=int(params.get("other_min_frequency", 20)),
        use_repeated_guest=bool(params.get("use_repeated_guest", True)),
        use_prior_cancel=bool(params.get("use_prior_cancel", False)),
    )


def build_linear_regression_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "original",
    n_components: float | int | None = None,
) -> TransformedTargetRegressor:
    cfg = _cfg_from_params(params)
    steps: list[tuple[str, Any]] = [
        ("engineer", FunctionTransformer(engineer_features, validate=False)),
        ("preprocess", build_preprocessor(cfg)),
    ]
    if feature_space == "pca":
        nc = 0.90 if n_components is None else n_components
        steps.append(("pca", PCA(n_components=nc, random_state=SEED)))
    steps.append(("regressor", LinearRegression()))

    pipe = Pipeline(steps)
    func, inv = (np.log1p, _expm1_clip) if cfg.log_target else (_identity, _clip_nonnegative)
    return TransformedTargetRegressor(
        regressor=pipe, func=func, inverse_func=inv, check_inverse=False
    )


register_model(
    ModelSpec(
        model_id="linear_regression",
        task="regression",
        display_name="Linear Regression (OLS)",
        family="linear",
        description=(
            "Implemented ADR regression pipeline (`src/regression/linear_regression/`) wrapping stateless "
            "seasonality & stay-duration engineering, median imputation, scaling, frequency-grouped OneHotEncoder, "
            "and Ordinary Least Squares inside TransformedTargetRegressor."
        ),
        assumptions_and_pros=(
            "Fast, deterministic closed-form fit with interpretable feature coefficients; "
            "6-stage variant ablation selected log1p(ADR) target transform + Agent min_frequency=10."
        ),
        required_inputs=list(RAW_INPUT_COLUMNS),
        forbidden_inputs=list(FORBIDDEN_COLUMNS),
        params=[
            ParamSpec("log_target", "Log1p Target Transform", "bool", True, help="Predict log(1+ADR) and invert via expm1 clipped at 0."),
            ParamSpec("seasonality", "Seasonality Encoding", "choice", "month", choices=("month", "harmonics"), help="One-hot month vs Fourier day-of-year harmonics."),
            ParamSpec("nights", "Stay Duration Representation", "choice", "log_share", choices=("log_share", "raw")),
            ParamSpec("agent_min_frequency", "Agent Min Frequency", "int", 10, low=5, high=250, step=5),
            ParamSpec("other_min_frequency", "Categorical Min Frequency", "int", 20, low=5, high=100, step=5),
            ParamSpec("use_repeated_guest", "Include Repeated Guest Flag", "bool", True),
            ParamSpec("use_prior_cancel", "Include Prior Cancel Flag", "bool", False),
        ],
        baseline_params={
            "log_target": False,
            "seasonality": "month",
            "nights": "log_share",
            "agent_min_frequency": 50,
            "other_min_frequency": 20,
            "use_repeated_guest": True,
            "use_prior_cancel": True,
        },
        tuned_params={
            "log_target": True,
            "seasonality": "month",
            "nights": "log_share",
            "agent_min_frequency": 10,
            "other_min_frequency": 20,
            "use_repeated_guest": True,
            "use_prior_cancel": False,
        },
        search_space={
            "log_target": [False, True],
            "seasonality": ["month", "harmonics"],
            "nights": ["log_share", "raw"],
            "agent_min_frequency": [10, 25, 50, 100],
            "use_prior_cancel": [False, True],
        },
        default_scoring="neg_root_mean_squared_error",
        build_pipeline=build_linear_regression_pipeline,
        cost_hint="fast",
        track_origin="milestone_1",
        supported_actions=("train", "tune", "evaluate"),
        cli_options=[
            ModelOptionSpec(
                flag="--variants",
                dest="variants",
                kind="bool",
                default=False,
                help="Run sequential 5-stage ablation variant tests before fitting the winning config.",
            ),
            ModelOptionSpec(
                flag="--with-optional",
                dest="with_optional",
                kind="bool",
                default=False,
                help="Include optional Test 6 (night features) when --variants is enabled.",
                requires="variants",
            ),
            ModelOptionSpec(
                flag="--tol",
                dest="tol",
                kind="float",
                default=0.005,
                help="Relative validation RMSE improvement tolerance for --variants winner selection.",
                requires="variants",
            ),
        ],
    )
)

# ----------------------------------------------------------------------------
# ElasticNet Regression (Milestone 2 Suite)
# ----------------------------------------------------------------------------
register_model(
    ModelSpec(
        model_id="elastic_net",
        task="regression",
        display_name="ElasticNet Regression (L1 + L2)",
        family="linear",
        description=(
            "Regularized linear ADR regressor (`src/regression/elasticNet/`) combining L1 (Lasso) "
            "and L2 (Ridge) penalties on top of the shared stateless feature engineering, StandardScaler, "
            "and frequency-grouped OneHotEncoder inside TransformedTargetRegressor."
        ),
        assumptions_and_pros=(
            "Defaults to OLS's best feature strategy (log1p ADR, month one-hot, log+share nights, "
            "repeated guest flag); L1+L2 regularization stabilizes collinear one-hot blocks, enables "
            "sparsity/feature selection, and safely explores finer Agent frequency thresholds (< 10)."
        ),
        required_inputs=list(RAW_INPUT_COLUMNS),
        forbidden_inputs=list(FORBIDDEN_COLUMNS),
        params=[
            ParamSpec("alpha", "Regularization Strength (alpha)", "log_float", 0.001, low=1e-6, high=10.0, help="Overall L1+L2 penalty multiplier (on log1p(ADR) scale, meaningful values are ~1e-5 to 1e-1)."),
            ParamSpec("l1_ratio", "L1 Ratio (Lasso vs Ridge)", "float", 0.5, low=0.01, high=1.0, step=0.05, help="Mix between Ridge (near 0) and Lasso (1.0)."),
            ParamSpec("max_iter", "Max Iterations", "int", 20000, low=500, high=50000, step=500, help="Coordinate descent iteration limit."),
            ParamSpec("log_target", "Log1p Target Transform", "bool", True, help="Predict log(1+ADR) and invert via expm1 clipped at 0."),
            ParamSpec("agent_min_frequency", "Agent Min Frequency", "int", 10, low=1, high=250, step=1, help="Minimum bookings for an Agent to keep its own indicator column."),
            ParamSpec("other_min_frequency", "Categorical Min Frequency", "int", 20, low=5, high=100, step=5),
            ParamSpec("seasonality", "Seasonality Encoding", "choice", "month", choices=("month", "harmonics"), help="One-hot month vs Fourier day-of-year harmonics."),
            ParamSpec("nights", "Stay Duration Representation", "choice", "log_share", choices=("log_share", "raw")),
            ParamSpec("use_repeated_guest", "Include Repeated Guest Flag", "bool", True),
            ParamSpec("use_prior_cancel", "Include Prior Cancel Flag", "bool", False),
        ],
        baseline_params=dict(ELASTIC_NET_BASELINE_PARAMS),
        tuned_params=dict(ELASTIC_NET_TUNED_PARAMS),
        search_space={k: list(v) for k, v in ELASTIC_NET_SEARCH_SPACE.items()},
        default_scoring="neg_root_mean_squared_error",
        build_pipeline=build_elastic_net_pipeline,
        cost_hint="fast",
        track_origin="milestone_2_suite",
        supported_actions=("train", "tune", "evaluate"),
        cli_options=[
            ModelOptionSpec(
                flag="--alpha",
                dest="alpha",
                kind="float",
                default=None,
                help="Override ElasticNet regularization strength alpha (> 0).",
            ),
            ModelOptionSpec(
                flag="--l1-ratio",
                dest="l1_ratio",
                kind="float",
                default=None,
                help="Override ElasticNet L1/L2 mixing ratio in (0, 1].",
            ),
            ModelOptionSpec(
                flag="--agent-min-freq",
                dest="agent_min_freq",
                kind="int",
                default=None,
                help="Override Agent one-hot min_frequency (>= 1; default 10).",
            ),
        ],
    )
)


# ----------------------------------------------------------------------------
# XGBoost Regressor (Milestone 2 Suite)
# ----------------------------------------------------------------------------
def _xgb_cfg_from_params(params: dict[str, Any]) -> XGBRegressionConfig:
    return XGBRegressionConfig(
        feature_set=str(params.get("feature_set", "tree_basic")),
        cat_encoding=str(params.get("cat_encoding", "ohe")),
        log_target=bool(params.get("log_target", False)),
        objective=str(params.get("objective", "reg:squarederror")),
        agent_min_frequency=int(params.get("agent_min_frequency", 10)),
        other_min_frequency=int(params.get("other_min_frequency", 20)),
        use_prev_not_canceled=bool(params.get("use_prev_not_canceled", False)),
    )


def build_xgboost_reg_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "original",
    n_components: float | int | None = None,
) -> TransformedTargetRegressor:
    cfg = _xgb_cfg_from_params(params)
    enable_cat = (cfg.cat_encoding == "native_cat") and (feature_space != "pca")

    est_kwargs: dict[str, Any] = {
        "n_estimators": int(params.get("n_estimators", 100)),
        "learning_rate": float(params.get("learning_rate", 0.3)),
        "max_depth": int(params.get("max_depth", 6)),
        "min_child_weight": float(params.get("min_child_weight", 1.0)),
        "gamma": float(params.get("gamma", 0.0)),
        "subsample": float(params.get("subsample", 1.0)),
        "colsample_bytree": float(params.get("colsample_bytree", 1.0)),
        "reg_alpha": float(params.get("reg_alpha", 0.0)),
        "reg_lambda": float(params.get("reg_lambda", 1.0)),
        "objective": cfg.objective,
        "tree_method": "hist",
        "enable_categorical": enable_cat,
        "random_state": SEED,
        "n_jobs": 4,
    }
    if enable_cat:
        est_kwargs["max_cat_to_onehot"] = int(params.get("max_cat_to_onehot", 4))
        est_kwargs["max_cat_threshold"] = int(params.get("max_cat_threshold", 32))

    steps: list[tuple[str, Any]] = [
        ("engineer", FunctionTransformer(engineer_xgb_features, validate=False)),
        ("preprocess", build_xgb_preprocessor(cfg, feature_space=feature_space)),
    ]
    if feature_space == "pca":
        nc = 0.90 if n_components is None else n_components
        steps.append(("pca", PCA(n_components=nc, random_state=SEED)))
    steps.append(("regressor", XGBRegressor(**est_kwargs)))

    pipe = Pipeline(steps)
    func, inv = (np.log1p, _expm1_clip) if cfg.log_target else (_identity, _clip_nonnegative)
    return TransformedTargetRegressor(
        regressor=pipe, func=func, inverse_func=inv, check_inverse=False
    )


register_model(
    ModelSpec(
        model_id="xgboost_reg",
        task="regression",
        display_name="XGBoost Regressor",
        family="boosting",
        description=(
            "Histogram gradient-boosted decision tree regressor (`src/regression/xgboost_reg/`) "
            "built on the same 17 booking-time columns as OLS, pairing tree-tailored calendar/party "
            "features and native categorical splits with Optuna Bayesian TPE optimization."
        ),
        assumptions_and_pros=(
            "Captures non-linear room × season × agency pricing interactions directly in raw EUR ADR "
            "space without feature scaling; Stage 1 ablations selected `tree_rich` + `native_cat` (28 features) "
            "and Stage 2 Optuna TPE (50 trials, 5-fold CV) lowered validation RMSE from 20.23 (OLS) to ~12.9."
        ),
        required_inputs=list(XGB_RAW_INPUT_COLUMNS),
        forbidden_inputs=list(FORBIDDEN_COLUMNS),
        params=[
            ParamSpec("feature_set", "Feature Set", "choice", "tree_rich", choices=("ols_exact", "tree_basic", "tree_rich"), help="Engineered feature representation (all derived strictly from the 17 raw inputs)."),
            ParamSpec("cat_encoding", "Categorical Encoding", "choice", "native_cat", choices=("ohe", "target_ohe", "native_cat"), help="One-Hot, cross-fitted TargetEncoder for Agent + OHE, or XGBoost native categorical splits."),
            ParamSpec("log_target", "Log1p Target Transform", "bool", False, help="Predict log(1+ADR) and invert via expm1 clipped at 0."),
            ParamSpec("n_estimators", "Boosting Rounds (Trees)", "int", 100, low=50, high=2000, step=50),
            ParamSpec("learning_rate", "Learning Rate (eta)", "log_float", 0.3, low=0.01, high=0.5),
            ParamSpec("max_depth", "Max Tree Depth", "int", 6, low=2, high=12, step=1),
            ParamSpec("min_child_weight", "Min Child Weight", "log_float", 1.0, low=0.5, high=50.0),
            ParamSpec("gamma", "Min Split Loss (gamma)", "float", 0.0, low=0.0, high=5.0, step=0.1),
            ParamSpec("subsample", "Row Subsample", "float", 1.0, low=0.5, high=1.0, step=0.05),
            ParamSpec("colsample_bytree", "Column Subsample", "float", 1.0, low=0.4, high=1.0, step=0.05),
            ParamSpec("reg_alpha", "L1 Regularization (alpha)", "log_float", 0.0, low=0.0, high=20.0),
            ParamSpec("reg_lambda", "L2 Regularization (lambda)", "log_float", 1.0, low=1e-2, high=30.0),
            ParamSpec("max_cat_threshold", "Max Categorical Partitions", "int", 32, low=8, high=64, step=8),
        ],
        baseline_params={
            "feature_set": "tree_basic",
            "cat_encoding": "ohe",
            "log_target": False,
            "n_estimators": 100,
            "learning_rate": 0.3,
            "max_depth": 6,
            "min_child_weight": 1.0,
            "gamma": 0.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "max_cat_to_onehot": 4,
            "max_cat_threshold": 32,
        },
        tuned_params={
            "feature_set": "tree_rich",
            "cat_encoding": "native_cat",
            "log_target": False,
            "n_estimators": 1322,
            "learning_rate": 0.03652,
            "max_depth": 9,
            "min_child_weight": 1.12469,
            "gamma": 1.48189,
            "subsample": 0.83575,
            "colsample_bytree": 0.76187,
            "reg_alpha": 4.241e-08,
            "reg_lambda": 11.93,
            "max_cat_to_onehot": 4,
            "max_cat_threshold": 24,
        },
        search_space={
            "regressor__regressor__n_estimators": [300, 700, 1100, 1400],
            "regressor__regressor__learning_rate": [0.03, 0.05, 0.08, 0.12],
            "regressor__regressor__max_depth": [5, 7, 8, 9],
            "regressor__regressor__min_child_weight": [1.0, 3.0, 8.0, 15.0],
            "regressor__regressor__gamma": [0.0, 0.5, 1.5],
            "regressor__regressor__subsample": [0.75, 0.85, 1.0],
            "regressor__regressor__colsample_bytree": [0.65, 0.8, 1.0],
            "regressor__regressor__reg_lambda": [1.0, 5.0, 12.0],
        },
        default_scoring="neg_root_mean_squared_error",
        build_pipeline=build_xgboost_reg_pipeline,
        supports_proba=False,
        supports_predict_new=True,
        supports_pca=True,
        supports_lda=False,
        cost_hint="medium",
        track_origin="milestone_2_suite",
        supported_actions=("train", "tune", "evaluate"),
    )
)


# ----------------------------------------------------------------------------
# Random Forest Regressor (Milestone 2 Suite)
# ----------------------------------------------------------------------------
register_model(
    ModelSpec(
        model_id="random_forest_reg",
        task="regression",
        display_name="Random Forest Regressor",
        family="ensemble",
        description="Predicts ADR by averaging decision trees fitted on booking features.",
        assumptions_and_pros="Captures nonlinear pricing patterns. DepositType is withheld because it incorporates payments and stay cost.",
        required_inputs=RF_REQUIRED_INPUTS,
        forbidden_inputs=[*FORBIDDEN_COLUMNS, "DepositType"],
        params=[
            ParamSpec("n_estimators", "Trees", "int", 100, low=50, high=500, step=50),
            ParamSpec("max_features", "Fraction of features per split", "float", 1.0, low=0.1, high=1.0, step=0.1),
            ParamSpec("min_samples_leaf", "Minimum bookings per leaf", "int", 1, low=1, high=20, step=1),
            ParamSpec("max_depth", "Maximum tree depth (0 = unlimited)", "int", 0, low=0, high=40, step=1),
        ],
        baseline_params=RF_BASELINE_PARAMS,
        tuned_params=RF_TUNED_PARAMS,
        search_space={
            "n_estimators": [100, 200],
            "max_features": [0.5, 0.7, 0.9, 1.0],
            "min_samples_leaf": [1, 2, 4],
            "max_depth": [0, 12, 16],
        },
        default_scoring="neg_root_mean_squared_error",
        build_pipeline=build_random_forest_pipeline,
        cost_hint="slow",
    )
)


# ----------------------------------------------------------------------------
# K-Nearest Neighbors Regressor (Milestone 2 Suite)
# ----------------------------------------------------------------------------
register_model(
    ModelSpec(
        model_id="knn_reg",
        task="regression",
        display_name="K-Nearest Neighbors (KNN)",
        family="instance",
        description=(
            "Non-parametric, distance-based ADR regressor (`src/regression/knn/`) built on top of the "
            "shared stateless feature engineering, median imputation, StandardScaler, frequency-grouped "
            "OneHotEncoder, optional PCA, and KNeighborsRegressor inside TransformedTargetRegressor."
        ),
        assumptions_and_pros=(
            "Makes no global linearity assumption and captures local pricing neighborhoods directly. "
            "Requires standardized numerics, is sensitive to high dimensionality (tested with and without PCA), "
            "and trades instant fit() time for O(n * d) prediction cost."
        ),
        required_inputs=list(RAW_INPUT_COLUMNS),
        forbidden_inputs=list(FORBIDDEN_COLUMNS),
        params=[
            ParamSpec("n_neighbors", "Neighbors (k)", "int", 5, low=1, high=101, step=2, help="Number of nearest training bookings averaged for each prediction."),
            ParamSpec("weights", "Neighbor Weights", "choice", "uniform", choices=("uniform", "distance"), help="Equal weights or inverse-distance weighting."),
            ParamSpec("metric", "Distance Metric", "choice", "euclidean", choices=("euclidean", "manhattan", "cosine"), help="Distance metric in preprocessed feature space."),
            ParamSpec("log_target", "Log1p Target Transform", "bool", True, help="Predict log(1+ADR) and invert via expm1 clipped at 0."),
            ParamSpec("seasonality", "Seasonality Encoding", "choice", "month", choices=("month", "harmonics")),
            ParamSpec("nights", "Stay Duration Representation", "choice", "log_share", choices=("log_share", "raw")),
            ParamSpec("agent_min_frequency", "Agent Min Frequency", "int", 10, low=5, high=250, step=5),
            ParamSpec("other_min_frequency", "Categorical Min Frequency", "int", 20, low=5, high=100, step=5),
            ParamSpec("use_repeated_guest", "Include Repeated Guest Flag", "bool", True),
            ParamSpec("use_prior_cancel", "Include Prior Cancel Flag", "bool", False),
        ],
        baseline_params=dict(KNN_BASELINE_PARAMS),
        tuned_params=dict(KNN_TUNED_PARAMS),
        search_space={k: list(v) for k, v in KNN_SEARCH_SPACE.items()},
        default_scoring="neg_root_mean_squared_error",
        build_pipeline=build_knn_pipeline,
        supports_proba=False,
        supports_predict_new=True,
        supports_pca=True,
        supports_lda=False,
        cost_hint="medium",
        track_origin="milestone_2_suite",
        supported_actions=("train", "tune", "evaluate"),
    )
)
