"""Registered classification model adapters for cancellation prediction.

Includes:
  * `gaussian_nb` — Milestone 1 Gaussian Naive Bayes baseline & tuned classifier
  * `decision_tree` — Milestone 2 CART Decision Tree classifier
  * `xgboost_clf` — Milestone 2 XGBoost gradient-boosted trees classifier

Follows `docs/MODEL_CONTRACT.md` so registered classifiers appear across the CLI and GUI automatically.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.classification.bayes_preprocessing import (
    categorical_features as CLF_CAT_FEATURES,
    features as CLF_FEATURES,
    numerical_features as CLF_NUM_FEATURES,
)
from src.classification.xgboost_clf.features import (
    XGBClassificationConfig,
    engineer_xgb_clf_features,
)
from src.classification.xgboost_clf.preprocessing import build_xgb_clf_preprocessor
from src.config import SEED
from src.data.schema import TASK_FORBIDDEN_COLUMNS
from src.registry.registry import register_model
from src.registry.specs import FeatureSpace, ModelOptionSpec, ModelSpec, ParamSpec

CLF_FORBIDDEN = list(TASK_FORBIDDEN_COLUMNS["classification"])


def sanitize_classification_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless input normalizer inside the classification Pipeline.

    Selects the exact 13 reservation-time features from `src/classification/bayes_preprocessing.py`,
    coerces numerics, and normalizes categorical text while ignoring any extra columns.
    """
    missing = [c for c in CLF_FEATURES if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required classification columns: {missing}")

    out: dict[str, Any] = {}
    for col in CLF_NUM_FEATURES:
        out[col] = pd.to_numeric(X[col], errors="coerce")
    for col in CLF_CAT_FEATURES:
        s = X[col].astype("string").str.strip()
        is_missing = s.isna() | s.str.upper().isin(["NULL", "NAN", ""])
        out[col] = s.mask(is_missing, "Unknown").astype(object)
    return pd.DataFrame(out, index=X.index)


def build_clf_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(CLF_NUM_FEATURES)),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CLF_CAT_FEATURES)),
        ],
        remainder="drop",
    )


def build_gaussian_nb_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "original",
    n_components: float | int | None = None,
) -> Pipeline:
    vs = float(params.get("var_smoothing", 1e-9))
    base = GaussianNB(var_smoothing=vs)
    if bool(params.get("calibrate", False)):
        est: Any = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=5)
    else:
        est = base

    use_scale = feature_space in ("pca", "lda")
    steps: list[tuple[str, Any]] = [
        ("sanitize", FunctionTransformer(sanitize_classification_inputs, validate=False)),
        ("preprocess", build_clf_preprocessor(scale_numeric=use_scale)),
    ]
    if feature_space == "pca":
        nc = 0.90 if n_components is None else n_components
        steps.append(("pca", PCA(n_components=nc, random_state=SEED)))
    elif feature_space == "lda":
        steps.append(("lda", LinearDiscriminantAnalysis(n_components=1)))
    steps.append(("classifier", est))
    return Pipeline(steps)


register_model(
    ModelSpec(
        model_id="gaussian_nb",
        task="classification",
        display_name="Gaussian Naive Bayes",
        family="bayes",
        description=(
            "Implemented cancellation classifier (`src/classification/gaussian_nb_*.py`) pairing one-hot "
            "reservation categories and numerical booking attributes with GaussianNB, variance smoothing "
            "optimization (`1e-5`), optional 5-fold Sigmoid calibration, and decision-threshold tuning."
        ),
        assumptions_and_pros=(
            "Ultra-fast generative classifier; conditional feature independence produces sharp posterior "
            "probabilities that benefit from `var_smoothing`, Sigmoid calibration, and threshold selection."
        ),
        required_inputs=list(CLF_FEATURES),
        forbidden_inputs=CLF_FORBIDDEN,
        params=[
            ParamSpec("var_smoothing", "Variance Smoothing", "log_float", 1e-5, low=1e-10, high=1e-2, help="Portion of largest feature variance added for numerical stability."),
            ParamSpec("calibrate", "Sigmoid Probability Calibration (5-fold)", "bool", False, help="Wrap GaussianNB in CalibratedClassifierCV(method='sigmoid', cv=5)."),
            ParamSpec("threshold", "Decision Threshold", "float", 0.60, low=0.20, high=0.90, step=0.05),
        ],
        baseline_params={"var_smoothing": 1e-9, "calibrate": False, "threshold": 0.50},
        tuned_params={"var_smoothing": 1e-5, "calibrate": False, "threshold": 0.60},
        search_space={"classifier__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 1e-3]},
        default_scoring="f1",
        build_pipeline=build_gaussian_nb_pipeline,
        supports_proba=True,
        supports_pca=True,
        supports_lda=True,
        cost_hint="fast",
        track_origin="milestone_1",
        supported_actions=("train", "tune", "evaluate"),
        cli_options=[
            ModelOptionSpec(
                flag="--calibrate",
                dest="calibrate",
                kind="bool",
                default=False,
                help="Wrap GaussianNB in 5-fold Sigmoid CalibratedClassifierCV.",
            ),
            ModelOptionSpec(
                flag="--var-smoothing",
                dest="var_smoothing",
                kind="float",
                default=None,
                help="Override GaussianNB var_smoothing (e.g. 1e-5).",
            ),
            ModelOptionSpec(
                flag="--threshold",
                dest="threshold",
                kind="float",
                default=None,
                help="Override classification decision threshold (0.0 to 1.0).",
            ),
        ],
    )
)


def build_decision_tree_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "original",
    n_components: float | int | None = None,
) -> Pipeline:
    raw_depth = params.get("max_depth", None)
    max_depth = None if raw_depth in (None, "", "none", "None") or int(raw_depth) <= 0 else int(raw_depth)

    raw_cw = params.get("class_weight", None)
    class_weight = None if raw_cw in (None, "", "none", "None") else str(raw_cw)

    base = DecisionTreeClassifier(
        criterion=str(params.get("criterion", "gini")),
        max_depth=max_depth,
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        ccp_alpha=float(params.get("ccp_alpha", 0.0)),
        class_weight=class_weight,
        random_state=SEED,
    )
    if bool(params.get("calibrate", False)):
        est: Any = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=5)
    else:
        est = base

    use_scale = feature_space in ("pca", "lda")
    steps: list[tuple[str, Any]] = [
        ("sanitize", FunctionTransformer(sanitize_classification_inputs, validate=False)),
        ("preprocess", build_clf_preprocessor(scale_numeric=use_scale)),
    ]
    if feature_space == "pca":
        nc = 0.90 if n_components is None else n_components
        steps.append(("pca", PCA(n_components=nc, random_state=SEED)))
    elif feature_space == "lda":
        steps.append(("lda", LinearDiscriminantAnalysis(n_components=1)))
    steps.append(("classifier", est))
    return Pipeline(steps)


register_model(
    ModelSpec(
        model_id="decision_tree",
        task="classification",
        display_name="Decision Tree",
        family="tree",
        description=(
            "CART classification tree predicting booking cancellations from the 13 leakage-free "
            "reservation-time features with pre-pruning (depth/leaf constraints), cost-complexity "
            "post-pruning (`ccp_alpha`), optional Sigmoid calibration, and threshold tuning."
        ),
        assumptions_and_pros=(
            "Non-parametric and scale-invariant; automatically captures non-linear feature interactions "
            "(e.g., LeadTime × MarketSegment × PreviousCancellations) and yields interpretable rules, "
            "but requires pruning to control variance and smooth leaf probability estimates."
        ),
        required_inputs=list(CLF_FEATURES),
        forbidden_inputs=CLF_FORBIDDEN,
        params=[
            ParamSpec(
                "criterion",
                "Split Criterion",
                "choice",
                "gini",
                choices=("gini", "entropy", "log_loss"),
                help="Impurity function used to evaluate candidate splits.",
            ),
            ParamSpec(
                "max_depth",
                "Max Depth (0 = unlimited)",
                "int",
                10,
                low=0,
                high=40,
                step=1,
                help="Maximum tree depth; set 0 for an unconstrained tree.",
            ),
            ParamSpec(
                "min_samples_split",
                "Min Samples Split",
                "int",
                20,
                low=2,
                high=200,
                step=2,
                help="Minimum number of samples required to split an internal node.",
            ),
            ParamSpec(
                "min_samples_leaf",
                "Min Samples Leaf",
                "int",
                10,
                low=1,
                high=100,
                step=1,
                help="Minimum number of samples required in each leaf node.",
            ),
            ParamSpec(
                "ccp_alpha",
                "Cost-Complexity Alpha",
                "log_float",
                0.0,
                low=0.0,
                high=0.05,
                step=0.0001,
                help="Complexity parameter for Minimal Cost-Complexity Pruning (0 disables post-pruning).",
            ),
            ParamSpec(
                "class_weight",
                "Class Weight",
                "choice",
                "none",
                choices=("none", "balanced"),
                help="Use 'balanced' to weight classes inversely proportional to class frequencies.",
            ),
            ParamSpec(
                "calibrate",
                "Sigmoid Probability Calibration (5-fold)",
                "bool",
                False,
                help="Wrap DecisionTreeClassifier in CalibratedClassifierCV(method='sigmoid', cv=5).",
            ),
            ParamSpec("threshold", "Decision Threshold", "float", 0.50, low=0.20, high=0.90, step=0.05),
        ],
        baseline_params={
            "criterion": "gini",
            "max_depth": 0,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0,
            "class_weight": "none",
            "calibrate": False,
            "threshold": 0.50,
        },
        tuned_params={
            "criterion": "entropy",
            "max_depth": 10,
            "min_samples_split": 25,
            "min_samples_leaf": 30,
            "ccp_alpha": 0.0005,
            "class_weight": "balanced",
            "calibrate": False,
            "threshold": 0.50,
        },
        search_space={
            "classifier__criterion": ["gini", "entropy"],
            "classifier__max_depth": [4, 6, 8, 10, 12, 16, None],
            "classifier__min_samples_split": [2, 10, 25, 50],
            "classifier__min_samples_leaf": [1, 5, 15, 30],
            "classifier__ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3, 5e-3],
            "classifier__class_weight": [None, "balanced"],
        },
        default_scoring="f1",
        build_pipeline=build_decision_tree_pipeline,
        supports_proba=True,
        supports_pca=True,
        supports_lda=True,
        cost_hint="fast",
        track_origin="milestone_2_suite",
        supported_actions=("train", "tune", "evaluate"),
        cli_options=[
            ModelOptionSpec(
                flag="--criterion",
                dest="criterion",
                kind="str",
                default=None,
                choices=("gini", "entropy", "log_loss"),
                help="Impurity criterion for DecisionTreeClassifier.",
            ),
            ModelOptionSpec(
                flag="--max-depth",
                dest="max_depth",
                kind="int",
                default=None,
                help="Maximum tree depth (0 for unlimited).",
            ),
            ModelOptionSpec(
                flag="--min-samples-leaf",
                dest="min_samples_leaf",
                kind="int",
                default=None,
                help="Minimum number of samples required in each leaf.",
            ),
            ModelOptionSpec(
                flag="--ccp-alpha",
                dest="ccp_alpha",
                kind="float",
                default=None,
                help="Minimal cost-complexity pruning alpha (>= 0.0).",
            ),
            ModelOptionSpec(
                flag="--class-weight",
                dest="class_weight",
                kind="str",
                default=None,
                choices=("none", "balanced"),
                help="Class weighting mode ('none' or 'balanced').",
            ),
            ModelOptionSpec(
                flag="--calibrate",
                dest="calibrate",
                kind="bool",
                default=False,
                help="Wrap DecisionTreeClassifier in 5-fold Sigmoid CalibratedClassifierCV.",
            ),
            ModelOptionSpec(
                flag="--threshold",
                dest="threshold",
                kind="float",
                default=None,
                help="Override classification decision threshold (0.0 to 1.0).",
            ),
        ],
    )
)


def _xgb_clf_cfg_from_params(params: dict[str, Any]) -> XGBClassificationConfig:
    return XGBClassificationConfig(
        feature_set=str(params.get("feature_set", "gnb_exact")),
        cat_encoding=str(params.get("cat_encoding", "ohe")),
        include_agent=bool(params.get("include_agent", True)),
        include_channel=bool(params.get("include_channel", False)),
        include_day_of_month=bool(params.get("include_day_of_month", False)),
        agent_min_frequency=int(params.get("agent_min_frequency", 10)),
        other_min_frequency=int(params.get("other_min_frequency", 20)),
    )


def build_xgboost_clf_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "original",
    n_components: float | int | None = None,
) -> Pipeline:
    """Build a picklable XGBoost classification pipeline (supports original, PCA, and LDA)."""
    cfg = _xgb_clf_cfg_from_params(params)
    enable_cat = (cfg.cat_encoding == "native_cat") and (feature_space == "original")

    xgb_kwargs: dict[str, Any] = {
        "n_estimators": int(params.get("n_estimators", 100)),
        "learning_rate": float(params.get("learning_rate", 0.3)),
        "max_depth": int(params.get("max_depth", 6)),
        "min_child_weight": float(params.get("min_child_weight", 1.0)),
        "gamma": float(params.get("gamma", 0.0)),
        "subsample": float(params.get("subsample", 1.0)),
        "colsample_bytree": float(params.get("colsample_bytree", 1.0)),
        "reg_alpha": float(params.get("reg_alpha", 0.0)),
        "reg_lambda": float(params.get("reg_lambda", 1.0)),
        "scale_pos_weight": float(params.get("scale_pos_weight", 1.0)),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "enable_categorical": enable_cat,
        "random_state": SEED,
        "n_jobs": 4,
    }
    if enable_cat:
        xgb_kwargs["max_cat_to_onehot"] = int(params.get("max_cat_to_onehot", 4))
        xgb_kwargs["max_cat_threshold"] = int(params.get("max_cat_threshold", 32))

    base = XGBClassifier(**xgb_kwargs)
    if bool(params.get("calibrate", False)):
        cal_method = str(params.get("calibrate_method", "sigmoid"))
        est: Any = CalibratedClassifierCV(estimator=base, method=cal_method, cv=5)
    else:
        est = base

    steps: list[tuple[str, Any]] = [
        ("engineer", FunctionTransformer(engineer_xgb_clf_features, validate=False)),
        ("preprocess", build_xgb_clf_preprocessor(cfg, feature_space=feature_space)),
    ]
    if feature_space == "pca":
        nc = 0.90 if n_components is None else n_components
        steps.append(("pca", PCA(n_components=nc, random_state=SEED)))
    elif feature_space == "lda":
        steps.append(("lda", LinearDiscriminantAnalysis(n_components=1)))
    steps.append(("classifier", est))
    return Pipeline(steps)


register_model(
    ModelSpec(
        model_id="xgboost_clf",
        task="classification",
        display_name="XGBoost Classifier",
        family="boosting",
        description=(
            "Histogram gradient-boosted decision trees (`XGBClassifier`, `src/classification/xgboost_clf/`) "
            "predicting booking cancellation strictly from pre-booking attributes (excluding `DepositType` and `ADR`). "
            "Stage 1 ablations adopted `Agent` (+4.5% Val F1) with OHE and unweighted log-loss; Stage 2 Optuna TPE "
            "(50 trials, 5-fold StratifiedKFold with early stopping) selected tuned tree/regularization hyperparameters "
            "and validation threshold calibration."
        ),
        assumptions_and_pros=(
            "Captures non-linear feature interactions (LeadTime × MarketSegment × Agent × PriorCancellations) "
            "without assuming conditional independence, delivering well-calibrated probabilities (Brier ~0.16) "
            "and strong F1/ROC-AUC/PR-AUC gains over Gaussian Naive Bayes."
        ),
        required_inputs=[*CLF_FEATURES, "Agent"],
        forbidden_inputs=CLF_FORBIDDEN,
        params=[
            ParamSpec("n_estimators", "Number of Boosting Trees", "int", 825, low=50, high=2000, step=25),
            ParamSpec("learning_rate", "Learning Rate (eta)", "log_float", 0.01836, low=0.01, high=0.35),
            ParamSpec("max_depth", "Max Tree Depth", "int", 9, low=3, high=12, step=1),
            ParamSpec("min_child_weight", "Min Child Weight", "log_float", 1.93802, low=1.0, high=30.0),
            ParamSpec("gamma", "Min Split Loss (gamma)", "float", 0.89083, low=0.0, high=5.0, step=0.1),
            ParamSpec("subsample", "Row Subsample Ratio", "float", 0.86432, low=0.5, high=1.0, step=0.05),
            ParamSpec("colsample_bytree", "Column Subsample Ratio", "float", 0.62678, low=0.4, high=1.0, step=0.05),
            ParamSpec("reg_alpha", "L1 Regularization (alpha)", "log_float", 1.759e-06, low=1e-8, high=10.0),
            ParamSpec("reg_lambda", "L2 Regularization (lambda)", "log_float", 0.1595, low=1e-2, high=20.0),
            ParamSpec("scale_pos_weight", "Positive Class Weight", "float", 1.0, low=1.0, high=3.0, step=0.1),
            ParamSpec("feature_set", "Feature Set", "choice", "gnb_exact", choices=("gnb_exact", "tree_rich")),
            ParamSpec("cat_encoding", "Categorical Encoding", "choice", "ohe", choices=("ohe", "native_cat", "target_ohe")),
            ParamSpec("include_agent", "Include Booking Agent ID", "bool", True),
            ParamSpec("calibrate", "Sigmoid Probability Calibration (5-fold)", "bool", False),
            ParamSpec("threshold", "Decision Threshold", "float", 0.31, low=0.15, high=0.85, step=0.05),
        ],
        baseline_params={
            "feature_set": "gnb_exact",
            "cat_encoding": "ohe",
            "include_agent": False,
            "include_channel": False,
            "include_day_of_month": False,
            "n_estimators": 100,
            "learning_rate": 0.3,
            "max_depth": 6,
            "min_child_weight": 1.0,
            "gamma": 0.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "scale_pos_weight": 1.0,
            "calibrate": False,
            "threshold": 0.50,
        },
        tuned_params={
            "feature_set": "gnb_exact",
            "cat_encoding": "ohe",
            "include_agent": True,
            "include_channel": False,
            "include_day_of_month": False,
            "n_estimators": 825,
            "learning_rate": 0.01836,
            "max_depth": 9,
            "min_child_weight": 1.93802,
            "gamma": 0.89083,
            "subsample": 0.86432,
            "colsample_bytree": 0.62678,
            "reg_alpha": 1.759e-06,
            "reg_lambda": 0.1595,
            "scale_pos_weight": 1.0,
            "calibrate": False,
            "threshold": 0.31,
        },
        search_space={
            "classifier__n_estimators": [200, 400, 650, 825],
            "classifier__learning_rate": [0.02, 0.05, 0.10],
            "classifier__max_depth": [4, 6, 8, 9],
            "classifier__min_child_weight": [1.0, 2.0, 5.0, 10.0],
            "classifier__subsample": [0.75, 0.85, 1.0],
            "classifier__colsample_bytree": [0.6, 0.8, 1.0],
            "classifier__gamma": [0.0, 0.5, 1.0],
        },
        default_scoring="f1",
        build_pipeline=build_xgboost_clf_pipeline,
        supports_proba=True,
        supports_pca=True,
        supports_lda=True,
        cost_hint="medium",
        track_origin="milestone_2_suite",
        supported_actions=("train", "tune", "evaluate"),
        cli_options=[
            ModelOptionSpec(
                flag="--calibrate",
                dest="calibrate",
                kind="bool",
                default=False,
                help="Wrap XGBClassifier in 5-fold Sigmoid CalibratedClassifierCV.",
            ),
            ModelOptionSpec(
                flag="--threshold",
                dest="threshold",
                kind="float",
                default=None,
                help="Override classification decision threshold (0.0 to 1.0).",
            ),
        ],
    )
)
