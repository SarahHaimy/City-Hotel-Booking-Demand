"""Registered classification model adapters (Gaussian Naive Bayes and Decision Tree).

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

from src.classification.bayes_preprocessing import (
    categorical_features as CLF_CAT_FEATURES,
    features as CLF_FEATURES,
    numerical_features as CLF_NUM_FEATURES,
)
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
