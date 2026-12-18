"""Registered MLP (neural network) classifier for IsCanceled.

Prediction point: booking creation time. Same 13 reservation-time features as the Gaussian NB track,
so every classifier is compared on an identical feature set with the same leakage guard.

Pipeline (all steps fitted on training data only, also inside every CV fold):

    sanitize -> preprocess (impute + StandardScaler + OneHot) -> [pca | lda] -> classifier (MLP)

    python main.py train --task classification --model mlp_clf --mode baseline
    python main.py tune  --task classification --model mlp_clf --n-iter 12
    python main.py train --task classification --model mlp_clf --mode tuned_preset --feature-space pca
    # Note: `--model mlp` also works as an alias for `mlp_clf`.
"""
from __future__ import annotations

from typing import Any

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.classification.models import (
    CLF_FORBIDDEN,
    CLF_FEATURES,
    build_clf_preprocessor,
    sanitize_classification_inputs,
)
from src.config import SEED
from src.registry.registry import register_model
from src.registry.specs import FeatureSpace, ModelSpec, ParamSpec

MODEL_ID = "mlp_clf"

# Same training budget for baseline and tuned so the comparison reflects the architecture and
# hyperparameters, not how long each network was allowed to train.
MAX_ITER = 500
N_ITER_NO_CHANGE = 10
VALIDATION_FRACTION = 0.1

HIDDEN_CHOICES: tuple[tuple[int, ...], ...] = (
    (100,),  # sklearn default (baseline)
    (64,),
    (128,),
    (64, 32),
    (128, 64),
    (128, 64, 32),
)


def as_layers(value: Any) -> tuple[int, ...]:
    """Normalize hidden layer sizes: 100, "64-32", [64, 32] or (64, 32) -> (64, 32)."""
    if isinstance(value, (int, float)):
        return (int(value),)
    if isinstance(value, str):
        return tuple(int(v) for v in value.replace(",", "-").replace(" ", "").strip("()[]").split("-") if v)
    return tuple(int(v) for v in value)


def build_mlp_pipeline(
    params: dict[str, Any],
    feature_space: FeatureSpace = "original",
    n_components: float | int | None = None,
) -> Pipeline:
    """Unfitted pipeline accepting raw H2 columns; PCA/LDA live inside so they are fit on train folds only."""
    p = {**MLP_DEFAULTS, **params}
    clf = MLPClassifier(
        hidden_layer_sizes=as_layers(p["hidden_layer_sizes"]),
        activation=str(p["activation"]),
        alpha=float(p["alpha"]),
        learning_rate_init=float(p["learning_rate_init"]),
        batch_size=int(p["batch_size"]),
        max_iter=int(p["max_iter"]),
        early_stopping=True,
        validation_fraction=VALIDATION_FRACTION,
        n_iter_no_change=N_ITER_NO_CHANGE,
        random_state=SEED,
    )
    steps: list[tuple[str, Any]] = [
        ("sanitize", FunctionTransformer(sanitize_classification_inputs, validate=False)),
        # Neural networks need standardized numerics, unlike Naive Bayes / trees.
        ("preprocess", build_clf_preprocessor(scale_numeric=True)),
    ]
    if feature_space == "pca":
        nc = 0.90 if n_components is None else n_components
        steps.append(("pca", PCA(n_components=nc, random_state=SEED)))
    elif feature_space == "lda":
        # Binary target -> LDA can only produce n_classes - 1 = 1 component.
        steps.append(("lda", LinearDiscriminantAnalysis(n_components=1)))
    steps.append(("classifier", clf))
    return Pipeline(steps)


# sklearn defaults, except max_iter / early stopping which are fixed for fairness (see MAX_ITER).
MLP_DEFAULTS: dict[str, Any] = {
    "hidden_layer_sizes": (100,),
    "activation": "relu",
    "alpha": 1e-4,
    "learning_rate_init": 1e-3,
    "batch_size": 200,
    "max_iter": MAX_ITER,
    "threshold": 0.50,
}

# Search space (documented for the report). Keys use the pipeline prefix `classifier__`.
SEARCH_SPACE: dict[str, list[Any]] = {
    "classifier__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64), (128, 64, 32)],
    "classifier__activation": ["relu", "tanh"],
    "classifier__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
    "classifier__learning_rate_init": [5e-4, 1e-3, 5e-3, 1e-2],
    "classifier__batch_size": [128, 256, 512],
}

# Preset used by `--mode tuned_preset` (best of a 12-candidate random search, seed 42;
# re-run `main.py tune` to refresh).
TUNED_PRESET: dict[str, Any] = {
    "hidden_layer_sizes": (128, 64, 32),
    "activation": "tanh",
    "alpha": 1e-5,
    "learning_rate_init": 1e-3,
    "batch_size": 256,
    "max_iter": MAX_ITER,
    "threshold": 0.25,
}

register_model(
    ModelSpec(
        model_id=MODEL_ID,
        task="classification",
        display_name="Neural Network (MLP)",
        family="neural_net",
        description=(
            "Feed-forward multilayer perceptron (ReLU/tanh hidden layers, sigmoid output, log-loss, Adam) on "
            "standardized numerics and one-hot categories. Early stopping on an internal 10% validation split."
        ),
        assumptions_and_pros=(
            "Learns non-linear interactions (e.g. LeadTime x MarketSegment) that linear models miss. Needs scaled "
            "inputs, is sensitive to initialization (seed fixed) and to learning rate / regularization (alpha)."
        ),
        required_inputs=list(CLF_FEATURES),
        forbidden_inputs=list(CLF_FORBIDDEN),
        params=[
            ParamSpec("hidden_layer_sizes", "Hidden Layers", "choice", (100,), choices=HIDDEN_CHOICES,
                      help="Neurons per hidden layer, e.g. (64, 32) = two layers."),
            ParamSpec("activation", "Activation", "choice", "relu", choices=("relu", "tanh")),
            ParamSpec("alpha", "L2 Penalty (alpha)", "log_float", 1e-4, low=1e-6, high=1e-1,
                      help="Weight-decay regularization strength."),
            ParamSpec("learning_rate_init", "Initial Learning Rate", "log_float", 1e-3, low=1e-4, high=1e-1),
            ParamSpec("batch_size", "Batch Size", "choice", 200, choices=(64, 128, 200, 256, 512)),
            ParamSpec("max_iter", "Max Epochs", "int", MAX_ITER, low=50, high=2000, step=50,
                      help="Upper bound; early stopping usually ends training sooner."),
            ParamSpec("threshold", "Decision Threshold", "float", 0.50, low=0.20, high=0.90, step=0.05),
        ],
        baseline_params=dict(MLP_DEFAULTS),
        tuned_params=dict(TUNED_PRESET),
        search_space=SEARCH_SPACE,
        default_scoring="f1",
        build_pipeline=build_mlp_pipeline,
        supports_proba=True,
        supports_pca=True,
        supports_lda=True,
        cost_hint="medium",
        track_origin="milestone_2_suite",
        supported_actions=("train", "tune", "evaluate"),
    )
)