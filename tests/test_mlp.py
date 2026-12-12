"""MLP classifier: registration, pipeline structure, PCA/LDA wiring, small fit."""
from __future__ import annotations

import numpy as np
import pytest

from src.classification.mlp import MODEL_ID, as_layers, build_mlp_pipeline
from src.data.validation import ensure_task_splits
from src.registry.registry import get_spec


def test_registered_and_alias():
    spec = get_spec("classification", MODEL_ID)
    assert spec.supports_pca and spec.supports_lda and spec.supports_proba
    assert not set(spec.required_inputs) & set(spec.forbidden_inputs)


@pytest.mark.parametrize("raw,expected", [(100, (100,)), ("64-32", (64, 32)), ([64, 32], (64, 32)), ((128,), (128,))])
def test_as_layers(raw, expected):
    assert as_layers(raw) == expected


@pytest.mark.parametrize("space,step", [("original", None), ("pca", "pca"), ("lda", "lda")])
def test_pipeline_steps(space, step):
    pipe = build_mlp_pipeline({}, space)
    names = [n for n, _ in pipe.steps]
    assert names[:2] == ["sanitize", "preprocess"] and names[-1] == "classifier"
    assert (step in names) if step else ("pca" not in names and "lda" not in names)


@pytest.mark.parametrize("space", ["original", "pca", "lda"])
def test_fit_predict_proba(space):
    train, val, _ = ensure_task_splits("classification")
    tr = train.sample(1500, random_state=0)
    pipe = build_mlp_pipeline({"max_iter": 30, "hidden_layer_sizes": (16,)}, space)
    pipe.fit(tr.drop(columns=["IsCanceled"]), tr["IsCanceled"])
    proba = pipe.predict_proba(val.drop(columns=["IsCanceled"]).head(50))[:, 1]
    assert proba.shape == (50,) and np.all((proba >= 0) & (proba <= 1))
    assert hasattr(pipe.named_steps["classifier"], "loss_curve_")