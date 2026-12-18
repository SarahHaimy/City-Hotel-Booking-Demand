"""KNN Regressor: registration, validation, pipeline wiring, PCA, and pickling."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from main import _resolve_model
from src.data.schema import BOOKING_PRESETS
from src.regression.knn import build_knn_pipeline, validate_knn_params
from src.registry.registry import get_spec


def _sample_df(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    presets = list(BOOKING_PRESETS.values())
    rows = []
    for i in range(n):
        r = dict(presets[i % len(presets)])
        r["LeadTime"] = int(rng.integers(0, 250))
        r["StaysInWeekNights"] = int(rng.integers(1, 6))
        r["StaysInWeekendNights"] = int(rng.integers(0, 3))
        r["Adults"] = int(rng.integers(1, 4))
        r["ADR"] = float(round(70.0 + 15.0 * r["Adults"] + 0.1 * r["LeadTime"] + rng.normal(0, 5), 2))
        rows.append(r)
    return pd.DataFrame(rows)


def test_registered_and_alias():
    assert _resolve_model("regression", "knn") == "knn_reg"
    spec = get_spec("regression", "knn_reg")
    assert spec.family == "instance"
    assert spec.supports_pca and spec.supports_predict_new and not spec.supports_lda
    assert not (set(spec.required_inputs) & set(spec.forbidden_inputs))


@pytest.mark.parametrize(
    "k,w,m",
    [
        (0, "uniform", "euclidean"),
        (-3, "distance", "euclidean"),
        (5, "invalid", "euclidean"),
        (5, "uniform", "chebyshev"),
    ],
)
def test_validate_knn_params_rejects_invalid(k, w, m):
    with pytest.raises(ValueError):
        validate_knn_params(k, w, m)


@pytest.mark.parametrize("space,has_pca", [("original", False), ("pca", True)])
@pytest.mark.parametrize("log_target", [True, False])
def test_pipeline_fit_predict_and_pickle(tmp_path, space, has_pca, log_target):
    df = _sample_df(80)
    X, y = df.drop(columns=["ADR"]), df["ADR"]
    pipe = build_knn_pipeline({"n_neighbors": 3, "weights": "distance", "log_target": log_target}, feature_space=space)
    step_names = [name for name, _ in pipe.regressor.steps]
    assert step_names[:2] == ["engineer", "preprocess"] and step_names[-1] == "regressor"
    assert ("pca" in step_names) is has_pca

    pipe.fit(X.iloc[:60], y.iloc[:60])
    preds = pipe.predict(X.iloc[60:])
    assert preds.shape == (20,)
    assert np.all(np.isfinite(preds)) and np.all(preds >= 0.0)

    out = tmp_path / f"knn_{space}_{log_target}.joblib"
    joblib.dump(pipe, out)
    reloaded = joblib.load(out)
    np.testing.assert_allclose(preds, reloaded.predict(X.iloc[60:]), rtol=1e-6, atol=1e-6)
