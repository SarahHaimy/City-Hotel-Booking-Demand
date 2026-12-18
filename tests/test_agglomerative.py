"""Unit, integration, and CLI tests for Agglomerative Hierarchical Clustering."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import main as cli_mod
from src.clustering.agglomerative.pipeline import (
    build_agglomerative_pipeline,
    scipy_linkage_params,
    validate_agglomerative_params,
)
from src.data.schema import BOOKING_PRESETS
from src.inference.predict import predict_single_booking, predict_with_bundle
from src.registry.artifacts import ArtifactStore
from src.registry.registry import get_spec
from src.training.service import evaluate_bundle_on_data, train_clustering_model


def _synthetic_bookings(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    presets = list(BOOKING_PRESETS.values())
    rows = []
    for i in range(n):
        base = dict(presets[i % len(presets)])
        base["LeadTime"] = int(rng.integers(0, 320))
        base["StaysInWeekNights"] = int(rng.integers(1, 7))
        base["StaysInWeekendNights"] = int(rng.integers(0, 3))
        base["Adults"] = int(rng.integers(1, 4))
        base["ADR"] = float(round(65.0 + 18.0 * base["Adults"] + 0.12 * base["LeadTime"] + rng.normal(0, 8), 2))
        base["IsCanceled"] = int(rng.random() < 0.35)
        rows.append(base)
    return pd.DataFrame(rows)


def test_validate_agglomerative_params_and_scipy_mapping():
    assert validate_agglomerative_params("ward", "euclidean") == ("ward", "euclidean")
    assert validate_agglomerative_params("average", "cosine") == ("average", "cosine")
    assert scipy_linkage_params("complete", "manhattan") == ("complete", "cityblock")

    with pytest.raises(ValueError, match="Ward linkage requires metric='euclidean'"):
        validate_agglomerative_params("ward", "manhattan")

    with pytest.raises(ValueError, match="Ward linkage requires metric='euclidean'"):
        validate_agglomerative_params("ward", "cosine")

    with pytest.raises(ValueError, match="Unsupported linkage"):
        validate_agglomerative_params("median", "euclidean")


def test_agglomerative_pipeline_original_and_pca_fit():
    df = _synthetic_bookings(80)
    for fs, nc in (("original", None), ("pca", 0.90)):
        pipe = build_agglomerative_pipeline(
            {"n_clusters": 4, "linkage": "ward", "metric": "euclidean"},
            feature_space=fs,
            n_components=nc,
        )
        pipe.fit(df)
        labels = pipe.named_steps["clusterer"].labels_
        assert len(labels) == len(df)
        assert set(np.unique(labels)) == {0, 1, 2, 3}
        assert ("pca" in pipe.named_steps) == (fs == "pca")


def test_agglomerative_train_tune_artifacts_and_predict_guard(tmp_path: Path):
    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    df = _synthetic_bookings(120)

    # Baseline with explicit subsample cap to verify sampling_info recording
    b_base = train_clustering_model(
        model_id="agglomerative",
        mode="baseline",
        feature_space="pca",
        pca_components=0.90,
        df=df,
        sample_max_rows=70,
        source="project",
        store=store,
    )
    assert store.verify_bundle(b_base).status == "ok"
    assert b_base.card.supports_predict_new is False
    assert b_base.card.n_train_rows == 70
    assert b_base.card.sampling_info is not None
    assert b_base.card.sampling_info["sample_rows"] == 70
    assert b_base.card.sampling_info["full_rows"] == 120
    assert b_base.read_csv("cluster_profile.csv") is not None
    assert b_base.read_csv("cancel_rate.csv") is not None
    assert b_base.read_csv("pca_2d.csv") is not None
    assert b_base.read_json("personas.json") is not None
    dend = b_base.read_json("dendrogram.json")
    assert dend is not None and "icoord" in dend and "dcoord" in dend
    assert dend["linkage"] == "ward" and dend["metric"] == "euclidean"

    # Out-of-sample predict() must raise ValueError cleanly; single_booking skips gracefully
    with pytest.raises(ValueError, match="does not support out-of-sample predict"):
        predict_with_bundle(b_base, df.head(5))
    single = predict_single_booking(next(iter(BOOKING_PRESETS.values())), clu_bundle_id=b_base.card.bundle_id, store=store)
    assert single["clustering"] is None

    # Unsupervised evaluation falls back to fit_predict on new frame
    ev = evaluate_bundle_on_data(b_base, df.head(50))
    assert "silhouette" in ev["metrics"] and len(ev["labels"]) == 50

    # Tune mode skips invalid (ward, manhattan) & (ward, cosine) cleanly
    b_tune = train_clustering_model(
        model_id="agglomerative",
        mode="tune",
        search_space={"n_clusters": [2, 3], "linkage": ["ward", "average"], "metric": ["euclidean", "manhattan"]},
        feature_space="pca",
        pca_components=0.90,
        df=df.head(60),
        source="project",
        store=store,
    )
    assert store.verify_bundle(b_tune).status == "ok"
    trials = b_tune.read_csv("tuning_results.csv")
    # 2 k values * 3 valid (linkage, metric) pairs = 6 trials (ward+manhattan skipped)
    assert trials is not None and len(trials) == 6


def test_cli_agglomerative_cluster_and_option_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    monkeypatch.setattr(cli_mod, "get_store", lambda: store)
    df = _synthetic_bookings(90)
    monkeypatch.setattr("src.training.service.load_clustering_frame", lambda: (df, None))

    # Invalid ward + manhattan combination returns exit code 2
    rc_bad_pair = cli_mod.main([
        "cluster", "--algorithm", "agglomerative", "--linkage", "ward", "--metric", "manhattan",
    ])
    assert rc_bad_pair == 2

    # KMeans-only flag rejected on agglomerative
    rc_bad_opt = cli_mod.main([
        "cluster", "--algorithm", "agglomerative", "--init", "k-means++",
    ])
    assert rc_bad_opt == 2

    # Agglomerative-only flag rejected on kmeans
    rc_bad_km = cli_mod.main([
        "cluster", "--algorithm", "kmeans", "--linkage", "ward",
    ])
    assert rc_bad_km == 2

    # Valid run via 'hierarchical' alias succeeds and saves dendrogram with matching linkage/metric
    rc_ok = cli_mod.main([
        "cluster", "--algorithm", "hierarchical", "--k", "4",
        "--linkage", "average", "--metric", "cosine", "--run-name", "agg_test_run",
    ])
    assert rc_ok == 0
    spec = get_spec("clustering", "agglomerative")
    assert spec.model_id == "agglomerative"
    bundles = store.list_bundles(task="clustering", model_id="agglomerative")
    assert len(bundles) == 1
    assert bundles[0].card.variant == "agg_test_run"
    dend = bundles[0].read_json("dendrogram.json")
    assert dend is not None and dend["linkage"] == "average" and dend["metric"] == "cosine"
