"""Integration tests for registry, artifact store, schema validation, training, inference, jobs, and CLI."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from main import main as cli_main
from src.data.schema import BOOKING_PRESETS
from src.data.validation import normalize_columns, validate_dataframe
from src.inference.predict import (
    predict_batch_dataframe,
    predict_single_booking,
    what_if_sweep,
)
from src.regression.elasticNet.elastic_net import ElasticNetConfig, sparsity_summary
from src.registry.artifacts import ArtifactStore
from src.registry.registry import get_spec, list_specs
from src.training.jobs import JobRunner
from src.training.service import (
    evaluate_bundle_on_data,
    prepare_user_splits,
    train_clustering_model,
    train_supervised_model,
)


def _synthetic_bookings(n: int = 160, seed: int = 42) -> pd.DataFrame:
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
        cancel_logit = -1.2 + 0.008 * base["LeadTime"] + (0.9 if base["PreviousCancellations"] > 0 else 0.0)
        p = 1.0 / (1.0 + np.exp(-cancel_logit))
        base["IsCanceled"] = int(rng.random() < p)
        rows.append(base)
    return pd.DataFrame(rows)


def test_registry_has_all_three_tracks():
    assert [s.model_id for s in list_specs("regression")] == [
        "linear_regression",
        "elastic_net",
        "xgboost_reg",
        "random_forest_reg",
        "knn_reg",
    ]
    assert [s.model_id for s in list_specs("classification")] == [
        "gaussian_nb",
        "decision_tree",
        "xgboost_clf",
        "mlp_clf",
    ]
    assert [s.model_id for s in list_specs("clustering")] == ["kmeans", "agglomerative", "gmm"]
    assert get_spec("regression", "linear_regression").track_origin == "milestone_1"
    assert get_spec("regression", "elastic_net").track_origin == "milestone_2_suite"
    assert get_spec("regression", "xgboost_reg").track_origin == "milestone_2_suite"
    assert get_spec("regression", "random_forest_reg").track_origin == "milestone_2_suite"
    assert get_spec("regression", "knn_reg").track_origin == "milestone_2_suite"
    assert get_spec("classification", "gaussian_nb").track_origin == "milestone_1"
    assert get_spec("classification", "decision_tree").track_origin == "milestone_2_suite"
    assert get_spec("classification", "xgboost_clf").track_origin == "milestone_2_suite"
    assert get_spec("classification", "mlp_clf").track_origin == "milestone_2_suite"
    assert get_spec("clustering", "kmeans").track_origin == "milestone_1"
    assert get_spec("clustering", "agglomerative").track_origin == "milestone_2_suite"


def test_column_normalization_and_validation():
    df = _synthetic_bookings(40)
    snake = df.rename(columns={"LeadTime": "lead_time", "IsCanceled": "is_canceled", "ADR": "adr"})
    snake["ReservationStatus"] = np.where(snake["is_canceled"] == 1, "Canceled", "Check-Out")

    spec = get_spec("classification", "gaussian_nb")
    norm, rep = validate_dataframe(
        snake,
        task="classification",
        required_inputs=spec.required_inputs,
        forbidden_inputs=spec.forbidden_inputs,
        require_target=True,
    )
    assert rep.ok
    assert "LeadTime" in norm.columns and "IsCanceled" in norm.columns
    assert "ReservationStatus" in rep.dropped_leakage

    # Missing target should block training validation
    no_target = norm.drop(columns=["IsCanceled"])
    _, bad_rep = validate_dataframe(
        no_target, task="classification", required_inputs=spec.required_inputs, require_target=True
    )
    assert not bad_rep.ok
    assert any(i.code == "MISSING_TARGET" for i in bad_rep.errors)


def test_end_to_end_train_save_verify_zip_and_infer(tmp_path: Path):
    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    df = _synthetic_bookings(180)
    tr, va, te, _ = prepare_user_splits(df, task="regression", apply_cleaning=False)

    reg_b = train_supervised_model(
        task="regression",
        model_id="linear_regression",
        mode="baseline",
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        store=store,
    )
    clf_b = train_supervised_model(
        task="classification",
        model_id="gaussian_nb",
        mode="tune",
        cv_folds=3,
        n_iter=4,
        tune_threshold=True,
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        store=store,
    )
    clu_b = train_clustering_model(
        model_id="kmeans",
        mode="baseline",
        df=df,
        source="project",
        store=store,
    )

    assert store.verify_bundle(reg_b).status == "ok"
    assert store.verify_bundle(clf_b).status == "ok"
    assert store.verify_bundle(clu_b).status == "ok"

    # Single booking prediction + what-if sweep + batch prediction
    sample_booking = next(iter(BOOKING_PRESETS.values()))
    single = predict_single_booking(sample_booking, store=store)
    assert single["regression"]["pred_adr"] > 0
    assert 0.0 <= single["classification"]["cancel_proba"] <= 1.0
    assert single["clustering"]["cluster"] in (0, 1, 2)

    sw = what_if_sweep(sample_booking, "LeadTime", [5, 50, 200], store=store)
    assert len(sw) == 3 and "Predicted ADR (€)" in sw.columns

    batch = predict_batch_dataframe(
        va.head(15),
        reg_bundle_id=reg_b.card.bundle_id,
        clf_bundle_id=clf_b.card.bundle_id,
        clu_bundle_id=clu_b.card.bundle_id,
        store=store,
    )
    assert {"pred_ADR", "p_IsCanceled", "pred_IsCanceled", "pred_Cluster"}.issubset(batch.columns)

    ev = evaluate_bundle_on_data(clf_b, va)
    assert "F1" in ev["metrics"] and "ROC_AUC" in ev["metrics"]

    # ZIP export & import into user namespace
    zbytes = store.export_bundle_zip(reg_b.card.bundle_id)
    imp = store.import_bundle_zip(zbytes, force_user_namespace=True)
    assert imp.card.source == "user"
    assert store.verify_bundle(imp).status == "ok"


def test_job_runner_background_execution(tmp_path: Path):
    runner = JobRunner(runs_dir=tmp_path / "runs")

    def _dummy_job(x: int, progress_cb=None):
        if progress_cb:
            progress_cb(0.5, "Halfway")
        return [f"item_{i}" for i in range(x)]

    rec = runner.submit("Dummy Test Job", "train", _dummy_job, kwargs={"x": 3})
    for _ in range(30):
        cur = runner.get_job(rec.job_id)
        if cur and cur.status in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    final = runner.get_job(rec.job_id)
    assert final is not None and final.status == "succeeded"
    assert final.result_summary["built_count"] == 3
    assert "Halfway" in runner.read_logs(rec.job_id)


def test_xgboost_reg_baseline_tuned_optuna_pca_and_unseen_category(tmp_path: Path):
    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    df = _synthetic_bookings(180)
    tr, va, te, _ = prepare_user_splits(df, task="regression", apply_cleaning=False)

    xgb_base = train_supervised_model(
        task="regression",
        model_id="xgboost_reg",
        mode="baseline",
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        store=store,
    )
    xgb_tuned = train_supervised_model(
        task="regression",
        model_id="xgboost_reg",
        mode="custom",
        custom_params={
            "feature_set": "tree_rich",
            "cat_encoding": "native_cat",
            "n_estimators": 40,
            "learning_rate": 0.1,
            "max_depth": 5,
        },
        variant_override="tuned",
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        set_as_deployed=True,
        store=store,
    )
    xgb_optuna = train_supervised_model(
        task="regression",
        model_id="xgboost_reg",
        mode="tune",
        search_method="optuna",
        search_space={
            "regressor__regressor__max_depth": [3, 5],
            "regressor__regressor__learning_rate": [0.05, 0.15],
            "regressor__regressor__n_estimators": [20, 40],
        },
        cv_folds=3,
        n_iter=3,
        splits=(tr, va, te),
        source="project",
        variant_override="optuna_test",
        evaluate_test=True,
        store=store,
    )
    xgb_pca = train_supervised_model(
        task="regression",
        model_id="xgboost_reg",
        mode="baseline",
        feature_space="pca",
        pca_components=0.90,
        splits=(tr, va, te),
        source="project",
        evaluate_test=False,
        store=store,
    )

    for b in (xgb_base, xgb_tuned, xgb_optuna, xgb_pca):
        assert store.verify_bundle(b).status == "ok"
        fw = b.read_csv("feature_weights.csv")
        assert fw is not None and not fw.empty

    # Verify Optuna tuning_results.csv schema expected by Tuning Lab
    trials = xgb_optuna.read_csv("tuning_results.csv")
    assert trials is not None and len(trials) == 3
    assert {"mean_test_score", "std_test_score", "rank_test_score"}.issubset(trials.columns)
    assert any(c.startswith("param_") for c in trials.columns)
    assert xgb_optuna.card.tuning_summary["method"] == "optuna"

    # Unseen category (Agent="99999") at inference must predict cleanly without error
    unseen_booking = dict(next(iter(BOOKING_PRESETS.values())))
    unseen_booking["Agent"] = "99999"
    res = predict_single_booking(unseen_booking, store=store)
    assert np.isfinite(res["regression"]["pred_adr"]) and res["regression"]["pred_adr"] >= 0.0

    batch = predict_batch_dataframe(
        va.head(15).assign(Agent="99999"),
        reg_bundle_id=xgb_tuned.card.bundle_id,
        store=store,
    )
    assert "pred_ADR" in batch.columns
    assert np.isfinite(batch["pred_ADR"]).all() and (batch["pred_ADR"] >= 0.0).all()


def test_xgboost_clf_baseline_tuned_optuna_pca_lda_and_leakage(tmp_path: Path):
    from src.classification.xgboost_clf.features import assert_no_leakage

    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    df = _synthetic_bookings(200)
    tr, va, te, _ = prepare_user_splits(df, task="classification", apply_cleaning=False)

    xgb_base = train_supervised_model(
        task="classification",
        model_id="xgboost_clf",
        mode="baseline",
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        store=store,
    )
    xgb_tuned = train_supervised_model(
        task="classification",
        model_id="xgboost_clf",
        mode="custom",
        custom_params={
            "feature_set": "gnb_exact",
            "cat_encoding": "ohe",
            "include_agent": True,
            "n_estimators": 40,
            "learning_rate": 0.1,
            "max_depth": 5,
            "calibrate": False,
        },
        tune_threshold=True,
        variant_override="tuned",
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        set_as_deployed=True,
        store=store,
    )
    xgb_optuna = train_supervised_model(
        task="classification",
        model_id="xgboost_clf",
        mode="tune",
        search_method="optuna",
        search_space={
            "classifier__max_depth": [3, 5],
            "classifier__learning_rate": [0.05, 0.15],
            "classifier__n_estimators": [20, 40],
        },
        cv_folds=3,
        n_iter=3,
        tune_threshold=True,
        splits=(tr, va, te),
        source="project",
        variant_override="optuna_test",
        evaluate_test=True,
        store=store,
    )
    xgb_pca = train_supervised_model(
        task="classification",
        model_id="xgboost_clf",
        mode="baseline",
        feature_space="pca",
        pca_components=0.90,
        splits=(tr, va, te),
        source="project",
        evaluate_test=False,
        store=store,
    )
    xgb_lda = train_supervised_model(
        task="classification",
        model_id="xgboost_clf",
        mode="baseline",
        feature_space="lda",
        splits=(tr, va, te),
        source="project",
        evaluate_test=False,
        store=store,
    )

    for b in (xgb_base, xgb_tuned, xgb_optuna, xgb_pca, xgb_lda):
        assert store.verify_bundle(b).status == "ok"
        fw = b.read_csv("feature_weights.csv")
        assert fw is not None and not fw.empty
        ts = b.read_csv("threshold_sweep.csv")
        assert ts is not None and not ts.empty
        se = b.read_csv("segment_errors.csv")
        assert se is not None and not se.empty
        p_val = b.read_csv("predictions_val.csv")
        assert p_val is not None
        assert ((p_val["y_proba"] >= 0.0) & (p_val["y_proba"] <= 1.0)).all()

    # Verify Optuna tuning_results.csv schema expected by Tuning Lab
    trials = xgb_optuna.read_csv("tuning_results.csv")
    assert trials is not None and len(trials) == 3
    assert {"mean_test_score", "std_test_score", "rank_test_score"}.issubset(trials.columns)
    assert any(c.startswith("param_") for c in trials.columns)
    assert xgb_optuna.card.tuning_summary["method"] == "optuna"

    # Unseen category resilience + no ADR / DepositType required at single-booking inference
    unseen_booking = dict(next(iter(BOOKING_PRESETS.values())))
    unseen_booking.pop("ADR", None)
    unseen_booking.pop("DepositType", None)
    unseen_booking["Agent"] = "99999"
    unseen_booking["MarketSegment"] = "UnseenChannel"
    res = predict_single_booking(unseen_booking, store=store)
    assert 0.0 <= res["classification"]["cancel_proba"] <= 1.0

    batch = predict_batch_dataframe(
        va.head(15).drop(columns=["ADR", "DepositType"], errors="ignore").assign(Agent="99999"),
        clf_bundle_id=xgb_tuned.card.bundle_id,
        store=store,
    )
    assert {"p_IsCanceled", "pred_IsCanceled"}.issubset(batch.columns)
    assert ((batch["p_IsCanceled"] >= 0.0) & (batch["p_IsCanceled"] <= 1.0)).all()

    # Strict DepositType and ADR leakage guard checks
    spec = get_spec("classification", "xgboost_clf")
    assert "DepositType" in spec.forbidden_inputs
    assert "ADR" not in spec.required_inputs
    _, rep = validate_dataframe(
        df,
        task="classification",
        required_inputs=spec.required_inputs,
        forbidden_inputs=spec.forbidden_inputs,
        require_target=True,
    )
    assert rep.ok and "DepositType" in rep.dropped_leakage
    with pytest.raises(AssertionError):
        assert_no_leakage(["cat__DepositType_Non Refund"])
    with pytest.raises(AssertionError):
        assert_no_leakage(["num__ADR"])


def test_cli_list_models(capsys: pytest.CaptureFixture[str]):
    rc = cli_main(["list-models", "--task", "regression"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "linear_regression" in out
    assert "elastic_net" in out
    assert "xgboost_reg" in out

    rc_clf = cli_main(["list-models", "--task", "classification"])
    out_clf = capsys.readouterr().out
    assert rc_clf == 0
    assert "gaussian_nb" in out_clf
    assert "decision_tree" in out_clf
    assert "xgboost_clf" in out_clf


def test_decision_tree_train_tune_and_infer(tmp_path: Path):
    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    df = _synthetic_bookings(180)
    tr, va, te, _ = prepare_user_splits(df, task="classification", apply_cleaning=False)

    dt_base = train_supervised_model(
        task="classification",
        model_id="decision_tree",
        mode="baseline",
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        store=store,
    )
    dt_tuned = train_supervised_model(
        task="classification",
        model_id="decision_tree",
        mode="tune",
        cv_folds=3,
        n_iter=4,
        tune_threshold=True,
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        store=store,
    )
    dt_cal = train_supervised_model(
        task="classification",
        model_id="decision_tree",
        mode="custom",
        custom_params={"max_depth": 6, "min_samples_leaf": 5, "calibrate": True},
        variant_override="calibrated",
        splits=(tr, va, te),
        source="project",
        store=store,
    )

    assert store.verify_bundle(dt_base).status == "ok"
    assert store.verify_bundle(dt_tuned).status == "ok"
    assert store.verify_bundle(dt_cal).status == "ok"
    fw = dt_base.read_csv("feature_weights.csv")
    assert fw is not None and not fw.empty

    ev = evaluate_bundle_on_data(dt_tuned, va)
    assert "F1" in ev["metrics"] and "ROC_AUC" in ev["metrics"]
    assert ev["predictions"]["y_proba"].between(0.0, 1.0).all()

    batch = predict_batch_dataframe(va.head(10), clf_bundle_id=dt_tuned.card.bundle_id, store=store)
    assert {"p_IsCanceled", "pred_IsCanceled"}.issubset(batch.columns)


def test_elastic_net_pipeline_train_tune_pca_and_sparsity(tmp_path: Path):
    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    df = _synthetic_bookings(180)
    tr, va, te, _ = prepare_user_splits(df, task="regression", apply_cleaning=False)

    # Config validation checks
    with pytest.raises(ValueError):
        ElasticNetConfig(alpha=0.0)
    with pytest.raises(ValueError):
        ElasticNetConfig(l1_ratio=0.0)
    with pytest.raises(ValueError):
        ElasticNetConfig(l1_ratio=1.5)
    with pytest.raises(ValueError):
        ElasticNetConfig(agent_min_frequency=0)

    # Baseline fit + artifact verification + feature weights
    b_base = train_supervised_model(
        task="regression",
        model_id="elastic_net",
        mode="baseline",
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        store=store,
    )
    assert store.verify_bundle(b_base).status == "ok"
    assert b_base.read_csv("feature_weights.csv") is not None
    pred_test = pd.read_csv(b_base.bundle_dir / "predictions_test.csv")
    assert (pred_test["y_pred"] >= 0).all()

    # CV tune (Option A space: alpha, l1_ratio, agent_min_frequency)
    b_tuned = train_supervised_model(
        task="regression",
        model_id="elastic_net",
        mode="tune",
        search_method="random",
        cv_folds=3,
        n_iter=3,
        splits=(tr, va, te),
        source="project",
        evaluate_test=True,
        store=store,
    )
    assert store.verify_bundle(b_tuned).status == "ok"
    assert b_tuned.card.tuning_summary is not None
    assert "alpha" in b_tuned.card.params and "l1_ratio" in b_tuned.card.params

    # PCA feature space support
    b_pca = train_supervised_model(
        task="regression",
        model_id="elastic_net",
        mode="baseline",
        feature_space="pca",
        pca_components=0.90,
        splits=(tr, va, te),
        source="project",
        evaluate_test=False,
        store=store,
    )
    assert store.verify_bundle(b_pca).status == "ok"
    assert b_pca.card.feature_space == "pca"

    # High-alpha L1 produces coefficient sparsity
    b_sparse = train_supervised_model(
        task="regression",
        model_id="elastic_net",
        mode="custom",
        custom_params={"alpha": 0.1, "l1_ratio": 1.0, "agent_min_frequency": 5},
        splits=(tr, va, te),
        source="project",
        variant_override="sparse_check",
        store=store,
    )
    sp = sparsity_summary(b_sparse.load_pipeline())
    assert sp["n_features"] > 0 and sp["n_zero"] > 0


def test_calibrate_true_tuning_does_not_crash(tmp_path: Path):
    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    df = _synthetic_bookings(180)
    tr, va, te, _ = prepare_user_splits(df, task="classification", apply_cleaning=False)

    b_grid = train_supervised_model(
        task="classification",
        model_id="gaussian_nb",
        mode="tune",
        custom_params={"calibrate": True},
        search_space={"classifier__var_smoothing": [1e-9, 1e-5]},
        search_method="grid",
        cv_folds=3,
        tune_threshold=True,
        splits=(tr, va, te),
        source="project",
        variant_override="cal_grid",
        store=store,
    )
    assert store.verify_bundle(b_grid).status == "ok"

    b_optuna = train_supervised_model(
        task="classification",
        model_id="gaussian_nb",
        mode="tune",
        custom_params={"calibrate": True},
        search_space={"classifier__var_smoothing": [1e-9, 1e-5]},
        search_method="optuna",
        n_iter=2,
        cv_folds=3,
        tune_threshold=True,
        splits=(tr, va, te),
        source="project",
        variant_override="cal_optuna",
        store=store,
    )
    assert store.verify_bundle(b_optuna).status == "ok"


def test_tune_threshold_flag_respected(tmp_path: Path):
    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    df = _synthetic_bookings(180)
    tr, va, te, _ = prepare_user_splits(df, task="classification", apply_cleaning=False)

    b_keep = train_supervised_model(
        task="classification",
        model_id="xgboost_clf",
        mode="tuned_preset",
        custom_params={"n_estimators": 20, "max_depth": 4, "threshold": 0.31},
        tune_threshold=False,
        splits=(tr, va, te),
        source="project",
        variant_override="keep_thr",
        store=store,
    )
    assert b_keep.card.threshold == pytest.approx(0.31)

    b_sweep = train_supervised_model(
        task="classification",
        model_id="xgboost_clf",
        mode="tuned_preset",
        custom_params={"n_estimators": 20, "max_depth": 4, "threshold": 0.31},
        tune_threshold=True,
        splits=(tr, va, te),
        source="project",
        variant_override="sweep_thr",
        store=store,
    )
    ts = b_sweep.read_csv("threshold_sweep.csv")
    assert ts is not None and b_sweep.card.threshold in set(ts["threshold"].round(2))


def test_mlp_search_space_editor_tuple_parsing():
    from app.components.param_editor import format_search_space_values, parse_search_space_values

    spec = get_spec("classification", "mlp_clf")
    default_list = spec.search_space["classifier__hidden_layer_sizes"]
    formatted = format_search_space_values(default_list)
    parsed = parse_search_space_values(formatted, default_list)
    assert parsed == default_list
    assert all(isinstance(v, tuple) for v in parsed)


def test_pick_baseline_and_optimized_covers_all_naming_styles():
    from src.evaluation.metrics import pick_baseline_and_optimized

    assert pick_baseline_and_optimized(["baseline", "variant_selected"]) == ("baseline", "variant_selected")
    assert pick_baseline_and_optimized(["rf_baseline", "rf_tuned", "rf_tuned_pca90"]) == ("rf_baseline", "rf_tuned")
    assert pick_baseline_and_optimized(["baseline", "tuned", "tuned_pca90", "tuned_lda"]) == ("baseline", "tuned")
    assert pick_baseline_and_optimized(["baseline_nopca", "baseline_pca90"]) == ("baseline_nopca", "baseline_pca90")
    assert pick_baseline_and_optimized(["baseline_nopca", "baseline_pca90", "tuned_nopca", "tuned_pca90"]) == (
        "baseline_nopca",
        "tuned_pca90",
    )


def test_export_bundle_zip_fails_cleanly_when_pipeline_missing(tmp_path: Path):
    store = ArtifactStore(root_dir=tmp_path / "artifacts")
    df = _synthetic_bookings(160)
    tr, va, te, _ = prepare_user_splits(df, task="regression", apply_cleaning=False)

    b = train_supervised_model(
        task="regression",
        model_id="linear_regression",
        mode="baseline",
        splits=(tr, va, te),
        source="project",
        store=store,
    )
    assert b.has_pipeline is True
    b.pipeline_path.unlink()
    assert b.has_pipeline is False
    with pytest.raises(FileNotFoundError):
        store.export_bundle_zip(b.card.bundle_id)

