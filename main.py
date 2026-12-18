"""Unified CLI & GUI launcher for City Hotel Booking Demand (CSE382).

Examples (matching Specification Section 14):
    python main.py gui
    python main.py build-artifacts
    python main.py analyze
    python main.py train --task regression --model random_forest
    python main.py train --task classification --model xgboost
    python main.py tune  --task regression --model linear_regression
    python main.py evaluate --task classification --model all
    python main.py cluster --algorithm kmeans
    python main.py predict --task regression
    python main.py predict --task classification
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli.interactive import run_interactive_menu  # noqa: E402
from src.cli.runs import (  # noqa: E402
    find_bundles_by_run_name,
    resolve_run_name,
    validate_model_options,
)
from src.data.schema import BOOKING_PRESETS  # noqa: E402
from src.data.validation import ensure_task_splits, load_uploaded_table  # noqa: E402
from src.evaluation.metrics import TASK_METRICS  # noqa: E402
from src.inference.predict import predict_batch_dataframe, predict_single_booking  # noqa: E402
from src.regression.elasticNet.elastic_net import ElasticNetConfig  # noqa: E402
from src.regression.models import run_linear_regression_variants  # noqa: E402
from src.registry.artifacts import get_store  # noqa: E402
from src.registry.registry import get_spec, list_specs  # noqa: E402
from src.training.service import (  # noqa: E402
    build_official_artifacts,
    evaluate_bundle_on_data,
    prepare_user_splits,
    train_clustering_model,
    train_supervised_model,
)

MODEL_ALIASES: dict[tuple[str, str], str] = {
    ("regression", "random_forest"): "random_forest_reg",
    ("regression", "rf"): "random_forest_reg",
    ("regression", "xgboost"): "xgboost_reg",
    ("regression", "xgb"): "xgboost_reg",
    ("regression", "gradient_boosting"): "hist_gb_reg",
    ("regression", "decision_tree"): "decision_tree_reg",
    ("regression", "knn"): "knn_reg",
    ("regression", "mlp"): "mlp_reg",
    ("regression", "ols"): "linear_regression",
    ("regression", "elasticnet"): "elastic_net",
    ("regression", "elastic-net"): "elastic_net",
    ("regression", "enet"): "elastic_net",
    ("classification", "random_forest"): "random_forest_clf",
    ("classification", "rf"): "random_forest_clf",
    ("classification", "xgboost"): "xgboost_clf",
    ("classification", "xgb"): "xgboost_clf",
    ("classification", "gradient_boosting"): "hist_gb_clf",
    ("classification", "decision_tree_clf"): "decision_tree",
    ("classification", "dt"): "decision_tree",
    ("classification", "knn"): "knn_clf",
    ("classification", "svm"): "rbf_svm",
    ("classification", "mlp"): "mlp_clf",
    ("classification", "naive_bayes"): "gaussian_nb",
    ("clustering", "hierarchical"): "agglomerative",
    ("clustering", "gaussian_mixture"): "gmm",
    ("clustering", "gaussian-mixture"): "gmm",
}


def _resolve_model(task: str, model_id: str) -> str:
    return MODEL_ALIASES.get((task, model_id.lower()), model_id)


def cmd_gui(args: argparse.Namespace) -> int:
    app_path = ROOT / "app" / "streamlit_app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(args.port)]
    if args.headless:
        cmd.extend(["--server.headless", "true"])
    return subprocess.call(cmd, cwd=ROOT)


def cmd_analyze(_args: argparse.Namespace) -> int:
    eda_script = ROOT / "src" / "eda" / "run_eda1.py"
    return subprocess.call([sys.executable, str(eda_script)], cwd=ROOT)


def cmd_list_models(args: argparse.Namespace) -> int:
    specs = list_specs(args.task)
    rows = [
        {
            "task": s.task,
            "model_id": s.model_id,
            "display_name": s.display_name,
            "family": s.family,
            "cost": s.cost_hint,
            "origin": s.track_origin,
        }
        for s in specs
    ]
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    mid = _resolve_model(args.task, args.model)
    spec = get_spec(args.task, mid)
    store = get_store()

    provided_opts = {
        "variants": getattr(args, "variants", False),
        "with_optional": getattr(args, "with_optional", False),
        "tol": getattr(args, "tol", None),
        "alpha": getattr(args, "alpha", None),
        "l1_ratio": getattr(args, "l1_ratio", None),
        "agent_min_freq": getattr(args, "agent_min_freq", None),
        "calibrate": getattr(args, "calibrate", False),
        "var_smoothing": getattr(args, "var_smoothing", None),
        "threshold": getattr(args, "threshold", None),
        "criterion": getattr(args, "criterion", None),
        "max_depth": getattr(args, "max_depth", None),
        "min_samples_leaf": getattr(args, "min_samples_leaf", None),
        "ccp_alpha": getattr(args, "ccp_alpha", None),
        "class_weight": getattr(args, "class_weight", None),
    }
    try:
        model_opts = validate_model_options(spec, provided_opts)
        prefix = "variants" if model_opts.get("variants") else (
            args.mode if args.feature_space == "original" else f"{args.mode}_{args.feature_space}"
        )
        run_name, _ = resolve_run_name(args.run_name, prefix=prefix, task=args.task, model_id=mid, store=store)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    splits_arg = None
    source = "project"
    ds_name = "H2 City Hotel (official splits)"
    if args.data:
        df_u = load_uploaded_table(args.data)
        tr, va, te, _ = prepare_user_splits(df_u, task=args.task)
        splits_arg = (tr, va, te)
        source = "user"
        ds_name = Path(args.data).name

    eff_mode = args.mode
    custom_params: dict | None = None
    extra_tables: dict | None = None

    if mid == "linear_regression" and model_opts.get("variants"):
        tr_v, va_v, te_v = splits_arg if splits_arg is not None else ensure_task_splits("regression")
        tol_val = float(model_opts.get("tol", 0.005))
        winning_params, extra_tables = run_linear_regression_variants(
            tr_v,
            va_v,
            with_optional=bool(model_opts.get("with_optional", False)),
            tol=tol_val,
            progress_cb=lambda p, m: print(f"[variants {p * 100:5.1f}%] {m}"),
        )
        eff_mode = "custom"
        custom_params = winning_params
        splits_arg = (tr_v, va_v, te_v)
    elif mid == "elastic_net" and any(
        provided_opts[k] is not None for k in ("alpha", "l1_ratio", "agent_min_freq")
    ):
        base_p = dict(spec.tuned_params if args.mode == "tuned_preset" else spec.baseline_params)
        if provided_opts["alpha"] is not None:
            base_p["alpha"] = float(provided_opts["alpha"])
        if provided_opts["l1_ratio"] is not None:
            base_p["l1_ratio"] = float(provided_opts["l1_ratio"])
        if provided_opts["agent_min_freq"] is not None:
            base_p["agent_min_frequency"] = int(provided_opts["agent_min_freq"])
        try:
            ElasticNetConfig.from_params(base_p)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        eff_mode = "custom"
        custom_params = base_p
    elif mid in ("gaussian_nb", "xgboost_clf") and any(
        provided_opts[k] not in (None, False) for k in ("calibrate", "var_smoothing", "threshold")
    ):
        base_p = dict(spec.tuned_params if args.mode == "tuned_preset" else spec.baseline_params)
        if provided_opts["calibrate"]:
            base_p["calibrate"] = True
        if provided_opts["var_smoothing"] is not None:
            base_p["var_smoothing"] = float(provided_opts["var_smoothing"])
        if provided_opts["threshold"] is not None:
            base_p["threshold"] = float(provided_opts["threshold"])
        eff_mode = "custom"
        custom_params = base_p
    elif mid == "decision_tree" and any(
        provided_opts[k] not in (None, False)
        for k in ("criterion", "max_depth", "min_samples_leaf", "ccp_alpha", "class_weight", "calibrate", "threshold")
    ):
        base_p = dict(spec.tuned_params if args.mode == "tuned_preset" else spec.baseline_params)
        if provided_opts["criterion"] is not None:
            base_p["criterion"] = str(provided_opts["criterion"])
        if provided_opts["max_depth"] is not None:
            base_p["max_depth"] = int(provided_opts["max_depth"])
        if provided_opts["min_samples_leaf"] is not None:
            base_p["min_samples_leaf"] = int(provided_opts["min_samples_leaf"])
        if provided_opts["ccp_alpha"] is not None:
            base_p["ccp_alpha"] = float(provided_opts["ccp_alpha"])
        if provided_opts["class_weight"] is not None:
            base_p["class_weight"] = str(provided_opts["class_weight"])
        if provided_opts["calibrate"]:
            base_p["calibrate"] = True
        if provided_opts["threshold"] is not None:
            base_p["threshold"] = float(provided_opts["threshold"])
        eff_mode = "custom"
        custom_params = base_p

    bundle = train_supervised_model(
        task=args.task,
        model_id=mid,
        mode=eff_mode,
        custom_params=custom_params,
        feature_space=args.feature_space,
        pca_components=args.pca,
        evaluate_test=False,
        splits=splits_arg,
        dataset_name=ds_name,
        source=source,
        variant_override=run_name,
        run_name=run_name,
        store=store,
        extra_tables_override=extra_tables,
        progress_cb=lambda p, m: print(f"[{p * 100:5.1f}%] {m}"),
    )
    print(f"\nSaved run '{run_name}' -> bundle: {bundle.card.bundle_id}")
    print(json.dumps(bundle.card.metrics, indent=2))
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    mid = _resolve_model(args.task, args.model)
    store = get_store()
    prefix = "tuned" if args.feature_space == "original" else f"tuned_{args.feature_space}"
    try:
        run_name, _ = resolve_run_name(args.run_name, prefix=prefix, task=args.task, model_id=mid, store=store)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    bundle = train_supervised_model(
        task=args.task,
        model_id=mid,
        mode="tune",
        search_method=args.method,
        cv_folds=args.cv,
        n_iter=args.n_iter,
        feature_space=args.feature_space,
        tune_threshold=(args.task == "classification"),
        evaluate_test=True,
        variant_override=run_name,
        run_name=run_name,
        store=store,
        progress_cb=lambda p, m: print(f"[{p * 100:5.1f}%] {m}"),
    )
    print(f"\nSaved tuned run '{run_name}' -> bundle: {bundle.card.bundle_id}")
    print("Best params:", json.dumps(bundle.card.params, indent=2))
    print("Metrics:", json.dumps(bundle.card.metrics, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    store = get_store()
    mid = None if args.model == "all" else _resolve_model(args.task, args.model)
    try:
        bundles = find_bundles_by_run_name(store, task=args.task, run_name=args.run_name, model_id=mid)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not bundles:
        avail = sorted({b.card.variant for b in store.list_bundles(task=args.task, model_id=mid)})
        avail_str = ", ".join(avail) if avail else "(none)"
        print(
            f"No saved run '{args.run_name}' found for task={args.task}, model={args.model}. "
            f"Available runs: {avail_str}",
            file=sys.stderr,
        )
        return 1

    if args.data:
        eval_df = load_uploaded_table(args.data)
    else:
        _, val_df, test_df = ensure_task_splits(args.task)
        eval_df = test_df if args.split == "test" else val_df

    rows = []
    for b in bundles:
        ev = evaluate_bundle_on_data(b, eval_df)
        rows.append(
            {
                "run_name": b.card.variant,
                "bundle_id": b.card.bundle_id,
                "space": b.card.feature_space,
                "deployed": "*" if b.card.is_deployed else "",
                **{k: round(ev["metrics"][k], 4) if isinstance(ev["metrics"].get(k), float) else ev["metrics"].get(k) for k in TASK_METRICS[args.task]},
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def cmd_cluster(args: argparse.Namespace) -> int:
    mid = _resolve_model("clustering", args.algorithm)
    spec = get_spec("clustering", mid)
    store = get_store()

    provided_opts = {
        "init": getattr(args, "init", None),
        "n_init": getattr(args, "n_init", None),
        "linkage": getattr(args, "linkage", None),
        "metric": getattr(args, "metric", None),
    }
    try:
        model_opts = validate_model_options(spec, provided_opts)
        if mid == "agglomerative":
            from src.clustering.agglomerative.pipeline import validate_agglomerative_params

            validate_agglomerative_params(
                model_opts.get("linkage", spec.baseline_params["linkage"]),
                model_opts.get("metric", spec.baseline_params["metric"]),
            )
        fs = "original" if str(args.pca).lower() == "none" else "pca"
        pca_v = None if fs == "original" else float(args.pca)
        prefix = args.mode if fs == "pca" else f"{args.mode}_nopca"
        run_name, _ = resolve_run_name(args.run_name, prefix=prefix, task="clustering", model_id=mid, store=store)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    custom_p: dict = {}
    if args.k:
        custom_p["n_clusters"] = args.k
        custom_p["n_components"] = args.k
    if provided_opts["init"] is not None:
        custom_p["init"] = model_opts["init"]
    if provided_opts["n_init"] is not None:
        custom_p["n_init"] = int(model_opts["n_init"])
    if provided_opts["linkage"] is not None:
        custom_p["linkage"] = model_opts["linkage"]
    if provided_opts["metric"] is not None:
        custom_p["metric"] = model_opts["metric"]

    mode = "custom" if custom_p and args.mode == "baseline" else args.mode

    bundle = train_clustering_model(
        model_id=mid,
        mode=mode,
        custom_params=custom_p or None,
        feature_space=fs,
        pca_components=pca_v,
        variant_override=run_name,
        run_name=run_name,
        store=store,
        progress_cb=lambda p, m: print(f"[{p * 100:5.1f}%] {m}"),
    )
    print(f"\nSaved clustering run '{run_name}' -> bundle: {bundle.card.bundle_id}")
    print(json.dumps(bundle.card.metrics, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    store = get_store()
    if args.input:
        df_in = load_uploaded_table(args.input)
        reg_b = store.get_deployed("regression")
        clf_b = store.get_deployed("classification")
        clu_b = store.get_deployed("clustering")
        scored = predict_batch_dataframe(
            df_in,
            reg_bundle_id=reg_b.card.bundle_id if reg_b and args.task in ("regression", "all") else None,
            clf_bundle_id=clf_b.card.bundle_id if clf_b and args.task in ("classification", "all") else None,
            clu_bundle_id=clu_b.card.bundle_id if clu_b and args.task == "all" else None,
            store=store,
        )
        if args.output:
            scored.to_csv(args.output, index=False)
            print(f"Wrote {len(scored):,} predictions to {args.output}")
        else:
            print(scored.head(15).to_string(index=False))
        return 0

    preset_name = args.preset or next(iter(BOOKING_PRESETS.keys()))
    booking = BOOKING_PRESETS.get(preset_name, next(iter(BOOKING_PRESETS.values())))
    res = predict_single_booking(booking, store=store)
    print(f"Preset booking: {preset_name}")
    if args.task in ("regression", "all") and res["regression"]:
        r = res["regression"]
        print(f"  Predicted ADR       : €{r['pred_adr']:.2f}  [{r['model_name']}]")
    if args.task in ("classification", "all") and res["classification"]:
        c = res["classification"]
        print(f"  Cancel Probability  : {c['cancel_proba']:.2%} -> {c['decision_label']} (thr={c['threshold']:.2f})  [{c['model_name']}]")
    if args.task == "all" and res["clustering"]:
        k = res["clustering"]
        print(f"  Assigned Segment    : Cluster {k['cluster']}  [{k['model_name']}]")
    return 0


def cmd_build_artifacts(args: argparse.Namespace) -> int:
    built = build_official_artifacts(
        core_only=args.core_only,
        run_grid_search=not args.fast,
        skip_existing=args.resume,
        progress_cb=lambda p, m: print(f"[{p * 100:5.1f}%] {m}", flush=True),
    )
    print(f"\nSuccessfully built {len(built)} official artifact bundles.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="City Hotel Booking Demand — CLI & ML Studio")
    sub = p.add_subparsers(dest="command", required=False)

    im = sub.add_parser("menu", aliases=["interactive"], help="Launch the interactive CLI menu with in-menu Help")
    im.set_defaults(func=lambda _args: run_interactive_menu(main))

    g = sub.add_parser("gui", help="Launch the interactive Streamlit ML Studio")
    g.add_argument("--port", type=int, default=8501)
    g.add_argument("--headless", action="store_true")
    g.set_defaults(func=cmd_gui)

    a = sub.add_parser("analyze", help="Run exploratory data analysis (writes outputs/eda/)")
    a.set_defaults(func=cmd_analyze)

    lm = sub.add_parser("list-models", help="List all registered models across tracks")
    lm.add_argument("--task", choices=["regression", "classification", "clustering"], default=None)
    lm.set_defaults(func=cmd_list_models)

    tr = sub.add_parser("train", help="Train a supervised regression or classification model")
    tr.add_argument("--task", choices=["regression", "classification"], required=True)
    tr.add_argument("--model", required=True, help="Model ID (e.g. linear_regression, gaussian_nb)")
    tr.add_argument("--mode", choices=["baseline", "tuned_preset"], default="baseline")
    tr.add_argument("--feature-space", choices=["original", "pca", "lda"], default="original")
    tr.add_argument("--pca", type=float, default=0.90)
    tr.add_argument("--data", default=None, help="Optional path to custom CSV/XLSX to train on")
    tr.add_argument("--run-name", default=None, help="Explicit run name (defaults to timestamp; colliding name replaces that run cleanly)")
    # Model-specific options (validated per model via ModelSpec.cli_options)
    tr.add_argument("--variants", action="store_true", default=False, help="[linear_regression] Run 5-stage ablation variant tests and fit winning config")
    tr.add_argument("--with-optional", action="store_true", default=False, help="[linear_regression] Include Test 6 (night features) with --variants")
    tr.add_argument("--tol", type=float, default=None, help="[linear_regression] Relative RMSE tolerance for --variants (default 0.005)")
    tr.add_argument("--alpha", type=float, default=None, help="[elastic_net] Override regularization strength alpha (> 0)")
    tr.add_argument("--l1-ratio", type=float, default=None, help="[elastic_net] Override L1/L2 mixing ratio in (0, 1]")
    tr.add_argument("--agent-min-freq", type=int, default=None, help="[elastic_net] Override Agent one-hot min_frequency (>= 1)")
    tr.add_argument("--calibrate", action="store_true", default=False, help="[gaussian_nb, decision_tree, xgboost_clf] Wrap classifier in 5-fold Sigmoid calibration")
    tr.add_argument("--var-smoothing", type=float, default=None, help="[gaussian_nb] Override var_smoothing")
    tr.add_argument("--threshold", type=float, default=None, help="[gaussian_nb, decision_tree, xgboost_clf] Override decision threshold")
    tr.add_argument("--criterion", choices=["gini", "entropy", "log_loss"], default=None, help="[decision_tree] Impurity split criterion")
    tr.add_argument("--max-depth", type=int, default=None, help="[decision_tree] Maximum tree depth (0 = unlimited)")
    tr.add_argument("--min-samples-leaf", type=int, default=None, help="[decision_tree] Minimum samples per leaf")
    tr.add_argument("--ccp-alpha", type=float, default=None, help="[decision_tree] Cost-complexity pruning alpha")
    tr.add_argument("--class-weight", choices=["none", "balanced"], default=None, help="[decision_tree] Class weighting mode")
    tr.set_defaults(func=cmd_train)

    tu = sub.add_parser("tune", help="Run CV hyperparameter optimization for a supervised model")
    tu.add_argument("--task", choices=["regression", "classification"], required=True)
    tu.add_argument("--model", required=True)
    tu.add_argument("--method", choices=["random", "grid", "optuna"], default="random")
    tu.add_argument("--cv", type=int, default=5)
    tu.add_argument("--n-iter", type=int, default=10)
    tu.add_argument("--feature-space", choices=["original", "pca", "lda"], default="original")
    tu.add_argument("--run-name", default=None, help="Explicit run name (defaults to timestamp; colliding name replaces that run cleanly)")
    tu.set_defaults(func=cmd_tune)

    ev = sub.add_parser("evaluate", help="Evaluate a saved run on val, test, or custom CSV")
    ev.add_argument("--task", choices=["regression", "classification"], required=True)
    ev.add_argument("--model", default="all")
    ev.add_argument("--run-name", required=True, help="Explicit saved run name to evaluate (or 'all')")
    ev.add_argument("--split", choices=["val", "test"], default="val")
    ev.add_argument("--data", default=None)
    ev.set_defaults(func=cmd_evaluate)

    cl = sub.add_parser("cluster", help="Run or optimize an unsupervised clustering algorithm")
    cl.add_argument("--algorithm", default="kmeans", help="kmeans | gmm | agglomerative | dbscan")
    cl.add_argument("--mode", choices=["baseline", "tune"], default="baseline")
    cl.add_argument("--k", type=int, default=None)
    cl.add_argument("--pca", default="0.90", help="'none' or float variance ratio like 0.90")
    cl.add_argument("--run-name", default=None, help="Explicit run name (defaults to timestamp; colliding name replaces that run cleanly)")
    # Model-specific clustering options (validated per model via ModelSpec.cli_options)
    cl.add_argument("--init", default=None, help="[kmeans] Centroid initialization ('k-means++' or 'random')")
    cl.add_argument("--n-init", type=int, default=None, help="[kmeans] Number of centroid initializations")
    cl.add_argument("--linkage", default=None, help="[agglomerative] Linkage criterion ('ward', 'complete', 'average', 'single')")
    cl.add_argument("--metric", default=None, help="[agglomerative] Distance metric ('euclidean', 'manhattan', 'cosine')")
    cl.set_defaults(func=cmd_cluster)

    pr = sub.add_parser("predict", help="Run saved inference pipelines on a preset or CSV file")
    pr.add_argument("--task", choices=["regression", "classification", "all"], default="all")
    pr.add_argument("--preset", choices=list(BOOKING_PRESETS.keys()), default=None)
    pr.add_argument("--input", default=None, help="Batch CSV/XLSX file to score")
    pr.add_argument("--output", default=None, help="Output CSV path for batch predictions")
    pr.set_defaults(func=cmd_predict)

    ba = sub.add_parser("build-artifacts", help="Build all official baseline, tuned, and PCA/LDA bundles")
    ba.add_argument("--fast", action="store_true", help="Use validated tuned presets instead of full CV search")
    ba.add_argument("--core-only", action="store_true", help="Build only the 3 Milestone 1 models")
    ba.add_argument("--resume", action="store_true", help="Skip bundles already present on disk")
    ba.set_defaults(func=cmd_build_artifacts)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        return run_interactive_menu(main)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
