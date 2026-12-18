"""Hyperparameter optimization routines for supervised (Grid/Randomized CV) and unsupervised tasks."""
from __future__ import annotations

import itertools
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score

from src.config import SEED
from src.evaluation.metrics import compute_clustering_metrics
from src.registry.specs import FeatureSpace, ModelSpec


def _is_pipeline_param_grid(search_space: dict[str, list[Any]]) -> bool:
    return any("__" in k for k in search_space)


def _remap_search_space_for_pipeline(pipe: Any, space: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Remap `classifier__*` keys to `classifier__estimator__*` when wrapped in CalibratedClassifierCV."""
    if not hasattr(pipe, "named_steps"):
        return dict(space)
    clf = pipe.named_steps.get("classifier")
    if not isinstance(clf, CalibratedClassifierCV):
        return dict(space)
    valid_params = pipe.get_params(deep=True)
    remapped: dict[str, list[Any]] = {}
    for k, v in space.items():
        if k.startswith("classifier__") and not k.startswith("classifier__estimator__") and k not in valid_params:
            candidate = "classifier__estimator__" + k[len("classifier__"):]
            if candidate in valid_params:
                remapped[candidate] = v
                continue
        remapped[k] = v
    return remapped


def _run_optuna_supervised_search(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    base: dict[str, Any],
    space: dict[str, list[Any]],
    cv: Any,
    cv_folds: int,
    n_iter: int,
    score_name: str,
    feature_space: FeatureSpace,
    n_components: float | int | None,
    progress_cb: Callable[[float, str], None] | None,
) -> tuple[Any, dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Run Optuna Bayesian TPE optimization over `space` (supports both config & pipeline params)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    is_pipe_grid = _is_pipeline_param_grid(space)
    if is_pipe_grid:
        template_pipe = spec.build_pipeline(base, feature_space, n_components)
        space = _remap_search_space_for_pipeline(template_pipe, space)
    n_trials = max(1, int(n_iter))
    trial_rows: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        sampled: dict[str, Any] = {}
        for key, vals in space.items():
            if not vals:
                continue
            if len(vals) == 1:
                sampled[key] = vals[0]
            else:
                sampled[key] = trial.suggest_categorical(key, list(vals))

        if progress_cb:
            progress_cb(
                min(0.95, 0.15 + 0.75 * (trial.number / n_trials)),
                f"Optuna TPE trial {trial.number + 1}/{n_trials}…",
            )

        t0 = time.perf_counter()
        if is_pipe_grid:
            est = spec.build_pipeline(base, feature_space, n_components)
            if sampled:
                est.set_params(**sampled)
        else:
            est = spec.build_pipeline({**base, **sampled}, feature_space, n_components)

        fold_scores = cross_val_score(est, X_train, y_train, cv=cv, scoring=score_name, n_jobs=2)
        fit_time = (time.perf_counter() - t0) / max(cv_folds, 1)
        mean_s = float(np.mean(fold_scores))
        std_s = float(np.std(fold_scores))

        row: dict[str, Any] = {f"param_{k}": v for k, v in sampled.items()}
        row["mean_test_score"] = mean_s
        row["std_test_score"] = std_s
        row["mean_fit_time"] = round(fit_time, 4)
        trial_rows.append(row)
        return mean_s

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_sampled: dict[str, Any] = {}
    for key, vals in space.items():
        if not vals:
            continue
        best_sampled[key] = vals[0] if len(vals) == 1 else study.best_params[key]

    clean_best = dict(base)
    if is_pipe_grid:
        for k, v in best_sampled.items():
            clean_best[k.split("__")[-1]] = v
        best_model = spec.build_pipeline(base, feature_space, n_components)
        if best_sampled:
            best_model.set_params(**best_sampled)
    else:
        clean_best.update(best_sampled)
        best_model = spec.build_pipeline(clean_best, feature_space, n_components)

    best_model.fit(X_train, y_train)

    trials_df = (
        pd.DataFrame(trial_rows)
        .sort_values("mean_test_score", ascending=False)
        .reset_index(drop=True)
    )
    trials_df["rank_test_score"] = np.arange(1, len(trials_df) + 1)

    summary = {
        "method": "optuna",
        "scoring": score_name,
        "cv_folds": cv_folds,
        "n_candidates": int(len(trials_df)),
        "best_cv_score": float(study.best_value),
        "best_params": clean_best,
        "search_space": {k: [str(x) if x is None else x for x in v] for k, v in space.items()},
    }
    return best_model, clean_best, trials_df, summary


def run_supervised_search(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    base_params: dict[str, Any] | None = None,
    search_space: dict[str, list[Any]] | None = None,
    method: str = "random",
    cv_folds: int = 5,
    n_iter: int = 12,
    scoring: str | None = None,
    feature_space: FeatureSpace = "original",
    n_components: float | int | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[Any, dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Tune a supervised model strictly on training folds (never touching the test split)."""
    base = dict(spec.default_param_dict())
    if base_params:
        base.update(base_params)
    space = dict(search_space or spec.search_space)
    score_name = scoring or spec.default_scoring

    cv = (
        StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
        if spec.task == "classification"
        else KFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    )

    if method == "optuna":
        return _run_optuna_supervised_search(
            spec=spec,
            X_train=X_train,
            y_train=y_train,
            base=base,
            space=space,
            cv=cv,
            cv_folds=cv_folds,
            n_iter=n_iter,
            score_name=score_name,
            feature_space=feature_space,
            n_components=n_components,
            progress_cb=progress_cb,
        )

    # Case A: config-level search space (e.g. LinearRegression variant parameters)
    if not _is_pipeline_param_grid(space):
        keys = list(space.keys())
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]
        if method == "random" and len(combos) > n_iter:
            rng = np.random.default_rng(SEED)
            idx = rng.choice(len(combos), size=n_iter, replace=False)
            combos = [combos[int(i)] for i in idx]

        from sklearn.model_selection import cross_val_score

        rows = []
        best_score = -np.inf
        best_cfg: dict[str, Any] = dict(base)
        for idx, override in enumerate(combos):
            cand_params = {**base, **override}
            if progress_cb:
                progress_cb((idx + 0.2) / max(len(combos), 1), f"Evaluating candidate {idx + 1}/{len(combos)}: {override}")
            est = spec.build_pipeline(cand_params, feature_space, n_components)
            fold_scores = cross_val_score(est, X_train, y_train, cv=cv, scoring=score_name, n_jobs=2)
            mean_s = float(np.mean(fold_scores))
            std_s = float(np.std(fold_scores))
            row = {f"param_{k}": v for k, v in override.items()}
            row["mean_test_score"] = mean_s
            row["std_test_score"] = std_s
            rows.append(row)
            if mean_s > best_score:
                best_score = mean_s
                best_cfg = cand_params

        best_model = spec.build_pipeline(best_cfg, feature_space, n_components)
        best_model.fit(X_train, y_train)
        trials_df = pd.DataFrame(rows).sort_values("mean_test_score", ascending=False).reset_index(drop=True)
        trials_df["rank_test_score"] = np.arange(1, len(trials_df) + 1)
        summary = {
            "method": method,
            "scoring": score_name,
            "cv_folds": cv_folds,
            "n_candidates": len(combos),
            "best_cv_score": float(best_score),
            "best_params": best_cfg,
            "search_space": space,
        }
        return best_model, best_cfg, trials_df, summary

    # Case B: estimator parameter grid via sklearn GridSearchCV / RandomizedSearchCV
    est = spec.build_pipeline(base, feature_space, n_components)
    space = _remap_search_space_for_pipeline(est, space)
    total_grid = int(np.prod([len(v) for v in space.values()])) if space else 1
    if method == "grid" or total_grid <= n_iter:
        searcher: Any = GridSearchCV(
            est, param_grid=space, scoring=score_name, cv=cv, n_jobs=2, refit=True
        )
        effective_method = "grid"
        n_cand = total_grid
    else:
        searcher = RandomizedSearchCV(
            est, param_distributions=space, n_iter=n_iter, scoring=score_name,
            cv=cv, random_state=SEED, n_jobs=2, refit=True,
        )
        effective_method = "random"
        n_cand = n_iter

    if progress_cb:
        progress_cb(0.25, f"Running {effective_method} search ({n_cand} candidates × {cv_folds} folds)…")
    searcher.fit(X_train, y_train)

    cv_df = pd.DataFrame(searcher.cv_results_)
    keep_cols = [
        c for c in cv_df.columns
        if c.startswith("param_") or c in ("mean_test_score", "std_test_score", "mean_fit_time", "rank_test_score")
    ]
    trials_df = cv_df[keep_cols].sort_values("rank_test_score").reset_index(drop=True)

    clean_best = dict(base)
    for k, v in searcher.best_params_.items():
        short_k = k.split("__")[-1]
        clean_best[short_k] = v

    summary = {
        "method": effective_method,
        "scoring": score_name,
        "cv_folds": cv_folds,
        "n_candidates": int(len(trials_df)),
        "best_cv_score": float(searcher.best_score_),
        "best_params": clean_best,
        "search_space": {k: [str(x) if x is None else x for x in v] for k, v in space.items()},
    }
    #best pipeline/ hyperparam/ combination results and summary for search
    return searcher.best_estimator_, clean_best, trials_df, summary


def run_clustering_search(
    spec: ModelSpec,
    X_raw: pd.DataFrame,
    base_params: dict[str, Any] | None = None,
    search_space: dict[str, list[Any]] | None = None,
    feature_space: FeatureSpace = "pca",
    n_components: float | int | None = 0.90,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[Any, dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Optimize unsupervised clustering parameters strictly using internal criteria (Silhouette/DB/BIC)."""
    base = dict(spec.default_param_dict())
    if base_params:
        base.update(base_params)
    space = dict(search_space or spec.search_space)
    keys = list(space.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(space[k] for k in keys))]

    rows = []
    best_sil = -np.inf
    best_params = dict(base)
    best_pipe = None

    for idx, override in enumerate(combos):
        cand = {**base, **override}
        if progress_cb:
            progress_cb((idx + 0.15) / max(len(combos), 1), f"Clustering candidate {idx + 1}/{len(combos)}: {override}")
        try:
            pipe = spec.build_pipeline(cand, feature_space, n_components)
        except ValueError:
            # Skip invalid hyperparameter combinations (e.g. linkage='ward' with non-euclidean metric).
            continue
        est = pipe.named_steps["clusterer"]
        X_trans = pipe[:-1].fit_transform(X_raw)
        if hasattr(est, "fit_predict"):
            labels = est.fit_predict(X_trans)
        else:
            est.fit(X_trans)
            labels = est.predict(X_trans)

        m = compute_clustering_metrics(X_trans, labels)
        row: dict[str, Any] = {f"param_{k}": v for k, v in override.items()}
        k_val = override.get("n_clusters") or override.get("n_components") or m["n_clusters"]
        row["k"] = int(k_val) if k_val is not None else m["n_clusters"]
        row["silhouette"] = m["silhouette"]
        row["davies_bouldin"] = m["davies_bouldin"]
        row["calinski_harabasz"] = m["calinski_harabasz"]
        row["min_cluster_pct"] = m["min_cluster_pct"]
        row["noise_pct"] = m["noise_pct"]
        if hasattr(est, "inertia_"):
            row["inertia"] = float(est.inertia_)
        if hasattr(est, "bic"):
            row["bic"] = float(est.bic(X_trans))
            row["aic"] = float(est.aic(X_trans))
        row["mean_test_score"] = m["silhouette"] if m["silhouette"] is not None else -1.0
        rows.append(row)

        # Require >= 2 clusters, < 50% noise (DBSCAN), and >= 5% smallest cluster to prevent
        # degenerate single-outlier splits (common in complete/average Euclidean hierarchical linkage).
        sil = m["silhouette"]
        valid = (
            sil is not None
            and m["n_clusters"] >= 2
            and m["noise_pct"] < 0.50
            and m["min_cluster_pct"] >= 0.05
        )
        if valid and float(sil) > best_sil:
            best_sil = float(sil)
            best_params = cand
            best_pipe = pipe

    if best_pipe is None:
        best_pipe = spec.build_pipeline(best_params, feature_space, n_components)
        best_pipe.fit(X_raw)

    trials_df = pd.DataFrame(rows)
    summary = {
        "method": "grid_unsupervised",
        "scoring": "silhouette (internal, zero target labels)",
        "n_candidates": len(combos),
        "best_cv_score": float(best_sil) if best_sil > -np.inf else None,
        "best_params": best_params,
        "search_space": space,
    }
    return best_pipe, best_params, trials_df, summary
