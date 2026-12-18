"""Standalone Stage 1 (feature/encoding/target ablations) & Stage 2 (Optuna TPE study) runner.

Strictly uses data/preprocessed/train.csv and data/preprocessed/val.csv.
test.csv is NEVER read here.

Usage (from repo root):
    python src/regression/xgboost_reg/train.py --ablation
    python src/regression/xgboost_reg/train.py --tune --n-trials 50
    python src/regression/xgboost_reg/train.py --ablation --tune --n-trials 50
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import SEED, split_dir  # noqa: E402
from src.evaluation.metrics import compute_regression_metrics  # noqa: E402
from src.regression.linear_regression.linear_regression import (  # noqa: E402
    _clip_nonnegative,
    _expm1_clip,
    _identity,
)
from src.regression.linear_regression.preprocessing import (  # noqa: E402
    fit_iqr_limits,
    paying_only,
    within_limits,
)
from src.regression.xgboost_reg.features import (  # noqa: E402
    TARGET,
    XGBRegressionConfig,
    assert_no_leakage,
    engineer_xgb_features,
)
from src.regression.xgboost_reg.preprocessing import build_xgb_preprocessor  # noqa: E402

OUTPUT_DIR = ROOT / "outputs" / "regression" / "xgboost_reg"
SELECTED_CONFIG_PATH = OUTPUT_DIR / "selected_config.json"

NOISE_TOL = 0.005  # 0.5% relative validation RMSE threshold for parsimony / extra feature adoption

# Fixed moderate-capacity XGBoost parameters used during Stage 1 representation ablations
STAGE1_FIXED_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.08,
    "max_depth": 6,
    "min_child_weight": 1.0,
    "gamma": 0.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
}

# Untuned standard XGBoost baseline defaults
BASELINE_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.3,
    "max_depth": 6,
    "min_child_weight": 1.0,
    "gamma": 0.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
}


def load_train_val() -> tuple[pd.DataFrame, pd.DataFrame]:
    sdir = split_dir("regression")
    train_df = paying_only(pd.read_csv(sdir / "train.csv"))
    val_df = paying_only(pd.read_csv(sdir / "val.csv"))
    return train_df, val_df


def _build_xgb_estimator(cfg: XGBRegressionConfig, xgb_params: dict[str, Any]) -> XGBRegressor:
    enable_cat = cfg.cat_encoding == "native_cat"
    est_kwargs: dict[str, Any] = {
        "n_estimators": int(xgb_params.get("n_estimators", 100)),
        "learning_rate": float(xgb_params.get("learning_rate", 0.3)),
        "max_depth": int(xgb_params.get("max_depth", 6)),
        "min_child_weight": float(xgb_params.get("min_child_weight", 1.0)),
        "gamma": float(xgb_params.get("gamma", 0.0)),
        "subsample": float(xgb_params.get("subsample", 1.0)),
        "colsample_bytree": float(xgb_params.get("colsample_bytree", 1.0)),
        "reg_alpha": float(xgb_params.get("reg_alpha", 0.0)),
        "reg_lambda": float(xgb_params.get("reg_lambda", 1.0)),
        "objective": cfg.objective,
        "tree_method": "hist",
        "enable_categorical": enable_cat,
        "random_state": SEED,
        "n_jobs": -1,
    }
    if enable_cat:
        est_kwargs["max_cat_to_onehot"] = int(xgb_params.get("max_cat_to_onehot", 4))
        est_kwargs["max_cat_threshold"] = int(xgb_params.get("max_cat_threshold", 32))
    return XGBRegressor(**est_kwargs)


def build_pipeline_from_cfg(
    cfg: XGBRegressionConfig,
    xgb_params: dict[str, Any],
) -> TransformedTargetRegressor:
    pipe = Pipeline(
        [
            ("engineer", FunctionTransformer(engineer_xgb_features, validate=False)),
            ("preprocess", build_xgb_preprocessor(cfg, feature_space="original")),
            ("regressor", _build_xgb_estimator(cfg, xgb_params)),
        ]
    )
    func, inv = (np.log1p, _expm1_clip) if cfg.log_target else (_identity, _clip_nonnegative)
    return TransformedTargetRegressor(
        regressor=pipe, func=func, inverse_func=inv, check_inverse=False
    )


def _eval_config(
    cfg: XGBRegressionConfig,
    xgb_params: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cv_folds: int = 5,
) -> dict[str, Any]:
    tr_work = train_df
    if cfg.iqr_factor is not None:
        limits = fit_iqr_limits(tr_work[TARGET], cfg.iqr_factor)
        tr_work = tr_work[within_limits(tr_work[TARGET], limits)]

    X_train, y_train = tr_work.drop(columns=[TARGET]), tr_work[TARGET]
    X_val, y_val = val_df.drop(columns=[TARGET]), val_df[TARGET]

    # 5-fold CV RMSE on original EUR scale
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    fold_rmses: list[float] = []
    for tr_idx, va_idx in kf.split(X_train):
        m = build_pipeline_from_cfg(cfg, xgb_params)
        m.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        p = np.asarray(m.predict(X_train.iloc[va_idx]), dtype=float)
        fold_rmses.append(float(compute_regression_metrics(y_train.iloc[va_idx], p)["RMSE"]))

    # Full train -> val fit
    t0 = time.perf_counter()
    model = build_pipeline_from_cfg(cfg, xgb_params)
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0

    prep = model.regressor_.named_steps["preprocess"]
    feat_names = [str(f) for f in prep.get_feature_names_out()]
    assert_no_leakage(feat_names)

    val_pred = np.asarray(model.predict(X_val), dtype=float)
    val_m = compute_regression_metrics(y_val, val_pred)
    tr_pred = np.asarray(model.predict(X_train), dtype=float)
    tr_m = compute_regression_metrics(y_train, tr_pred)

    return {
        "train_RMSE": float(tr_m["RMSE"]),
        "cv_RMSE_mean": float(np.mean(fold_rmses)),
        "cv_RMSE_std": float(np.std(fold_rmses)),
        "val_RMSE": float(val_m["RMSE"]),
        "val_MAE": float(val_m["MAE"]),
        "val_R2": float(val_m["R2"]),
        "n_train_rows": int(len(tr_work)),
        "n_features": int(len(feat_names)),
        "fit_time_s": round(fit_s, 3),
    }


def _pick_parsimonious(rows: list[dict[str, Any]], tol: float = NOISE_TOL) -> int:
    """Choose the earliest (simplest) candidate within `tol` relative RMSE of the best."""
    best_rmse = min(r["val_RMSE"] for r in rows)
    cutoff = best_rmse * (1.0 + tol)
    return next(i for i, r in enumerate(rows) if r["val_RMSE"] <= cutoff)


def run_stage1_ablations(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cv_folds: int = 5,
    tol: float = NOISE_TOL,
    output_dir: Path = OUTPUT_DIR,
) -> XGBRegressionConfig:
    """Run controlled Stage 1 ablations on feature set, encoding, target/loss, and IQR filter."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    print("\n=== Stage 1A: Feature Set Ablation (fixed OHE + raw ADR) ===")
    cfg = XGBRegressionConfig(feature_set="tree_basic", cat_encoding="ohe", log_target=False)
    # 0. Honest untuned baseline reference (not part of Stage 1 selection, logged for table)
    base_metrics = _eval_config(cfg, BASELINE_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
    all_rows.append(
        {
            "stage": "0_baseline_default",
            "candidate": "baseline_default_xgb",
            **cfg.to_dict(),
            **base_metrics,
            "selected": False,
        }
    )
    print(f"  [baseline default] val_RMSE={base_metrics['val_RMSE']:.4f} | cv_RMSE={base_metrics['cv_RMSE_mean']:.4f} | R2={base_metrics['val_R2']:.4f}")

    # 1A. Feature sets (ordered simplest -> richest)
    fs_candidates = [
        ("ols_exact", replace(cfg, feature_set="ols_exact", use_prev_not_canceled=False)),
        ("tree_basic", replace(cfg, feature_set="tree_basic", use_prev_not_canceled=False)),
        ("tree_rich", replace(cfg, feature_set="tree_rich", use_prev_not_canceled=False)),
    ]
    fs_rows: list[dict[str, Any]] = []
    for label, cand_cfg in fs_candidates:
        m = _eval_config(cand_cfg, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
        row = {"stage": "1A_feature_set", "candidate": label, **cand_cfg.to_dict(), **m}
        fs_rows.append(row)
        print(f"  [{label:22s}] val_RMSE={m['val_RMSE']:.4f} | cv_RMSE={m['cv_RMSE_mean']:.4f} | R2={m['val_R2']:.4f} | feats={m['n_features']}")
    win_fs = _pick_parsimonious(fs_rows, tol=tol)
    for i, r in enumerate(fs_rows):
        r["selected"] = i == win_fs
    all_rows.extend(fs_rows)
    cfg = fs_candidates[win_fs][1]
    print(f"  -> Selected feature_set: {cfg.feature_set}")

    # 1A-ext: PreviousBookingsNotCanceled strict >0.5% check
    print("\n=== Stage 1A-ext: PreviousBookingsNotCanceled Check (>0.5% RMSE threshold) ===")
    base_fs_rmse = fs_rows[win_fs]["val_RMSE"]
    prev_cfg = replace(cfg, use_prev_not_canceled=True)
    prev_m = _eval_config(prev_cfg, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
    rel_gain = (base_fs_rmse - prev_m["val_RMSE"]) / base_fs_rmse
    adopt_prev = rel_gain > tol
    all_rows.append(
        {
            "stage": "1A_prev_not_canceled",
            "candidate": f"{cfg.feature_set}+PreviousBookingsNotCanceled",
            **prev_cfg.to_dict(),
            **prev_m,
            "selected": adopt_prev,
        }
    )
    print(
        f"  [+PreviousBookingsNotCanceled] val_RMSE={prev_m['val_RMSE']:.4f} "
        f"(rel_gain={rel_gain * 100:+.3f}% vs {base_fs_rmse:.4f}) -> {'ADOPT' if adopt_prev else 'REJECT (keep 17-col parity)'}"
    )
    if adopt_prev:
        cfg = prev_cfg

    # 1B: Categorical encoding ablation (pick strictly best val_RMSE, breaking ties by cv_RMSE_mean)
    print("\n=== Stage 1B: Categorical Encoding Ablation ===")
    enc_candidates = [
        ("ohe", replace(cfg, cat_encoding="ohe")),
        ("target_ohe", replace(cfg, cat_encoding="target_ohe")),
        ("native_cat", replace(cfg, cat_encoding="native_cat")),
    ]
    enc_rows: list[dict[str, Any]] = []
    for label, cand_cfg in enc_candidates:
        m = _eval_config(cand_cfg, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
        row = {"stage": "1B_cat_encoding", "candidate": label, **cand_cfg.to_dict(), **m}
        enc_rows.append(row)
        print(f"  [{label:22s}] val_RMSE={m['val_RMSE']:.4f} | cv_RMSE={m['cv_RMSE_mean']:.4f} | R2={m['val_R2']:.4f} | feats={m['n_features']}")
    win_enc = min(
        range(len(enc_rows)),
        key=lambda i: (round(enc_rows[i]["val_RMSE"], 2), enc_rows[i]["cv_RMSE_mean"]),
    )
    for i, r in enumerate(enc_rows):
        r["selected"] = i == win_enc
    all_rows.extend(enc_rows)
    cfg = enc_candidates[win_enc][1]
    print(f"  -> Selected cat_encoding: {cfg.cat_encoding}")

    # 1C: Target transform, loss objective, and outlier filter ablation
    print("\n=== Stage 1C: Target Transform, Loss & Outlier Filter Ablation ===")
    tgt_candidates = [
        ("raw_sqerr", replace(cfg, log_target=False, objective="reg:squarederror", iqr_factor=None)),
        ("log1p_sqerr", replace(cfg, log_target=True, objective="reg:squarederror", iqr_factor=None)),
        ("raw_pseudohuber", replace(cfg, log_target=False, objective="reg:pseudohubererror", iqr_factor=None)),
        ("raw_sqerr_iqr3", replace(cfg, log_target=False, objective="reg:squarederror", iqr_factor=3.0)),
    ]
    tgt_rows: list[dict[str, Any]] = []
    for label, cand_cfg in tgt_candidates:
        m = _eval_config(cand_cfg, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
        row = {"stage": "1C_target_loss_iqr", "candidate": label, **cand_cfg.to_dict(), **m}
        tgt_rows.append(row)
        print(f"  [{label:22s}] val_RMSE={m['val_RMSE']:.4f} | cv_RMSE={m['cv_RMSE_mean']:.4f} | R2={m['val_R2']:.4f}")
    win_tgt = _pick_parsimonious(tgt_rows, tol=0.002)
    for i, r in enumerate(tgt_rows):
        r["selected"] = i == win_tgt
    all_rows.extend(tgt_rows)
    cfg = tgt_candidates[win_tgt][1]
    print(f"  -> Selected Stage 1 config: {cfg.to_dict()}")

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(output_dir / "stage1_ablation_results.csv", index=False)
    print(f"\nSaved Stage 1 ablation table -> {output_dir / 'stage1_ablation_results.csv'}")
    return cfg


def run_stage2_optuna(
    cfg: XGBRegressionConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_trials: int = 50,
    cv_folds: int = 5,
    early_stopping_rounds: int = 40,
    max_estimators: int = 1500,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Run Stage 2 Optuna TPE Bayesian optimization minimizing 5-fold CV RMSE on train.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    tr_work = train_df
    if cfg.iqr_factor is not None:
        limits = fit_iqr_limits(tr_work[TARGET], cfg.iqr_factor)
        tr_work = tr_work[within_limits(tr_work[TARGET], limits)]

    X_train, y_train = tr_work.drop(columns=[TARGET]), tr_work[TARGET]
    X_val, y_val = val_df.drop(columns=[TARGET]), val_df[TARGET]

    # Pre-compute stateless engineered frame and per-fold preprocessed matrices once
    # (zero leakage: each fold's preprocessor is fit ONLY on its training indices!)
    print(f"\n=== Stage 2: Optuna Bayesian TPE Study ({n_trials} trials, {cv_folds}-fold CV, early_stopping={early_stopping_rounds}) ===")
    eng_train = engineer_xgb_features(X_train)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    prepared_folds: list[tuple[Any, np.ndarray, Any, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in kf.split(eng_train):
        prep = build_xgb_preprocessor(cfg, feature_space="original")
        y_tr_raw = y_train.iloc[tr_idx].to_numpy(dtype=float)
        y_va_raw = y_train.iloc[va_idx].to_numpy(dtype=float)
        y_tr_fit = np.log1p(y_tr_raw) if cfg.log_target else y_tr_raw
        y_va_fit = np.log1p(y_va_raw) if cfg.log_target else y_va_raw

        X_tr_t = prep.fit_transform(eng_train.iloc[tr_idx], y_tr_fit)
        X_va_t = prep.transform(eng_train.iloc[va_idx])
        assert_no_leakage([str(f) for f in prep.get_feature_names_out()])
        prepared_folds.append((X_tr_t, y_tr_fit, X_va_t, y_va_fit, y_va_raw))

    enable_cat = cfg.cat_encoding == "native_cat"

    def objective(trial: optuna.Trial) -> float:
        t0 = time.perf_counter()
        params: dict[str, Any] = {
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.20, log=True),
        }
        if enable_cat:
            params["max_cat_to_onehot"] = trial.suggest_categorical("max_cat_to_onehot", [4, 8])
            params["max_cat_threshold"] = trial.suggest_int("max_cat_threshold", 8, 64, step=8)

        fold_rmses: list[float] = []
        fold_best_iters: list[int] = []
        for fold_idx, (X_tr_t, y_tr_fit, X_va_t, y_va_fit, y_va_raw) in enumerate(prepared_folds):
            est = XGBRegressor(
                n_estimators=max_estimators,
                early_stopping_rounds=early_stopping_rounds,
                eval_metric="rmse",
                objective=cfg.objective,
                tree_method="hist",
                enable_categorical=enable_cat,
                random_state=SEED,
                n_jobs=-1,
                **params,
            )
            est.fit(X_tr_t, y_tr_fit, eval_set=[(X_va_t, y_va_fit)], verbose=False)
            raw_pred = np.asarray(est.predict(X_va_t), dtype=float)
            eur_pred = _expm1_clip(raw_pred) if cfg.log_target else _clip_nonnegative(raw_pred)
            rmse = float(np.sqrt(np.mean((y_va_raw - eur_pred) ** 2)))
            fold_rmses.append(rmse)
            best_it = int(getattr(est, "best_iteration", max_estimators - 1)) + 1
            fold_best_iters.append(best_it)

            trial.report(float(np.mean(fold_rmses)), step=fold_idx)
            if trial.should_prune():
                trial.set_user_attr("duration_s", round(time.perf_counter() - t0, 3))
                raise optuna.TrialPruned()

        mean_rmse = float(np.mean(fold_rmses))
        std_rmse = float(np.std(fold_rmses))
        med_iters = int(round(float(np.median(fold_best_iters))))
        mean_iters = int(round(float(np.mean(fold_best_iters))))

        trial.set_user_attr("cv_rmse_std", std_rmse)
        trial.set_user_attr("best_n_estimators", med_iters)
        trial.set_user_attr("mean_n_estimators", mean_iters)
        trial.set_user_attr("duration_s", round(time.perf_counter() - t0, 3))

        completed_vals = [t.value for t in trial.study.trials if t.value is not None]
        best_so_far = min([mean_rmse, *completed_vals])
        print(
            f"  Trial {trial.number + 1:3d}/{n_trials}: cv_RMSE={mean_rmse:.4f} ± {std_rmse:.4f} "
            f"(n_est={med_iters:4d}, depth={params['max_depth']}, lr={params['learning_rate']:.3f}, "
            f"{time.perf_counter() - t0:.1f}s, best={best_so_far:.4f})",
            flush=True,
        )
        return mean_rmse

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # Export all trials to CSV
    trial_rows: list[dict[str, Any]] = []
    for t in study.trials:
        if t.value is None:
            continue
        row: dict[str, Any] = {"trial": t.number}
        for k, v in t.params.items():
            row[f"param_{k}"] = v
        row["best_n_estimators"] = t.user_attrs.get("best_n_estimators")
        row["mean_n_estimators"] = t.user_attrs.get("mean_n_estimators")
        row["cv_rmse_mean"] = float(t.value)
        row["cv_rmse_std"] = float(t.user_attrs.get("cv_rmse_std", 0.0))
        row["duration_s"] = float(t.user_attrs.get("duration_s", 0.0))
        trial_rows.append(row)

    trials_df = pd.DataFrame(trial_rows).sort_values("cv_rmse_mean", ascending=True).reset_index(drop=True)
    trials_df["rank"] = np.arange(1, len(trials_df) + 1)
    trials_path = output_dir / "stage2_tuning_results.csv"
    trials_df.to_csv(trials_path, index=False)

    best_trial = study.best_trial
    best_xgb_params = dict(best_trial.params)
    best_xgb_params["n_estimators"] = int(best_trial.user_attrs["best_n_estimators"])

    # Round floating-point params cleanly for readability in ModelSpec.tuned_params
    for k in ("min_child_weight", "gamma", "subsample", "colsample_bytree", "learning_rate"):
        if k in best_xgb_params:
            best_xgb_params[k] = round(float(best_xgb_params[k]), 5)
    for k in ("reg_alpha", "reg_lambda"):
        if k in best_xgb_params:
            best_xgb_params[k] = float(f"{float(best_xgb_params[k]):.4g}")

    # Refit on full train.csv and evaluate once on val.csv
    t0 = time.perf_counter()
    final_model = build_pipeline_from_cfg(cfg, best_xgb_params)
    final_model.fit(X_train, y_train)
    refit_s = time.perf_counter() - t0

    val_pred = np.asarray(final_model.predict(X_val), dtype=float)
    val_m = compute_regression_metrics(y_val, val_pred)
    tr_pred = np.asarray(final_model.predict(X_train), dtype=float)
    tr_m = compute_regression_metrics(y_train, tr_pred)

    selected_payload = {
        "stage1_config": cfg.to_dict(),
        "stage2_best_params": best_xgb_params,
        "tuned_params": {
            "feature_set": cfg.feature_set,
            "cat_encoding": cfg.cat_encoding,
            "log_target": cfg.log_target,
            "objective": cfg.objective,
            "use_prev_not_canceled": cfg.use_prev_not_canceled,
            **best_xgb_params,
        },
        "optuna_summary": {
            "n_trials": n_trials,
            "cv_folds": cv_folds,
            "best_trial": int(best_trial.number),
            "best_cv_rmse_mean": float(best_trial.value),
            "best_cv_rmse_std": float(best_trial.user_attrs.get("cv_rmse_std", 0.0)),
        },
        "train_metrics": {k: float(v) for k, v in tr_m.items() if k != "n_rows"},
        "val_metrics": {k: float(v) for k, v in val_m.items() if k != "n_rows"},
        "refit_time_s": round(refit_s, 3),
    }
    SELECTED_CONFIG_PATH.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    print(f"\nSaved Optuna trial log -> {trials_path}")
    print(f"Saved selected config  -> {SELECTED_CONFIG_PATH}")
    print(f"Best trial #{best_trial.number}: CV RMSE = {best_trial.value:.4f} ± {best_trial.user_attrs.get('cv_rmse_std', 0.0):.4f}")
    print(f"Full-train refit -> Train RMSE = {tr_m['RMSE']:.4f} | Val RMSE = {val_m['RMSE']:.4f} | Val MAE = {val_m['MAE']:.4f} | Val R2 = {val_m['R2']:.4f}")
    print("Winning tuned_params:", json.dumps(selected_payload["tuned_params"], indent=2))
    return selected_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true", help="Run Stage 1 feature/encoding/target ablations")
    parser.add_argument("--tune", action="store_true", help="Run Stage 2 Optuna TPE study on train.csv")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of Optuna trials (default: 50)")
    parser.add_argument("--cv", type=int, default=5, help="CV folds (default: 5)")
    parser.add_argument("--early-stopping-rounds", type=int, default=40, help="Per-fold early stopping patience")
    parser.add_argument("--tol", type=float, default=NOISE_TOL, help="Relative RMSE tolerance (default: 0.005)")
    args = parser.parse_args(argv)

    if not args.ablation and not args.tune:
        args.ablation = True
        args.tune = True

    train_df, val_df = load_train_val()

    if args.ablation:
        cfg = run_stage1_ablations(train_df, val_df, cv_folds=args.cv, tol=args.tol)
    elif SELECTED_CONFIG_PATH.exists():
        saved = json.loads(SELECTED_CONFIG_PATH.read_text(encoding="utf-8"))
        cfg = XGBRegressionConfig.from_dict(saved["stage1_config"])
    else:
        cfg = XGBRegressionConfig(feature_set="tree_rich", cat_encoding="native_cat", log_target=False)

    if args.tune:
        run_stage2_optuna(
            cfg,
            train_df,
            val_df,
            n_trials=args.n_trials,
            cv_folds=args.cv,
            early_stopping_rounds=args.early_stopping_rounds,
        )


if __name__ == "__main__":
    main()
