"""Standalone Stage 1 (feature/encoding/imbalance ablations) & Stage 2 (Optuna TPE study) runner.

Strictly uses data/bayes/train.csv and data/bayes/val.csv.
test.csv is NEVER read here.

Usage (from repo root):
    python src/classification/xgboost_clf/train.py --ablation
    python src/classification/xgboost_clf/train.py --tune --n-trials 50
    python src/classification/xgboost_clf/train.py --ablation --tune --n-trials 50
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classification.xgboost_clf.features import (  # noqa: E402
    TARGET,
    XGBClassificationConfig,
    assert_no_leakage,
    engineer_xgb_clf_features,
)
from src.classification.xgboost_clf.preprocessing import build_xgb_clf_preprocessor  # noqa: E402
from src.config import SEED, split_dir  # noqa: E402
from src.evaluation.metrics import compute_classification_metrics, sweep_thresholds  # noqa: E402

OUTPUT_DIR = ROOT / "outputs" / "classification" / "xgboost_clf"
SELECTED_CONFIG_PATH = OUTPUT_DIR / "selected_config.json"

NOISE_TOL = 0.005  # 0.5% relative Val F1 threshold for extra raw columns / parsimony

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
    "scale_pos_weight": 1.0,
}

# Strict out-of-the-box untuned XGBoost baseline defaults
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
    "scale_pos_weight": 1.0,
}

FINE_THRESHOLDS = np.round(np.arange(0.20, 0.805, 0.01), 2)


def load_train_val() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load official classification train and validation splits (never test.csv)."""
    sdir = split_dir("classification")
    train_df = pd.read_csv(sdir / "train.csv")
    val_df = pd.read_csv(sdir / "val.csv")
    return train_df, val_df


def _best_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray, grid: np.ndarray = FINE_THRESHOLDS) -> tuple[float, float]:
    """Return (best_threshold, best_f1) on a probability vector."""
    yt = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_proba, dtype=float)
    best_thr = 0.50
    best_f1 = -1.0
    for thr in grid:
        f1 = float(f1_score(yt, (prob >= thr).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, best_f1


def _build_xgb_estimator(
    cfg: XGBClassificationConfig,
    xgb_params: dict[str, Any],
    calibrate_method: str | None = None,
) -> Any:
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
        "scale_pos_weight": float(xgb_params.get("scale_pos_weight", 1.0)),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "enable_categorical": enable_cat,
        "random_state": SEED,
        "n_jobs": -1,
    }
    if enable_cat:
        est_kwargs["max_cat_to_onehot"] = int(xgb_params.get("max_cat_to_onehot", 4))
        est_kwargs["max_cat_threshold"] = int(xgb_params.get("max_cat_threshold", 32))
    base = XGBClassifier(**est_kwargs)
    if calibrate_method in ("sigmoid", "isotonic"):
        return CalibratedClassifierCV(estimator=base, method=calibrate_method, cv=5)
    return base


def build_pipeline_from_cfg(
    cfg: XGBClassificationConfig,
    xgb_params: dict[str, Any],
    calibrate_method: str | None = None,
) -> Pipeline:
    return Pipeline(
        [
            ("engineer", FunctionTransformer(engineer_xgb_clf_features, validate=False)),
            ("preprocess", build_xgb_clf_preprocessor(cfg, feature_space="original")),
            ("classifier", _build_xgb_estimator(cfg, xgb_params, calibrate_method=calibrate_method)),
        ]
    )


def _eval_config(
    cfg: XGBClassificationConfig,
    xgb_params: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cv_folds: int = 5,
) -> dict[str, Any]:
    X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET].astype(int)
    X_val, y_val = val_df.drop(columns=[TARGET]), val_df[TARGET].astype(int)

    # 5-fold StratifiedKFold OOF probabilities on train.csv
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    oof_proba = np.zeros(len(y_train), dtype=float)
    fold_f1_050: list[float] = []
    for tr_idx, va_idx in skf.split(X_train, y_train):
        m = build_pipeline_from_cfg(cfg, xgb_params)
        m.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
        p = np.asarray(m.predict_proba(X_train.iloc[va_idx])[:, 1], dtype=float)
        oof_proba[va_idx] = p
        fold_f1_050.append(float(f1_score(y_train.iloc[va_idx], (p >= 0.50).astype(int), zero_division=0)))

    oof_thr, oof_f1 = _best_f1_threshold(y_train.to_numpy(), oof_proba)

    # Full train -> val fit
    t0 = time.perf_counter()
    model = build_pipeline_from_cfg(cfg, xgb_params)
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0

    prep = model.named_steps["preprocess"]
    feat_names = [str(f) for f in prep.get_feature_names_out()]
    assert_no_leakage(feat_names)

    val_proba = np.asarray(model.predict_proba(X_val)[:, 1], dtype=float)
    m_050 = compute_classification_metrics(y_val, (val_proba >= 0.50).astype(int), y_proba=val_proba, threshold=0.50)

    best_thr, best_val_f1 = _best_f1_threshold(y_val.to_numpy(), val_proba)
    m_swept = compute_classification_metrics(y_val, (val_proba >= best_thr).astype(int), y_proba=val_proba, threshold=best_thr)

    return {
        "cv_F1_050_mean": float(np.mean(fold_f1_050)),
        "cv_F1_050_std": float(np.std(fold_f1_050)),
        "oof_F1_swept": float(oof_f1),
        "oof_best_thr": float(oof_thr),
        "val_F1_050": float(m_050["F1"]),
        "val_F1_swept": float(best_val_f1),
        "val_best_thr": float(best_thr),
        "val_Precision": float(m_swept["Precision"]),
        "val_Recall": float(m_swept["Recall"]),
        "val_ROC_AUC": float(m_swept["ROC_AUC"]),
        "val_PR_AUC": float(m_swept["PR_AUC"]),
        "val_Brier": float(m_swept["Brier"]),
        "n_features": int(len(feat_names)),
        "fit_time_s": round(fit_s, 3),
    }


def _pick_parsimonious_max(rows: list[dict[str, Any]], key: str = "val_F1_swept", tol: float = NOISE_TOL) -> int:
    """Choose the earliest (simplest) candidate within `tol` relative F1 of the best."""
    best_val = max(r[key] for r in rows)
    cutoff = best_val * (1.0 - tol)
    return next(i for i, r in enumerate(rows) if r[key] >= cutoff)


def run_stage1_ablations(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cv_folds: int = 5,
    tol: float = NOISE_TOL,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[XGBClassificationConfig, float]:
    """Run controlled Stage 1 ablations on feature sets, extra columns, encoding, and weighting."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    neg_pos = float((train_df[TARGET] == 0).sum() / max(int((train_df[TARGET] == 1).sum()), 1))

    # 0. Honest untuned baseline reference (exact 13 CLF_FEATURES, OHE, default XGB, thr=0.50)
    print("\n=== Step 0: Untuned Baseline Reference (13 CLF_FEATURES, OHE, default XGB, thr=0.50) ===")
    base_cfg_ref = XGBClassificationConfig(feature_set="gnb_exact", cat_encoding="ohe")
    base_m = _eval_config(base_cfg_ref, BASELINE_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
    all_rows.append(
        {
            "stage": "0_baseline_default",
            "candidate": "baseline_default_xgb_13",
            "scale_pos_weight": 1.0,
            **base_cfg_ref.to_dict(),
            **base_m,
            "selected": False,
        }
    )
    print(
        f"  [baseline default] val_F1@0.50={base_m['val_F1_050']:.4f} | val_F1_swept={base_m['val_F1_swept']:.4f} "
        f"(thr={base_m['val_best_thr']:.2f}) | ROC_AUC={base_m['val_ROC_AUC']:.4f} | PR_AUC={base_m['val_PR_AUC']:.4f} | Brier={base_m['val_Brier']:.4f}"
    )

    # 1A. Core 13-feature representation: gnb_exact vs tree_rich_13
    print("\n=== Stage 1A: Core 13-Feature Representation (gnb_exact vs tree_rich_13) ===")
    fs_candidates = [
        ("gnb_exact", XGBClassificationConfig(feature_set="gnb_exact", cat_encoding="ohe")),
        ("tree_rich_13", XGBClassificationConfig(feature_set="tree_rich", cat_encoding="ohe")),
    ]
    fs_rows: list[dict[str, Any]] = []
    for label, cand_cfg in fs_candidates:
        m = _eval_config(cand_cfg, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
        row = {"stage": "1A_feature_set", "candidate": label, "scale_pos_weight": 1.0, **cand_cfg.to_dict(), **m}
        fs_rows.append(row)
        print(
            f"  [{label:26s}] val_F1@0.50={m['val_F1_050']:.4f} | val_F1_swept={m['val_F1_swept']:.4f} "
            f"(thr={m['val_best_thr']:.2f}) | ROC_AUC={m['val_ROC_AUC']:.4f} | PR_AUC={m['val_PR_AUC']:.4f} | Brier={m['val_Brier']:.4f} | feats={m['n_features']}"
        )
    win_fs = _pick_parsimonious_max(fs_rows, key="val_F1_swept", tol=tol)
    for i, r in enumerate(fs_rows):
        r["selected"] = i == win_fs
    all_rows.extend(fs_rows)
    cfg = fs_candidates[win_fs][1]
    cur_best_f1 = fs_rows[win_fs]["val_F1_swept"]
    print(f"  -> Selected core 13-col feature_set: {cfg.feature_set} (val_F1_swept={cur_best_f1:.4f})")

    # 1A-ext: Optional legitimate pre-booking columns (>0.5% relative Val F1 adoption rule)
    print("\n=== Stage 1A-ext: Optional Pre-Booking Column Ablations (>0.5% relative Val F1 rule) ===")
    # 1) Test Agent
    cand_agent = replace(cfg, include_agent=True)
    m_agent = _eval_config(cand_agent, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
    rel_agent = (m_agent["val_F1_swept"] - cur_best_f1) / max(cur_best_f1, 1e-9)
    adopt_agent = rel_agent > tol
    all_rows.append(
        {
            "stage": "1A_ext_agent",
            "candidate": f"{cfg.feature_set}+Agent",
            "scale_pos_weight": 1.0,
            **cand_agent.to_dict(),
            **m_agent,
            "selected": adopt_agent,
        }
    )
    print(
        f"  [+Agent                    ] val_F1_swept={m_agent['val_F1_swept']:.4f} "
        f"(rel_gain={rel_agent * 100:+.3f}% vs {cur_best_f1:.4f}) | ROC_AUC={m_agent['val_ROC_AUC']:.4f} | Brier={m_agent['val_Brier']:.4f} "
        f"-> {'ADOPT' if adopt_agent else 'REJECT'}"
    )
    if adopt_agent:
        cfg = cand_agent
        cur_best_f1 = m_agent["val_F1_swept"]

    # 2) Test DistributionChannel
    cand_chan = replace(cfg, include_channel=True)
    m_chan = _eval_config(cand_chan, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
    rel_chan = (m_chan["val_F1_swept"] - cur_best_f1) / max(cur_best_f1, 1e-9)
    adopt_chan = rel_chan > tol
    all_rows.append(
        {
            "stage": "1A_ext_channel",
            "candidate": f"{cfg.feature_set}+DistributionChannel",
            "scale_pos_weight": 1.0,
            **cand_chan.to_dict(),
            **m_chan,
            "selected": adopt_chan,
        }
    )
    print(
        f"  [+DistributionChannel      ] val_F1_swept={m_chan['val_F1_swept']:.4f} "
        f"(rel_gain={rel_chan * 100:+.3f}% vs {cur_best_f1:.4f}) | ROC_AUC={m_chan['val_ROC_AUC']:.4f} | Brier={m_chan['val_Brier']:.4f} "
        f"-> {'ADOPT' if adopt_chan else 'REJECT'}"
    )
    if adopt_chan:
        cfg = cand_chan
        cur_best_f1 = m_chan["val_F1_swept"]

    # 3) Test ArrivalDateDayOfMonth
    cand_day = replace(cfg, include_day_of_month=True)
    m_day = _eval_config(cand_day, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
    rel_day = (m_day["val_F1_swept"] - cur_best_f1) / max(cur_best_f1, 1e-9)
    adopt_day = rel_day > tol
    all_rows.append(
        {
            "stage": "1A_ext_day_of_month",
            "candidate": f"{cfg.feature_set}+ArrivalDateDayOfMonth",
            "scale_pos_weight": 1.0,
            **cand_day.to_dict(),
            **m_day,
            "selected": adopt_day,
        }
    )
    print(
        f"  [+ArrivalDateDayOfMonth    ] val_F1_swept={m_day['val_F1_swept']:.4f} "
        f"(rel_gain={rel_day * 100:+.3f}% vs {cur_best_f1:.4f}) | ROC_AUC={m_day['val_ROC_AUC']:.4f} | Brier={m_day['val_Brier']:.4f} "
        f"-> {'ADOPT' if adopt_day else 'REJECT'}"
    )
    if adopt_day:
        cfg = cand_day
        cur_best_f1 = m_day["val_F1_swept"]

    # 4) If neither channel nor day passed individually, check combined channel+day once
    if not cfg.include_channel and not cfg.include_day_of_month:
        cand_both = replace(cfg, include_channel=True, include_day_of_month=True)
        m_both = _eval_config(cand_both, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
        rel_both = (m_both["val_F1_swept"] - cur_best_f1) / max(cur_best_f1, 1e-9)
        adopt_both = rel_both > tol
        all_rows.append(
            {
                "stage": "1A_ext_channel_day",
                "candidate": f"{cfg.feature_set}+Channel+DayOfMonth",
                "scale_pos_weight": 1.0,
                **cand_both.to_dict(),
                **m_both,
                "selected": adopt_both,
            }
        )
        print(
            f"  [+Channel+DayOfMonth       ] val_F1_swept={m_both['val_F1_swept']:.4f} "
            f"(rel_gain={rel_both * 100:+.3f}% vs {cur_best_f1:.4f}) | ROC_AUC={m_both['val_ROC_AUC']:.4f} | Brier={m_both['val_Brier']:.4f} "
            f"-> {'ADOPT' if adopt_both else 'REJECT'}"
        )
        if adopt_both:
            cfg = cand_both
            cur_best_f1 = m_both["val_F1_swept"]

    # 1B: Categorical encoding comparison
    print("\n=== Stage 1B: Categorical Encoding Ablation ===")
    enc_candidates = [
        ("ohe", replace(cfg, cat_encoding="ohe")),
        ("native_cat", replace(cfg, cat_encoding="native_cat")),
        ("target_ohe", replace(cfg, cat_encoding="target_ohe")),
    ]
    enc_rows: list[dict[str, Any]] = []
    for label, cand_cfg in enc_candidates:
        m = _eval_config(cand_cfg, STAGE1_FIXED_XGB_PARAMS, train_df, val_df, cv_folds=cv_folds)
        row = {"stage": "1B_cat_encoding", "candidate": label, "scale_pos_weight": 1.0, **cand_cfg.to_dict(), **m}
        enc_rows.append(row)
        print(
            f"  [{label:26s}] val_F1@0.50={m['val_F1_050']:.4f} | val_F1_swept={m['val_F1_swept']:.4f} "
            f"(thr={m['val_best_thr']:.2f}) | ROC_AUC={m['val_ROC_AUC']:.4f} | PR_AUC={m['val_PR_AUC']:.4f} | Brier={m['val_Brier']:.4f} | feats={m['n_features']}"
        )
    # Pick highest Val F1 (swept); within 0.5% relative F1 prefer better Brier / simpler encoding
    best_enc_f1 = max(r["val_F1_swept"] for r in enc_rows)
    near_best = [i for i, r in enumerate(enc_rows) if r["val_F1_swept"] >= best_enc_f1 * (1.0 - tol)]
    if len(near_best) == 1:
        win_enc = near_best[0]
    else:
        win_enc = min(near_best, key=lambda i: (round(enc_rows[i]["val_Brier"], 3), i))
    for i, r in enumerate(enc_rows):
        r["selected"] = i == win_enc
    all_rows.extend(enc_rows)
    cfg = enc_candidates[win_enc][1]
    print(f"  -> Selected cat_encoding: {cfg.cat_encoding}")

    # 1C: Imbalance weighting comparison (scale_pos_weight = 1.0 vs balanced neg/pos)
    print(f"\n=== Stage 1C: Class Imbalance Weighting Ablation (1.0 vs balanced {neg_pos:.2f}) ===")
    spw_candidates = [
        ("unweighted_1.0", 1.0),
        (f"balanced_{neg_pos:.2f}", round(neg_pos, 4)),
    ]
    spw_rows: list[dict[str, Any]] = []
    for label, spw in spw_candidates:
        params_spw = {**STAGE1_FIXED_XGB_PARAMS, "scale_pos_weight": spw}
        m = _eval_config(cfg, params_spw, train_df, val_df, cv_folds=cv_folds)
        row = {"stage": "1C_imbalance_weight", "candidate": label, "scale_pos_weight": spw, **cfg.to_dict(), **m}
        spw_rows.append(row)
        print(
            f"  [{label:26s}] val_F1@0.50={m['val_F1_050']:.4f} | val_F1_swept={m['val_F1_swept']:.4f} "
            f"(thr={m['val_best_thr']:.2f}) | ROC_AUC={m['val_ROC_AUC']:.4f} | PR_AUC={m['val_PR_AUC']:.4f} | Brier={m['val_Brier']:.4f}"
        )
    # Prefer unweighted (1.0) unless balanced improves Val F1_swept by > 0.5% relative
    f1_unw = spw_rows[0]["val_F1_swept"]
    f1_bal = spw_rows[1]["val_F1_swept"]
    rel_spw = (f1_bal - f1_unw) / max(f1_unw, 1e-9)
    win_spw = 1 if rel_spw > tol else 0
    for i, r in enumerate(spw_rows):
        r["selected"] = i == win_spw
    all_rows.extend(spw_rows)
    selected_spw = spw_candidates[win_spw][1]
    print(
        f"  -> Selected scale_pos_weight: {selected_spw} "
        f"(balanced rel_gain={rel_spw * 100:+.3f}%, Brier {spw_rows[0]['val_Brier']:.4f} vs {spw_rows[1]['val_Brier']:.4f})"
    )

    df_out = pd.DataFrame(all_rows)
    out_csv = output_dir / "stage1_ablation_results.csv"
    df_out.to_csv(out_csv, index=False)
    stage1_meta = {
        "stage1_config": cfg.to_dict(),
        "stage1_scale_pos_weight": selected_spw,
    }
    (output_dir / "stage1_selected.json").write_text(json.dumps(stage1_meta, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 1 ablation table -> {out_csv}", flush=True)
    print(f"Selected Stage 1 config: {cfg.to_dict()} | scale_pos_weight={selected_spw}", flush=True)
    return cfg, selected_spw


def run_stage2_optuna(
    cfg: XGBClassificationConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    selected_spw: float = 1.0,
    n_trials: int = 50,
    cv_folds: int = 5,
    early_stopping_rounds: int = 50,
    max_estimators: int = 2500,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Run Stage 2 Optuna TPE study maximizing 5-fold OOF threshold-tuned F1 on train.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET].astype(int)
    X_val, y_val = val_df.drop(columns=[TARGET]), val_df[TARGET].astype(int)
    y_train_np = y_train.to_numpy(dtype=int)
    y_val_np = y_val.to_numpy(dtype=int)

    tune_spw = selected_spw > 1.05
    enable_cat = cfg.cat_encoding == "native_cat"

    print(
        f"\n=== Stage 2: Optuna Bayesian TPE Study ({n_trials} trials, {cv_folds}-fold StratifiedKFold, "
        f"early_stopping={early_stopping_rounds}, tune_spw={tune_spw}) ==="
    )

    # Pre-compute per-fold preprocessed matrices once (zero leakage: each preprocessor fit ONLY on fold train!)
    eng_train = engineer_xgb_clf_features(X_train)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    prepared_folds: list[tuple[np.ndarray, Any, np.ndarray, Any, np.ndarray]] = []
    for tr_idx, va_idx in skf.split(eng_train, y_train_np):
        prep = build_xgb_clf_preprocessor(cfg, feature_space="original")
        X_tr_t = prep.fit_transform(eng_train.iloc[tr_idx], y_train_np[tr_idx])
        X_va_t = prep.transform(eng_train.iloc[va_idx])
        assert_no_leakage([str(f) for f in prep.get_feature_names_out()])
        prepared_folds.append((va_idx, X_tr_t, y_train_np[tr_idx], X_va_t, y_train_np[va_idx]))

    def objective(trial: optuna.Trial) -> float:
        t0 = time.perf_counter()
        params: dict[str, Any] = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.20, log=True),
        }
        if tune_spw:
            params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1.0, 2.5)
        else:
            params["scale_pos_weight"] = 1.0

        if enable_cat:
            params["max_cat_to_onehot"] = trial.suggest_categorical("max_cat_to_onehot", [4, 8])
            params["max_cat_threshold"] = trial.suggest_int("max_cat_threshold", 8, 64, step=8)

        oof_proba = np.zeros(len(y_train_np), dtype=float)
        seen_mask = np.zeros(len(y_train_np), dtype=bool)
        fold_f1_050: list[float] = []
        fold_best_iters: list[int] = []

        for fold_idx, (va_idx, X_tr_t, y_tr_f, X_va_t, y_va_f) in enumerate(prepared_folds):
            est = XGBClassifier(
                n_estimators=max_estimators,
                early_stopping_rounds=early_stopping_rounds,
                eval_metric="logloss",
                objective="binary:logistic",
                tree_method="hist",
                enable_categorical=enable_cat,
                random_state=SEED,
                n_jobs=-1,
                **params,
            )
            est.fit(X_tr_t, y_tr_f, eval_set=[(X_va_t, y_va_f)], verbose=False)
            p = np.asarray(est.predict_proba(X_va_t)[:, 1], dtype=float)
            oof_proba[va_idx] = p
            seen_mask[va_idx] = True
            fold_f1_050.append(float(f1_score(y_va_f, (p >= 0.50).astype(int), zero_division=0)))
            best_it = int(getattr(est, "best_iteration", max_estimators - 1)) + 1
            fold_best_iters.append(best_it)

            # Report running OOF swept F1 on seen folds (identical metric scale as final return)
            _, running_f1 = _best_f1_threshold(y_train_np[seen_mask], oof_proba[seen_mask])
            trial.report(running_f1, step=fold_idx)
            if trial.should_prune():
                trial.set_user_attr("duration_s", round(time.perf_counter() - t0, 3))
                raise optuna.TrialPruned()

        oof_thr, oof_f1 = _best_f1_threshold(y_train_np, oof_proba)
        cv_roc_auc = float(roc_auc_score(y_train_np, oof_proba))
        cv_pr_auc = float(average_precision_score(y_train_np, oof_proba))
        cv_brier = float(brier_score_loss(y_train_np, np.clip(oof_proba, 0.0, 1.0)))
        med_iters = int(round(float(np.median(fold_best_iters))))
        mean_iters = int(round(float(np.mean(fold_best_iters))))

        trial.set_user_attr("oof_best_threshold", oof_thr)
        trial.set_user_attr("cv_f1_050_mean", float(np.mean(fold_f1_050)))
        trial.set_user_attr("cv_f1_050_std", float(np.std(fold_f1_050)))
        trial.set_user_attr("cv_roc_auc", cv_roc_auc)
        trial.set_user_attr("cv_pr_auc", cv_pr_auc)
        trial.set_user_attr("cv_brier", cv_brier)
        trial.set_user_attr("best_n_estimators", med_iters)
        trial.set_user_attr("mean_n_estimators", mean_iters)
        trial.set_user_attr("duration_s", round(time.perf_counter() - t0, 3))

        completed_vals = [t.value for t in trial.study.trials if t.value is not None]
        best_so_far = max([oof_f1, *completed_vals])
        print(
            f"  Trial {trial.number + 1:3d}/{n_trials}: oof_F1={oof_f1:.4f} (thr={oof_thr:.2f}) | "
            f"ROC_AUC={cv_roc_auc:.4f} | Brier={cv_brier:.4f} | n_est={med_iters:4d} | "
            f"depth={params['max_depth']} lr={params['learning_rate']:.3f} ({time.perf_counter() - t0:.1f}s, best={best_so_far:.4f})",
            flush=True,
        )
        return oof_f1

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # Export all completed trials to CSV
    trial_rows: list[dict[str, Any]] = []
    for t in study.trials:
        if t.value is None:
            continue
        row: dict[str, Any] = {"trial": t.number}
        for k, v in t.params.items():
            row[f"param_{k}"] = v
        row["best_n_estimators"] = t.user_attrs.get("best_n_estimators")
        row["mean_n_estimators"] = t.user_attrs.get("mean_n_estimators")
        row["oof_f1"] = float(t.value)
        row["oof_best_threshold"] = float(t.user_attrs.get("oof_best_threshold", 0.50))
        row["cv_f1_050_mean"] = float(t.user_attrs.get("cv_f1_050_mean", 0.0))
        row["cv_f1_050_std"] = float(t.user_attrs.get("cv_f1_050_std", 0.0))
        row["cv_roc_auc"] = float(t.user_attrs.get("cv_roc_auc", 0.0))
        row["cv_pr_auc"] = float(t.user_attrs.get("cv_pr_auc", 0.0))
        row["cv_brier"] = float(t.user_attrs.get("cv_brier", 0.0))
        row["duration_s"] = float(t.user_attrs.get("duration_s", 0.0))
        trial_rows.append(row)

    trials_df = pd.DataFrame(trial_rows).sort_values("oof_f1", ascending=False).reset_index(drop=True)
    trials_df["rank"] = np.arange(1, len(trials_df) + 1)
    trials_path = output_dir / "stage2_tuning_results.csv"
    trials_df.to_csv(trials_path, index=False)

    best_trial = study.best_trial
    best_xgb_params = dict(best_trial.params)
    best_xgb_params["n_estimators"] = int(best_trial.user_attrs["best_n_estimators"])
    if "scale_pos_weight" not in best_xgb_params:
        best_xgb_params["scale_pos_weight"] = 1.0

    # Round floating-point params cleanly for readability in ModelSpec.tuned_params
    for k in ("min_child_weight", "gamma", "subsample", "colsample_bytree", "learning_rate", "scale_pos_weight"):
        if k in best_xgb_params:
            best_xgb_params[k] = round(float(best_xgb_params[k]), 5)
    for k in ("reg_alpha", "reg_lambda"):
        if k in best_xgb_params:
            best_xgb_params[k] = float(f"{float(best_xgb_params[k]):.4g}")

    # Post-tuning calibration & threshold check on val.csv (never test.csv!)
    print("\n=== Post-Tuning Calibration & Threshold Check on val.csv ===")
    cal_results: list[dict[str, Any]] = []
    cal_models: dict[str, tuple[Pipeline, dict[str, Any]]] = {}
    for cal_label, cal_method in [("uncalibrated", None), ("sigmoid", "sigmoid"), ("isotonic", "isotonic")]:
        t0 = time.perf_counter()
        pipe = build_pipeline_from_cfg(cfg, best_xgb_params, calibrate_method=cal_method)
        pipe.fit(X_train, y_train)
        refit_s = time.perf_counter() - t0

        val_proba = np.asarray(pipe.predict_proba(X_val)[:, 1], dtype=float)
        fine_thr, fine_f1 = _best_f1_threshold(y_val_np, val_proba, FINE_THRESHOLDS)
        svc_sweep = sweep_thresholds(y_val_np, val_proba)
        svc_best = svc_sweep.sort_values("F1", ascending=False).iloc[0]
        svc_thr = float(svc_best["threshold"])

        m_fine = compute_classification_metrics(y_val_np, (val_proba >= fine_thr).astype(int), y_proba=val_proba, threshold=fine_thr)
        m_svc = compute_classification_metrics(y_val_np, (val_proba >= svc_thr).astype(int), y_proba=val_proba, threshold=svc_thr)
        m_050 = compute_classification_metrics(y_val_np, (val_proba >= 0.50).astype(int), y_proba=val_proba, threshold=0.50)

        rec = {
            "calibration": cal_label,
            "val_F1_050": float(m_050["F1"]),
            "val_F1_fine": float(fine_f1),
            "val_thr_fine": float(fine_thr),
            "val_F1_grid05": float(m_svc["F1"]),
            "val_thr_grid05": float(svc_thr),
            "val_Precision": float(m_fine["Precision"]),
            "val_Recall": float(m_fine["Recall"]),
            "val_ROC_AUC": float(m_fine["ROC_AUC"]),
            "val_PR_AUC": float(m_fine["PR_AUC"]),
            "val_Brier": float(m_fine["Brier"]),
            "refit_time_s": round(refit_s, 3),
        }
        cal_results.append(rec)
        cal_models[cal_label] = (pipe, m_fine)
        print(
            f"  [{cal_label:12s}] val_F1@0.50={rec['val_F1_050']:.4f} | val_F1_fine={rec['val_F1_fine']:.4f} "
            f"(thr={rec['val_thr_fine']:.2f}) | val_F1_grid05={rec['val_F1_grid05']:.4f} (thr={rec['val_thr_grid05']:.2f}) | "
            f"ROC_AUC={rec['val_ROC_AUC']:.4f} | PR_AUC={rec['val_PR_AUC']:.4f} | Brier={rec['val_Brier']:.4f} ({refit_s:.1f}s)"
        )

    # Select calibration only if it improves Val F1 (fine) meaningfully (>0.001) or ties F1 within 0.001 and improves Brier by >0.003
    uncal = cal_results[0]
    chosen_cal = uncal
    for cand in cal_results[1:]:
        f1_diff = cand["val_F1_fine"] - chosen_cal["val_F1_fine"]
        brier_gain = chosen_cal["val_Brier"] - cand["val_Brier"]
        if f1_diff > 0.001 or (f1_diff >= -0.001 and brier_gain > 0.003):
            chosen_cal = cand

    chosen_cal_name = str(chosen_cal["calibration"])
    use_calibrate = chosen_cal_name != "uncalibrated"
    chosen_pipe, val_m = cal_models[chosen_cal_name]

    tr_proba = np.asarray(chosen_pipe.predict_proba(X_train)[:, 1], dtype=float)
    tr_m = compute_classification_metrics(
        y_train_np,
        (tr_proba >= chosen_cal["val_thr_fine"]).astype(int),
        y_proba=tr_proba,
        threshold=chosen_cal["val_thr_fine"],
    )

    tuned_params = {
        "feature_set": cfg.feature_set,
        "cat_encoding": cfg.cat_encoding,
        "include_agent": cfg.include_agent,
        "include_channel": cfg.include_channel,
        "include_day_of_month": cfg.include_day_of_month,
        "calibrate": use_calibrate,
        "calibrate_method": chosen_cal_name if use_calibrate else "sigmoid",
        "threshold": round(float(chosen_cal["val_thr_fine"]), 2),
        **best_xgb_params,
    }

    selected_payload = {
        "stage1_config": cfg.to_dict(),
        "stage1_scale_pos_weight": selected_spw,
        "stage2_best_params": best_xgb_params,
        "calibration_comparison": cal_results,
        "selected_calibration": chosen_cal_name,
        "tuned_params": tuned_params,
        "optuna_summary": {
            "n_trials": n_trials,
            "cv_folds": cv_folds,
            "best_trial": int(best_trial.number),
            "best_oof_f1": float(best_trial.value),
            "oof_best_threshold": float(best_trial.user_attrs.get("oof_best_threshold", 0.50)),
            "best_cv_roc_auc": float(best_trial.user_attrs.get("cv_roc_auc", 0.0)),
            "best_cv_pr_auc": float(best_trial.user_attrs.get("cv_pr_auc", 0.0)),
            "best_cv_brier": float(best_trial.user_attrs.get("cv_brier", 0.0)),
        },
        "train_metrics": {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in tr_m.items() if k != "n_rows"},
        "val_metrics": {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in val_m.items() if k != "n_rows"},
        "refit_time_s": chosen_cal["refit_time_s"],
    }
    SELECTED_CONFIG_PATH.write_text(json.dumps(selected_payload, indent=2), encoding="utf-8")

    print(f"\nSaved Optuna trial log -> {trials_path}")
    print(f"Saved selected config  -> {SELECTED_CONFIG_PATH}")
    print(f"Selected calibration   -> {chosen_cal_name}")
    print(
        f"Best trial #{best_trial.number}: OOF F1 = {best_trial.value:.4f} (thr={best_trial.user_attrs.get('oof_best_threshold'):.2f}) | "
        f"CV ROC-AUC = {best_trial.user_attrs.get('cv_roc_auc'):.4f}"
    )
    print(
        f"Full-train refit -> Val F1 = {val_m['F1']:.4f} (thr={val_m['threshold']:.2f}) | "
        f"ROC-AUC = {val_m['ROC_AUC']:.4f} | PR-AUC = {val_m['PR_AUC']:.4f} | Brier = {val_m['Brier']:.4f}"
    )
    print("Winning tuned_params:", json.dumps(tuned_params, indent=2))
    return selected_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true", help="Run Stage 1 feature/encoding/imbalance ablations")
    parser.add_argument("--tune", action="store_true", help="Run Stage 2 Optuna TPE study on train.csv")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of Optuna trials (default: 50)")
    parser.add_argument("--cv", type=int, default=5, help="StratifiedKFold CV folds (default: 5)")
    parser.add_argument("--early-stopping-rounds", type=int, default=50, help="Per-fold early stopping patience")
    parser.add_argument("--tol", type=float, default=NOISE_TOL, help="Relative Val F1 tolerance (default: 0.005)")
    args = parser.parse_args(argv)

    if not args.ablation and not args.tune:
        args.ablation = True
        args.tune = True

    train_df, val_df = load_train_val()
    selected_spw = 1.0

    if args.ablation:
        cfg, selected_spw = run_stage1_ablations(train_df, val_df, cv_folds=args.cv, tol=args.tol)
    elif (OUTPUT_DIR / "stage1_selected.json").exists():
        saved = json.loads((OUTPUT_DIR / "stage1_selected.json").read_text(encoding="utf-8"))
        cfg = XGBClassificationConfig.from_dict(saved["stage1_config"])
        selected_spw = float(saved.get("stage1_scale_pos_weight", 1.0))
    elif SELECTED_CONFIG_PATH.exists():
        saved = json.loads(SELECTED_CONFIG_PATH.read_text(encoding="utf-8"))
        cfg = XGBClassificationConfig.from_dict(saved["stage1_config"])
        selected_spw = float(saved.get("stage1_scale_pos_weight", 1.0))
    else:
        cfg = XGBClassificationConfig(feature_set="tree_rich", cat_encoding="ohe")

    if args.tune:
        run_stage2_optuna(
            cfg,
            train_df,
            val_df,
            selected_spw=selected_spw,
            n_trials=args.n_trials,
            cv_folds=args.cv,
            early_stopping_rounds=args.early_stopping_rounds,
        )


if __name__ == "__main__":
    main()
