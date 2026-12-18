"""Standalone Agglomerative Hierarchical Clustering experiments on City Hotel (H2).

Runs:
    1. Baseline comparison (k=3, ward, euclidean) with and without 90% variance PCA.
    2. Full valid (linkage x metric x k) hyperparameter sweep using internal clustering metrics.
    3. Subsample stability check across multiple random seeds (documents robustness under O(n^2) sampling).
    4. Dendrogram figure, 2D PCA cluster scatter, cluster profile table, and post-hoc cancellation check.

Usage:
    python -m src.clustering.agglomerative.experiments
    python -m src.clustering.agglomerative.experiments --max-rows 6000 --pca 0.90
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.clustering.agglomerative.pipeline import (
    build_agglomerative_pipeline,
    scipy_linkage_params,
    validate_agglomerative_params,
)
from src.clustering.k_means.features import FEATURE_SET
from src.clustering.k_means.learn import cluster_profile, posthoc_cancel_rate
from src.clustering.models import describe_cluster_personas, engineer_cluster_features
from src.config import ROOT, SEED, cleaning_flags, get_config
from src.data.data_cleaning import clean_data
from src.data.loader import load_h2

FIG_DIR = ROOT / "outputs" / "clustering" / "figures"
TABLE_DIR = ROOT / "outputs" / "clustering" / "tables"

DEFAULT_K_VALUES: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
DEFAULT_LINKAGE_METRIC_PAIRS: tuple[tuple[str, str], ...] = (
    ("ward", "euclidean"),
    ("complete", "euclidean"),
    ("complete", "manhattan"),
    ("complete", "cosine"),
    ("average", "euclidean"),
    ("average", "manhattan"),
    ("average", "cosine"),
)


def subsample_frame(df: pd.DataFrame, max_rows: int, seed: int = SEED) -> pd.DataFrame:
    """Deterministic uniform subsample for O(n^2) hierarchical distance matrices."""
    if len(df) <= max_rows:
        return df.copy()
    idx = np.random.default_rng(seed).choice(len(df), size=max_rows, replace=False)
    return df.iloc[np.sort(idx)].copy()


def evaluate_labels(X_trans: np.ndarray, labels: np.ndarray, train_secs: float) -> dict[str, Any]:
    """Compute unsupervised internal cluster validity metrics + cluster balance stats."""
    unique = np.unique(labels)
    sizes = np.bincount(labels)
    n_clusters = len(unique)
    sil = float(silhouette_score(X_trans, labels)) if n_clusters >= 2 else float("nan")
    db = float(davies_bouldin_score(X_trans, labels)) if n_clusters >= 2 else float("nan")
    ch = float(calinski_harabasz_score(X_trans, labels)) if n_clusters >= 2 else float("nan")
    return {
        "n_clusters": int(n_clusters),
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
        "min_cluster_pct": round(float(sizes.min() / len(labels)), 4),
        "max_cluster_pct": round(float(sizes.max() / len(labels)), 4),
        "cluster_sizes": sizes.tolist(),
        "train_time_sec": round(train_secs, 3),
    }


def plot_dendrogram(
    X_trans: np.ndarray,
    path: Path,
    linkage_name: str = "ward",
    metric_name: str = "euclidean",
    max_points: int = 2000,
    truncate_p: int = 30,
) -> None:
    """Plot a truncated hierarchical dendrogram on a deterministic sample."""
    method, scipy_metric = scipy_linkage_params(linkage_name, metric_name)
    sub = (
        X_trans
        if len(X_trans) <= max_points
        else X_trans[np.random.default_rng(SEED).choice(len(X_trans), size=max_points, replace=False)]
    )
    Z = scipy_linkage(sub, method=method, metric=scipy_metric)
    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(Z, truncate_mode="lastp", p=truncate_p, leaf_rotation=90.0, leaf_font_size=8.0, ax=ax)
    ax.set_title(f"Agglomerative Dendrogram ({method} / {metric_name}, last {truncate_p} merges)")
    ax.set_xlabel("Merged Cluster Size (in parentheses) or Sample Index")
    ax.set_ylabel("Linkage Distance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca_2d(X_trans: np.ndarray, labels: np.ndarray, path: Path, title: str) -> list[float]:
    """2D PCA scatter for visual inspection only (does not alter cluster assignments)."""
    pca2 = PCA(n_components=2, random_state=SEED)
    coords = pca2.fit_transform(X_trans)
    ev = pca2.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=labels, s=8, alpha=0.55, cmap="tab10")
    ax.legend(*sc.legend_elements(), title="Cluster", loc="best")
    ax.set_xlabel(f"PC1 ({ev[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1%} var)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [float(x) for x in ev]


def run_grid_experiments(
    df_sample: pd.DataFrame,
    feature_space: str = "pca",
    pca_components: float | None = 0.90,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    pairs: tuple[tuple[str, str], ...] = DEFAULT_LINKAGE_METRIC_PAIRS,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fit preprocessing + optional PCA once, then evaluate all valid (linkage, metric, k) combos."""
    nc = pca_components if feature_space == "pca" else None
    base_pipe = build_agglomerative_pipeline({"n_clusters": 3, "linkage": "ward", "metric": "euclidean"}, feature_space, nc)
    X_trans = base_pipe[:-1].fit_transform(df_sample)

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as cache_dir:
        for lnk, met in pairs:
            validate_agglomerative_params(lnk, met)
            for k in k_values:
                t0 = time.perf_counter()
                # `memory=cache_dir` caches the O(n^2) merge tree per (linkage, metric)
                # so cutting the same dendrogram at k=2..8 avoids recomputing the tree.
                est = AgglomerativeClustering(n_clusters=k, linkage=lnk, metric=met, memory=cache_dir)
                labels = est.fit_predict(X_trans)
                secs = time.perf_counter() - t0
                m = evaluate_labels(X_trans, labels, secs)
                rows.append(
                    {
                        "feature_space": feature_space,
                        "n_features_model": int(X_trans.shape[1]),
                        "linkage": lnk,
                        "metric": met,
                        "k": int(k),
                        **m,
                    }
                )
    grid_df = pd.DataFrame(rows).sort_values("silhouette", ascending=False).reset_index(drop=True)
    return grid_df, X_trans


def run_subsample_stability(
    df_clean: pd.DataFrame,
    params: dict[str, Any],
    max_rows: int,
    feature_space: str = "pca",
    pca_components: float | None = 0.90,
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
) -> pd.DataFrame:
    """Measure metric stability across independent random subsamples of size `max_rows`."""
    nc = pca_components if feature_space == "pca" else None
    rows: list[dict[str, Any]] = []
    for s in seeds:
        sub = subsample_frame(df_clean, max_rows=max_rows, seed=s)
        pipe = build_agglomerative_pipeline(params, feature_space=feature_space, n_components=nc)
        t0 = time.perf_counter()
        pipe.fit(sub)
        secs = time.perf_counter() - t0
        X_trans = pipe[:-1].transform(sub)
        labels = pipe.named_steps["clusterer"].labels_
        rows.append({"seed": s, **evaluate_labels(X_trans, labels, secs)})
    return pd.DataFrame(rows)


def run_all(max_rows: int | None = None, pca_components: float = 0.90) -> dict[str, Any]:
    """Execute the full Agglomerative Clustering experimental suite and persist outputs."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    cap = max_rows or int(get_config()["sampling"]["agglomerative_rows"])
    df_clean, _ = clean_data(load_h2(), **cleaning_flags("clustering"))
    df_sample = subsample_frame(df_clean, max_rows=cap, seed=SEED)
    print(f"Loaded cleaned H2: {len(df_clean):,} rows -> using deterministic sample of {len(df_sample):,} rows.")

    # 1. Baseline comparison: k=3, ward/euclidean, no-PCA vs PCA(0.90)
    baseline_rows = []
    for fs_name, nc in (("original", None), ("pca", pca_components)):
        pipe = build_agglomerative_pipeline(
            {"n_clusters": 3, "linkage": "ward", "metric": "euclidean"},
            feature_space=fs_name,
            n_components=nc,
        )
        t0 = time.perf_counter()
        pipe.fit(df_sample)
        secs = time.perf_counter() - t0
        X_t = pipe[:-1].transform(df_sample)
        m = evaluate_labels(X_t, pipe.named_steps["clusterer"].labels_, secs)
        baseline_rows.append({"feature_space": fs_name, "n_features_model": int(X_t.shape[1]), "k": 3, **m})
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_csv(TABLE_DIR / "agglomerative_baseline_comparison.csv", index=False)
    print("\n=== Baseline Comparison (k=3, ward/euclidean) ===")
    print(baseline_df[["feature_space", "n_features_model", "silhouette", "davies_bouldin", "calinski_harabasz", "min_cluster_pct"]].to_string(index=False))

    # 2. Full valid (linkage x metric x k) sweep in PCA space
    grid_df, X_pca = run_grid_experiments(df_sample, feature_space="pca", pca_components=pca_components)
    grid_df.to_csv(TABLE_DIR / "agglomerative_grid_results.csv", index=False)
    print("\n=== Top 10 Configurations (All Linkages x Metrics x k) ===")
    print(grid_df.head(10)[["linkage", "metric", "k", "silhouette", "davies_bouldin", "calinski_harabasz", "min_cluster_pct"]].to_string(index=False))

    # Balanced winner: require min_cluster_pct >= 0.05 to avoid degenerate tiny outlier clusters
    balanced = grid_df[grid_df["min_cluster_pct"] >= 0.05]
    best_row = balanced.iloc[0] if not balanced.empty else grid_df.iloc[0]
    best_params = {
        "n_clusters": int(best_row["k"]),
        "linkage": str(best_row["linkage"]),
        "metric": str(best_row["metric"]),
    }
    print(f"\nSelected balanced winner (min_cluster_pct >= 5%): {best_params} (silhouette={best_row['silhouette']:.4f})")

    # 3. Fit winning config, save profile, post-hoc cancel rate, personas, dendrogram & PCA scatter
    win_pipe = build_agglomerative_pipeline(best_params, feature_space="pca", n_components=pca_components)
    win_pipe.fit(df_sample)
    win_labels = win_pipe.named_steps["clusterer"].labels_
    X_eng = engineer_cluster_features(df_sample)

    prof = cluster_profile(X_eng, win_labels, FEATURE_SET)
    prof.to_csv(TABLE_DIR / "agglomerative_best_profile.csv")
    cancel = posthoc_cancel_rate(df_sample, X_eng, win_labels)
    cancel.to_csv(TABLE_DIR / "agglomerative_best_cancel_rate.csv")
    personas = describe_cluster_personas(prof.reset_index(), cancel.reset_index())

    print("\n=== Best Model Cluster Profile ===")
    print(prof.to_string())
    print("\n=== Post-Hoc Cancel Rate (Leakage Check Only) ===")
    print(cancel.to_string())

    plot_dendrogram(
        X_pca,
        FIG_DIR / "agglomerative_dendrogram.png",
        linkage_name=best_params["linkage"],
        metric_name=best_params["metric"],
    )
    plot_pca_2d(
        X_pca,
        win_labels,
        FIG_DIR / "agglomerative_pca.png",
        title=f"Agglomerative ({best_params['linkage']}/{best_params['metric']}, k={best_params['n_clusters']}) — 2D PCA",
    )

    # 4. Subsample stability across 5 seeds
    stab_df = run_subsample_stability(df_clean, best_params, max_rows=cap, feature_space="pca", pca_components=pca_components)
    stab_df.to_csv(TABLE_DIR / "agglomerative_stability.csv", index=False)
    print(
        f"\n=== 5-Seed Subsample Stability (n={cap:,}) ===\n"
        f"Silhouette: {stab_df['silhouette'].mean():.4f} +/- {stab_df['silhouette'].std():.4f} | "
        f"Davies-Bouldin: {stab_df['davies_bouldin'].mean():.4f} +/- {stab_df['davies_bouldin'].std():.4f}"
    )

    summary = {
        "sample_rows": int(len(df_sample)),
        "full_rows": int(len(df_clean)),
        "pca_components": pca_components,
        "best_balanced_params": best_params,
        "best_balanced_silhouette": float(best_row["silhouette"]),
        "stability_silhouette_mean": round(float(stab_df["silhouette"].mean()), 4),
        "stability_silhouette_std": round(float(stab_df["silhouette"].std()), 4),
        "personas": personas,
    }
    (TABLE_DIR / "agglomerative_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run Agglomerative Clustering experiments on City Hotel (H2).")
    ap.add_argument("--max-rows", type=int, default=None, help="Subsample cap (defaults to config.yaml agglomerative_rows)")
    ap.add_argument("--pca", type=float, default=0.90, help="PCA retained variance ratio (default 0.90)")
    args = ap.parse_args()
    run_all(max_rows=args.max_rows, pca_components=args.pca)
