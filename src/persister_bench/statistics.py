# SPDX-License-Identifier: Apache-2.0
"""Biological-unit paired hypothesis tests, cluster bootstraps, and null-calibrated summaries.

Addresses cell-level bootstrap pseudo-replication and multi-condition cohort clustering by:
  1. Computing Identity-subtracted null-calibrated tail metrics (`excess_persister_recall_at_5pct`
     where `Identity (No-Change) == 0.0` by construction).
  2. Evaluating paired two-sided Wilcoxon signed-rank tests and win/tie/loss counts across both
     individual conditions (`N = 21`) and independent biological cohorts (`N = 9`, grouped by
     `dataset_id`).
  3. Computing 95% cluster-bootstrap confidence intervals by resampling biological cohorts
     (`dataset_id`) rather than cells, plus Benjamini-Hochberg FDR (`q`-value) adjustment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset({"mse", "rbf_mmd", "sliced_wasserstein2"})

DEFAULT_STATISTICAL_METRICS: tuple[str, ...] = (
    "pearson_delta",
    "noise_corrected_pearson_delta",
    "mse",
    "directional_deg_recall",
    "rbf_mmd",
    "sliced_wasserstein2",
    "persister_recall_at_5pct",
    "excess_persister_recall_at_5pct",
    "surfaceome_precision_at_10",
    "resistance_escape_auroc",
)


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Return Benjamini-Hochberg FDR-adjusted `q`-values preserving input order and `NaN`s."""
    arr = np.asarray(p_values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid_idx = np.flatnonzero(np.isfinite(arr))
    m = int(valid_idx.size)
    if m == 0:
        return out.tolist()

    valid_p = np.clip(arr[valid_idx], 0.0, 1.0)
    order = np.argsort(valid_p, kind="mergesort")
    ranked_p = valid_p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = (float(m) / ranks) * ranked_p
    # Enforce monotonicity from largest to smallest rank
    mono_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    mono_q = np.clip(mono_q, 0.0, 1.0)

    inv_idx = valid_idx[order]
    out[inv_idx] = mono_q
    return [float(x) if np.isfinite(x) else float("nan") for x in out]


def load_condition_frames_with_null_calibration(
    leaderboards: Mapping[str, pl.DataFrame | str | Path],
) -> pl.DataFrame:
    """Load per-condition `.parquet` frames, tag `condition_id`, and append null-calibrated rows.

    Appends `excess_persister_recall_at_5pct = persister_recall_at_5pct(model) -
    persister_recall_at_5pct(Identity)` within each condition so `Identity (No-Change)` equals
    `0.0` identically.
    """
    frames: list[pl.DataFrame] = []
    for cond_id, src in sorted(leaderboards.items()):
        df = pl.read_parquet(Path(src)) if isinstance(src, str | Path) else src.clone()
        df = df.with_columns(pl.lit(str(cond_id)).alias("condition_id"))

        pr_sub = df.filter(pl.col("metric_name") == "persister_recall_at_5pct")
        id_pr = pr_sub.filter(pl.col("model_name") == "Identity (No-Change)")
        if pr_sub.height > 0 and id_pr.height == 1:
            id_val = float(id_pr["metric_value"][0])
            id_low = float(id_pr["ci95_low"][0])
            id_high = float(id_pr["ci95_high"][0])
            if np.isfinite(id_val):
                excess_rows = pr_sub.with_columns(
                    [
                        pl.lit("excess_persister_recall_at_5pct").alias("metric_name"),
                        (pl.col("metric_value") - id_val).alias("metric_value"),
                        (pl.col("ci95_low") - id_high).alias("ci95_low"),
                        (pl.col("ci95_high") - id_low).alias("ci95_high"),
                    ]
                )
                df = pl.concat([df, excess_rows], how="vertical")
        frames.append(df)

    if not frames:
        raise ValueError("No condition leaderboard frames provided.")
    return pl.concat(frames, how="vertical")


def _safe_paired_wilcoxon(diffs: np.ndarray) -> float:
    """Compute two-sided paired Wilcoxon signed-rank p-value, handling ties/all-zero vectors."""
    finite = diffs[np.isfinite(diffs)]
    nonzero = finite[np.abs(finite) > 1e-12]
    if nonzero.size < 2:
        return 1.0 if finite.size >= 1 and nonzero.size == 0 else float("nan")
    res = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided", mode="auto")
    return float(res.pvalue)


def _cluster_bootstrap_mean_ci(
    cohort_diffs: np.ndarray,
    *,
    n_bootstraps: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap 95% CI over independent biological cohorts (`dataset_id`)."""
    finite = cohort_diffs[np.isfinite(cohort_diffs)]
    if finite.size == 0:
        return float("nan"), float("nan")
    if finite.size == 1:
        val = float(finite[0])
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, finite.size, size=(n_bootstraps, finite.size))
    means = finite[idx].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def compute_paired_benchmark_statistics(
    leaderboards: Mapping[str, pl.DataFrame | str | Path],
    *,
    reference_models: Sequence[str] = ("Global Mean-Shift", "Identity (No-Change)"),
    metrics: Sequence[str] = DEFAULT_STATISTICAL_METRICS,
    n_cluster_bootstraps: int = 2000,
    seed: int = 42,
) -> pl.DataFrame:
    """Compute condition-level (`N=21`) and cohort-clustered (`N=9`) paired comparisons.

    Returns a Polars DataFrame with win/tie/loss counts, non-overlapping CI win/loss counts,
    cohort-clustered mean differences with 95% cohort-bootstrap CIs, two-sided paired Wilcoxon
    p-values, and Benjamini-Hochberg FDR `q`-values (adjusted separately per `(reference_model,
    metric_name)` family across candidate models).
    """
    long_df = load_condition_frames_with_null_calibration(leaderboards)
    long_df = long_df.filter(
        pl.col("leakage_status").is_in(["strict_unseen_accession", "unseen_drug_cell_combo"])
    )

    all_models = list(dict.fromkeys(long_df["model_name"].to_list()))
    rows: list[dict[str, Any]] = []

    for ref_name in reference_models:
        if ref_name not in all_models:
            continue
        for metric in metrics:
            lower_better = metric in LOWER_IS_BETTER_METRICS
            m_df = long_df.filter(pl.col("metric_name") == metric)
            if m_df.height == 0:
                continue

            ref_sub = m_df.filter(pl.col("model_name") == ref_name).select(
                [
                    "condition_id",
                    "dataset_id",
                    pl.col("metric_value").alias("ref_val"),
                    pl.col("ci95_low").alias("ref_low"),
                    pl.col("ci95_high").alias("ref_high"),
                ]
            )

            family_rows: list[dict[str, Any]] = []
            for cand_idx, cand_name in enumerate(all_models):
                if cand_name == ref_name:
                    continue
                cand_sub = m_df.filter(pl.col("model_name") == cand_name).select(
                    [
                        "condition_id",
                        "dataset_id",
                        pl.col("metric_value").alias("cand_val"),
                        pl.col("ci95_low").alias("cand_low"),
                        pl.col("ci95_high").alias("cand_high"),
                    ]
                )
                joined = cand_sub.join(
                    ref_sub, on=["condition_id", "dataset_id"], how="inner"
                ).sort("condition_id")

                valid = joined.filter(
                    pl.col("cand_val").is_finite() & pl.col("ref_val").is_finite()
                )
                n_cond = int(valid.height)
                if n_cond == 0:
                    continue

                cand_vals = valid["cand_val"].to_numpy()
                ref_vals = valid["ref_val"].to_numpy()
                cand_lows = valid["cand_low"].to_numpy()
                cand_highs = valid["cand_high"].to_numpy()
                ref_lows = valid["ref_low"].to_numpy()
                ref_highs = valid["ref_high"].to_numpy()

                # Signed improvement: positive ALWAYS means candidate outperformed reference
                raw_diffs = cand_vals - ref_vals
                signed_improve = -raw_diffs if lower_better else raw_diffs

                wins = int(np.sum(signed_improve > 1e-9))
                losses = int(np.sum(signed_improve < -1e-9))
                ties = int(n_cond - wins - losses)

                if lower_better:
                    ci_wins = int(np.sum(cand_highs < ref_lows))
                    ci_losses = int(np.sum(cand_lows > ref_highs))
                else:
                    ci_wins = int(np.sum(cand_lows > ref_highs))
                    ci_losses = int(np.sum(cand_highs < ref_lows))

                p_cond = _safe_paired_wilcoxon(raw_diffs)

                # Cohort-clustered aggregation (`dataset_id` = independent biological cohort)
                cohort_df = (
                    valid.group_by("dataset_id")
                    .agg(
                        [
                            pl.col("cand_val").mean().alias("cohort_cand"),
                            pl.col("ref_val").mean().alias("cohort_ref"),
                        ]
                    )
                    .sort("dataset_id")
                )
                n_cohorts = int(cohort_df.height)
                coh_cand = cohort_df["cohort_cand"].to_numpy()
                coh_ref = cohort_df["cohort_ref"].to_numpy()
                coh_diffs = coh_cand - coh_ref
                p_cohort = _safe_paired_wilcoxon(coh_diffs)
                coh_ci_low, coh_ci_high = _cluster_bootstrap_mean_ci(
                    coh_diffs,
                    n_bootstraps=n_cluster_bootstraps,
                    seed=seed + cand_idx,
                )

                family_rows.append(
                    {
                        "reference_model": ref_name,
                        "model_name": cand_name,
                        "metric_name": metric,
                        "lower_is_better": lower_better,
                        "n_conditions": n_cond,
                        "mean_model": float(cand_vals.mean()),
                        "mean_reference": float(ref_vals.mean()),
                        "mean_diff": float(raw_diffs.mean()),
                        "median_diff": float(np.median(raw_diffs)),
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "ci95_nonoverlap_wins": ci_wins,
                        "ci95_nonoverlap_losses": ci_losses,
                        "p_wilcoxon_condition": p_cond,
                        "q_bh_condition": float("nan"),
                        "n_cohorts": n_cohorts,
                        "cohort_mean_model": float(coh_cand.mean()),
                        "cohort_mean_reference": float(coh_ref.mean()),
                        "cohort_mean_diff": float(coh_diffs.mean()),
                        "cohort_diff_ci95_low": coh_ci_low,
                        "cohort_diff_ci95_high": coh_ci_high,
                        "p_wilcoxon_cohort": p_cohort,
                        "q_bh_cohort": float("nan"),
                    }
                )

            if family_rows:
                q_cond = benjamini_hochberg_fdr([r["p_wilcoxon_condition"] for r in family_rows])
                q_coh = benjamini_hochberg_fdr([r["p_wilcoxon_cohort"] for r in family_rows])
                for r, qc, qk in zip(family_rows, q_cond, q_coh, strict=True):
                    r["q_bh_condition"] = qc
                    r["q_bh_cohort"] = qk
                rows.extend(family_rows)

    return pl.DataFrame(rows)


def compute_cohort_clustered_macro_summary(
    leaderboards: Mapping[str, pl.DataFrame | str | Path],
    *,
    metrics: Sequence[str] = DEFAULT_STATISTICAL_METRICS,
) -> pl.DataFrame:
    """Compute equal-weighted macro-averages over the 9 independent `dataset_id` cohorts."""
    long_df = load_condition_frames_with_null_calibration(leaderboards).filter(
        pl.col("leakage_status").is_in(["strict_unseen_accession", "unseen_drug_cell_combo"])
    )
    all_models = list(dict.fromkeys(long_df["model_name"].to_list()))

    per_cohort = (
        long_df.filter(pl.col("metric_name").is_in(list(metrics)))
        .filter(pl.col("metric_value").is_finite())
        .group_by(["model_name", "dataset_id", "metric_name"])
        .agg(pl.col("metric_value").mean().alias("cohort_val"))
    )
    macro = per_cohort.group_by(["model_name", "metric_name"]).agg(
        [
            pl.col("dataset_id").n_unique().alias("n_cohorts"),
            pl.col("cohort_val").mean().alias("cohort_macro_mean"),
        ]
    )

    out_rows: list[dict[str, Any]] = []
    for m_name in all_models:
        sub = macro.filter(pl.col("model_name") == m_name)
        if sub.height == 0:
            continue
        row: dict[str, Any] = {
            "model_name": m_name,
            "n_cohorts": int(sub["n_cohorts"].max()),
        }
        val_map = dict(
            zip(sub["metric_name"].to_list(), sub["cohort_macro_mean"].to_list(), strict=True)
        )
        for metric in metrics:
            row[metric] = float(val_map[metric]) if metric in val_map else None
        out_rows.append(row)
    return pl.DataFrame(out_rows)
