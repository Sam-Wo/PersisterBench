"""Replicate-calibrated global accuracy wrapper and leaderboard builder (SPEC.md Section 6.1)."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
import polars as pl
import scipy.sparse as sp

from persister_bench.schema import (
    assert_tier3_malignant_purity,
    validate_leaderboard_parquet,
)


@dataclass(frozen=True)
class CellEvalMetrics:
    """Global replicate-calibrated perturbation accuracy metrics (SPEC.md Section 6.1)."""

    pearson_delta: float
    noise_corrected_pearson_delta: float
    mse: float
    directional_deg_recall: float
    inter_replicate_ceiling: float
    backend: str


def has_external_celleval() -> bool:
    """Return True if the external ``cell_eval`` package is importable in this environment."""
    return importlib.util.find_spec("cell_eval") is not None


def _to_dense_2d(matrix: np.ndarray | sp.spmatrix, *, name: str) -> np.ndarray:
    arr = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 1D or 2D array, got shape {arr.shape}.")
    out = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return out


def _safe_pearsonr(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute Pearson correlation with deterministic handling for zero-variance vectors."""
    if np.allclose(vec_a, vec_b, rtol=1e-12, atol=1e-12):
        return 1.0
    a_centered = vec_a - vec_a.mean()
    b_centered = vec_b - vec_b.mean()
    denom = float(np.linalg.norm(a_centered) * np.linalg.norm(b_centered))
    if denom <= 1e-12:
        return 0.0
    corr = float(np.dot(a_centered, b_centered) / denom)
    return float(np.clip(corr, -1.0, 1.0))


def _estimate_split_half_ceiling(
    true_mat: np.ndarray,
    ctrl_mean: np.ndarray,
    *,
    n_splits: int = 8,
    seed: int = 42,
) -> float:
    """Estimate inter-replicate Pearson-delta ceiling via deterministic split-half sampling."""
    n_true = true_mat.shape[0]
    if n_true < 4:
        return 1.0

    rng = np.random.default_rng(seed)
    half = n_true // 2
    corrs: list[float] = []
    for _ in range(n_splits):
        perm = rng.permutation(n_true)
        delta_a = true_mat[perm[:half]].mean(axis=0) - ctrl_mean
        delta_b = true_mat[perm[half:]].mean(axis=0) - ctrl_mean
        corrs.append(_safe_pearsonr(delta_a, delta_b))

    mean_corr = float(np.mean(corrs))
    return float(np.clip(mean_corr, 1e-3, 1.0))


def evaluate_celleval(
    y_pred: np.ndarray | sp.spmatrix,
    y_true: np.ndarray | sp.spmatrix,
    y_control: np.ndarray | sp.spmatrix,
    *,
    adata_obs_context: ad.AnnData | None = None,
    allow_tier3_microenvironment: bool = False,
    top_n_degs: int = 20,
    seed: int = 42,
) -> CellEvalMetrics:
    """Compute replicate-calibrated global perturbation accuracy metrics (SPEC.md Section 6.1).

    Enforces Tier 3 malignant biopsy purity when ``adata_obs_context`` is supplied.
    Checks ``importlib.util.find_spec("cell_eval")`` for external ``cell-eval`` availability
    and computes deterministic Milestone-1 native reference metrics (``backend="stub_native"``)
    with zero hard dependency on ``cell-eval``.
    """
    if adata_obs_context is not None:
        assert_tier3_malignant_purity(
            adata_obs_context,
            allow_microenvironment_control=allow_tier3_microenvironment,
        )

    if top_n_degs < 1:
        raise ValueError(f"top_n_degs must be >= 1, got {top_n_degs}.")

    pred = _to_dense_2d(y_pred, name="y_pred")
    true = _to_dense_2d(y_true, name="y_true")
    ctrl = _to_dense_2d(y_control, name="y_control")

    n_genes = true.shape[1]
    if pred.shape[1] != n_genes or ctrl.shape[1] != n_genes:
        raise ValueError(
            f"Gene dimension mismatch: y_pred={pred.shape[1]}, "
            f"y_true={n_genes}, y_control={ctrl.shape[1]}."
        )

    # Probe external cell_eval availability without importing non-Apache packages
    _external_installed = has_external_celleval()
    backend = "stub_native"

    pred_mean = pred.mean(axis=0)
    true_mean = true.mean(axis=0)
    ctrl_mean = ctrl.mean(axis=0)

    delta_pred = pred_mean - ctrl_mean
    delta_true = true_mean - ctrl_mean

    pearson_delta = _safe_pearsonr(delta_pred, delta_true)
    ceiling = _estimate_split_half_ceiling(true, ctrl_mean, seed=seed)
    noise_corrected = float(np.clip(pearson_delta / np.sqrt(ceiling), -1.0, 1.0))
    mse = float(np.mean((pred_mean - true_mean) ** 2))

    k_deg = min(int(top_n_degs), n_genes)
    true_ranked = np.argsort(-np.abs(delta_true), kind="mergesort")[:k_deg]
    active_true_degs = [int(idx) for idx in true_ranked if abs(delta_true[idx]) > 1e-12]

    if not active_true_degs:
        directional_recall = 1.0 if np.allclose(delta_pred, 0.0, atol=1e-12) else 0.0
    else:
        pred_top_set = set(np.argsort(-np.abs(delta_pred), kind="mergesort")[:k_deg].tolist())
        hits = sum(
            1
            for idx in active_true_degs
            if idx in pred_top_set
            and abs(delta_pred[idx]) > 1e-12
            and np.sign(delta_pred[idx]) == np.sign(delta_true[idx])
        )
        directional_recall = float(hits) / float(len(active_true_degs))

    return CellEvalMetrics(
        pearson_delta=pearson_delta,
        noise_corrected_pearson_delta=noise_corrected,
        mse=mse,
        directional_deg_recall=directional_recall,
        inter_replicate_ceiling=ceiling,
        backend=backend,
    )


def bootstrap_metric_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and non-parametric bootstrap percentile confidence interval.

    Returns ``(mean_value, ci_low, ci_high)``. NaN entries are ignored; if no finite
    values remain, returns ``(nan, nan, nan)``.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be strictly in (0, 1), got {ci}.")

    arr = np.asarray(values, dtype=np.float64).ravel()
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return float("nan"), float("nan"), float("nan")
    if valid.size == 1:
        val = float(valid[0])
        return val, val, val

    point_est = float(np.mean(valid))
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, valid.size, size=(n_boot, valid.size))
    boot_means = valid[boot_indices].mean(axis=1)
    alpha = 0.5 * (1.0 - ci)
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    return point_est, ci_low, ci_high


def build_leaderboard_frame(
    records: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> pl.DataFrame:
    """Build and schema-validate a standardized Polars leaderboard DataFrame.

    Each record mapping must include ``dataset_id``, ``tier``, ``leakage_status``,
    ``model_name``, ``metric_name``, and either:
    - ``replicate_values`` (a sequence of per-replicate/donor floats bootstrapped
      via :func:`bootstrap_metric_ci`), or
    - ``metric_value`` (with optional ``ci95_low`` and ``ci95_high``, defaulting to
      ``metric_value`` for single-point summaries).
    """
    rows: list[dict[str, Any]] = []
    required_meta = ("dataset_id", "tier", "leakage_status", "model_name", "metric_name")

    for idx, rec in enumerate(records):
        for key in required_meta:
            if key not in rec:
                raise KeyError(f"Leaderboard record {idx} is missing required key {key!r}.")

        if "replicate_values" in rec and rec["replicate_values"] is not None:
            val, lo, hi = bootstrap_metric_ci(
                rec["replicate_values"],
                n_boot=n_boot,
                ci=ci,
                seed=seed + idx,
            )
        elif "metric_value" in rec:
            val = float(rec["metric_value"])
            lo = float(rec.get("ci95_low", val))
            hi = float(rec.get("ci95_high", val))
        else:
            raise KeyError(
                f"Leaderboard record {idx} must provide 'replicate_values' or 'metric_value'."
            )

        rows.append(
            {
                "dataset_id": str(rec["dataset_id"]),
                "tier": str(rec["tier"]),
                "leakage_status": str(rec["leakage_status"]),
                "model_name": str(rec["model_name"]),
                "metric_name": str(rec["metric_name"]),
                "metric_value": val,
                "ci95_low": lo,
                "ci95_high": hi,
            }
        )

    schema = {
        "dataset_id": pl.String,
        "tier": pl.String,
        "leakage_status": pl.String,
        "model_name": pl.String,
        "metric_name": pl.String,
        "metric_value": pl.Float64,
        "ci95_low": pl.Float64,
        "ci95_high": pl.Float64,
    }
    df = pl.DataFrame(rows, schema=schema)
    validate_leaderboard_parquet(df)
    return df
