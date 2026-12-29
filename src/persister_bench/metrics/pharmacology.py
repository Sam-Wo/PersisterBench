"""Translational pharmacology utility metrics (SPEC.md Section 6.3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

from persister_bench.schema import assert_tier3_malignant_purity


@dataclass(frozen=True)
class PharmacologyMetrics:
    """Container for Surfaceome Precision@K and Resistance Escape AUROC (SPEC.md Section 6.3)."""

    surfaceome_precision_at_k: dict[int, float]
    resistance_escape_auroc: float
    n_surfaceome_genes: int
    n_escape_genes: int


def _to_dense_2d(matrix: np.ndarray | sp.spmatrix, *, name: str) -> np.ndarray:
    """Convert a 1D profile or 2D cell-by-gene matrix to a finite 2D float64 array."""
    arr = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {arr.shape}.")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}.")
    out = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return out


def _validate_bool_mask(
    mask: np.ndarray | Sequence[bool],
    n_genes: int,
    *,
    label: str,
) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.dtype != np.dtype(bool) or arr.ndim != 1 or arr.shape[0] != n_genes:
        raise ValueError(
            f"{label} must be a 1D boolean array of length {n_genes}, "
            f"got shape={arr.shape}, dtype={arr.dtype}."
        )
    if not np.any(arr):
        raise ValueError(f"{label} selects 0 genes; at least 1 panel gene is required.")
    return arr


def _aggregate_gene_profile(
    mat: np.ndarray,
    *,
    aggregation: Literal["mean", "upper_tail"],
    tail_quantile: float,
) -> np.ndarray:
    if aggregation == "mean":
        return mat.mean(axis=0)
    if aggregation == "upper_tail":
        if not (0.0 < tail_quantile < 1.0):
            raise ValueError(f"tail_quantile must be in (0, 1), got {tail_quantile}.")
        k_tail = max(1, int(np.ceil((1.0 - tail_quantile) * mat.shape[0])))
        sorted_cols = np.sort(mat, axis=0)
        return sorted_cols[-k_tail:].mean(axis=0)
    raise ValueError(
        f"Unsupported aggregation mode {aggregation!r}; expected 'mean' or 'upper_tail'."
    )


def compute_surfaceome_precision_at_k(
    y_pred: np.ndarray | sp.spmatrix,
    y_true: np.ndarray | sp.spmatrix,
    y_control: np.ndarray | sp.spmatrix,
    surfaceome_mask: np.ndarray | Sequence[bool],
    *,
    ks: Sequence[int] = (10, 25, 50),
    min_true_delta: float = 0.15,
    aggregation: Literal["mean", "upper_tail"] = "mean",
    tail_quantile: float = 0.90,
    normalize_by_available_positives: bool = False,
) -> dict[int, float]:
    """Compute Surfaceome Precision@K for nominating drug-upregulated surface antigens.

    Subsets strictly to ``is_surfaceome == True`` genes, ranks candidates by descending
    predicted shift ``delta_pred``, and filters nominations to strictly upregulated
    predictions (``delta_pred > 0.0``) so downregulations are never nominated as ADC
    targets.

    By default (``normalize_by_available_positives=False``), computes standard IR
    ``Precision@K = hits / k_eff`` where ``k_eff = min(K, n_surfaceome)``. When
    ``normalize_by_available_positives=True``, normalizes by
    ``min(k_eff, len(true_up_set))`` (returning ``NaN`` if ``len(true_up_set) == 0``).
    """
    pred = _to_dense_2d(y_pred, name="y_pred")
    true = _to_dense_2d(y_true, name="y_true")
    ctrl = _to_dense_2d(y_control, name="y_control")

    n_genes = true.shape[1]
    if pred.shape[1] != n_genes or ctrl.shape[1] != n_genes:
        raise ValueError(
            f"Gene dimension mismatch: y_pred={pred.shape[1]}, "
            f"y_true={n_genes}, y_control={ctrl.shape[1]}."
        )
    if not ks:
        raise ValueError("ks must contain at least one positive integer K.")

    surf_mask = _validate_bool_mask(surfaceome_mask, n_genes, label="surfaceome_mask")
    n_surfaceome = int(surf_mask.sum())

    ctrl_surf_mean = ctrl[:, surf_mask].mean(axis=0)
    true_surf_agg = _aggregate_gene_profile(
        true[:, surf_mask], aggregation=aggregation, tail_quantile=tail_quantile
    )
    pred_surf_agg = _aggregate_gene_profile(
        pred[:, surf_mask], aggregation=aggregation, tail_quantile=tail_quantile
    )

    delta_true = true_surf_agg - ctrl_surf_mean
    delta_pred = pred_surf_agg - ctrl_surf_mean

    true_up_set = set(np.flatnonzero(delta_true >= min_true_delta).tolist())
    ranked_pred_idx = np.argsort(-delta_pred, kind="mergesort")

    results: dict[int, float] = {}
    for raw_k in ks:
        k = int(raw_k)
        if k < 1:
            raise ValueError(f"Each K in ks must be >= 1, got {k}.")
        k_eff = min(k, n_surfaceome)
        nominated = [int(idx) for idx in ranked_pred_idx[:k_eff] if delta_pred[idx] > 0.0]
        hits = sum(1 for idx in nominated if idx in true_up_set)

        if normalize_by_available_positives:
            if not true_up_set:
                results[k] = float("nan")
            else:
                denom = min(k_eff, len(true_up_set))
                results[k] = float(hits) / float(denom)
        else:
            results[k] = float(hits) / float(k_eff)

    return results


def compute_resistance_escape_auroc(
    y_pred: np.ndarray | sp.spmatrix | Sequence[np.ndarray | sp.spmatrix],
    y_true: np.ndarray | sp.spmatrix | Sequence[np.ndarray | sp.spmatrix],
    y_control: np.ndarray | sp.spmatrix | Sequence[np.ndarray | sp.spmatrix] | None = None,
    escape_mask: np.ndarray | Sequence[bool] | None = None,
    *,
    induction_threshold: float = 0.25,
) -> float:
    """Compute AUROC for ABC efflux and RTK/MAPK bypass induction (SPEC.md Section 6.3).

    Supports:
    1. Single-condition cell matrices ``(y_pred, y_true, y_control, escape_mask)``
       yielding ``(G_escape,)`` condition-level deltas.
    2. Multi-condition sequences of cell matrices
       ``([pred_1, ...], [true_1, ...], [ctrl_1, ...], escape_mask)`` flattened to
       ``(N_conditions * G_escape,)``.
    3. Pre-computed delta vectors/matrices with ``y_control=None`` (1D or 2D
       ``(N_conditions, G)``), optionally subsetted by ``escape_mask`` and flattened.

    Returns ``NaN`` cleanly if ground-truth binary labels ``delta_true >= induction_threshold``
    contain only a single class (all 0s or all 1s).
    """
    if isinstance(y_pred, (list, tuple)) or isinstance(y_true, (list, tuple)):
        if not (
            isinstance(y_pred, (list, tuple))
            and isinstance(y_true, (list, tuple))
            and isinstance(y_control, (list, tuple))
        ):
            raise ValueError(
                "For multi-condition sequences, y_pred, y_true, and y_control "
                "must all be sequences."
            )
        if len(y_pred) == 0 or not (len(y_pred) == len(y_true) == len(y_control)):
            raise ValueError("Multi-condition sequences must be non-empty and of equal length.")

        pred_deltas: list[np.ndarray] = []
        true_deltas: list[np.ndarray] = []
        for p_mat, t_mat, c_mat in zip(y_pred, y_true, y_control, strict=True):
            p_2d = _to_dense_2d(p_mat, name="y_pred[i]")
            t_2d = _to_dense_2d(t_mat, name="y_true[i]")
            c_2d = _to_dense_2d(c_mat, name="y_control[i]")
            n_g = t_2d.shape[1]
            if p_2d.shape[1] != n_g or c_2d.shape[1] != n_g:
                raise ValueError("Gene dimension mismatch within multi-condition inputs.")
            if escape_mask is not None:
                mask = _validate_bool_mask(escape_mask, n_g, label="escape_mask")
                p_2d = p_2d[:, mask]
                t_2d = t_2d[:, mask]
                c_2d = c_2d[:, mask]
            ctrl_mean = c_2d.mean(axis=0)
            pred_deltas.append(p_2d.mean(axis=0) - ctrl_mean)
            true_deltas.append(t_2d.mean(axis=0) - ctrl_mean)

        delta_pred_flat = np.concatenate(pred_deltas)
        delta_true_flat = np.concatenate(true_deltas)
    elif y_control is not None:
        assert not isinstance(y_control, (list, tuple))
        pred_2d = _to_dense_2d(y_pred, name="y_pred")
        true_2d = _to_dense_2d(y_true, name="y_true")
        ctrl_2d = _to_dense_2d(y_control, name="y_control")
        n_genes = true_2d.shape[1]
        if pred_2d.shape[1] != n_genes or ctrl_2d.shape[1] != n_genes:
            raise ValueError(
                f"Gene dimension mismatch: y_pred={pred_2d.shape[1]}, "
                f"y_true={n_genes}, y_control={ctrl_2d.shape[1]}."
            )
        if escape_mask is not None:
            mask = _validate_bool_mask(escape_mask, n_genes, label="escape_mask")
            pred_2d = pred_2d[:, mask]
            true_2d = true_2d[:, mask]
            ctrl_2d = ctrl_2d[:, mask]
        ctrl_mean = ctrl_2d.mean(axis=0)
        delta_pred_flat = pred_2d.mean(axis=0) - ctrl_mean
        delta_true_flat = true_2d.mean(axis=0) - ctrl_mean
    else:
        pred_arr = y_pred.toarray() if sp.issparse(y_pred) else np.asarray(y_pred, dtype=np.float64)
        true_arr = y_true.toarray() if sp.issparse(y_true) else np.asarray(y_true, dtype=np.float64)
        if pred_arr.shape != true_arr.shape or pred_arr.size == 0:
            raise ValueError(
                f"Pre-computed delta arrays must be non-empty with identical shapes; "
                f"got {pred_arr.shape} vs {true_arr.shape}."
            )
        if not (np.isfinite(pred_arr).all() and np.isfinite(true_arr).all()):
            raise ValueError("Pre-computed delta arrays contain NaN or infinite values.")
        if escape_mask is not None:
            mask = _validate_bool_mask(escape_mask, true_arr.shape[-1], label="escape_mask")
            pred_arr = pred_arr[..., mask]
            true_arr = true_arr[..., mask]
        delta_pred_flat = np.asarray(pred_arr, dtype=np.float64).ravel()
        delta_true_flat = np.asarray(true_arr, dtype=np.float64).ravel()

    y_bin = (delta_true_flat >= induction_threshold).astype(np.int32)
    if np.unique(y_bin).size < 2:
        return float("nan")
    return float(roc_auc_score(y_bin, delta_pred_flat))


def evaluate_pharmacology_metrics(
    adata_true: ad.AnnData,
    y_pred: np.ndarray | sp.spmatrix | ad.AnnData,
    control_adata: ad.AnnData,
    *,
    ks: Sequence[int] = (10, 25, 50),
    layer: str | None = "log1p_norm",
    min_surfaceome_delta: float = 0.15,
    escape_induction_threshold: float = 0.25,
    aggregation: Literal["mean", "upper_tail"] = "mean",
    tail_quantile: float = 0.90,
    normalize_by_available_positives: bool = False,
    allow_tier3_microenvironment: bool = False,
) -> PharmacologyMetrics:
    """Evaluate Surfaceome Precision@K and Resistance Escape AUROC on AnnData splits."""
    assert_tier3_malignant_purity(
        adata_true, allow_microenvironment_control=allow_tier3_microenvironment
    )
    assert_tier3_malignant_purity(
        control_adata, allow_microenvironment_control=allow_tier3_microenvironment
    )
    if isinstance(y_pred, ad.AnnData):
        assert_tier3_malignant_purity(
            y_pred, allow_microenvironment_control=allow_tier3_microenvironment
        )
        pred_raw = y_pred.X if layer is None else y_pred.layers[layer]
    else:
        pred_raw = y_pred

    if not adata_true.var_names.equals(control_adata.var_names):
        raise ValueError("adata_true and control_adata must share identical var_names ordering.")

    for col in ("is_surfaceome", "is_efflux_or_bypass"):
        if col not in adata_true.var.columns:
            raise KeyError(f"adata_true.var is missing required boolean panel column {col!r}.")

    if layer is not None:
        if layer not in adata_true.layers or layer not in control_adata.layers:
            raise KeyError(f"Layer {layer!r} must exist in adata_true and control_adata.")
        true_raw = adata_true.layers[layer]
        ctrl_raw = control_adata.layers[layer]
    else:
        true_raw = adata_true.X
        ctrl_raw = control_adata.X

    pred_mat = _to_dense_2d(pred_raw, name="y_pred")
    true_mat = _to_dense_2d(true_raw, name="adata_true")
    ctrl_mat = _to_dense_2d(ctrl_raw, name="control_adata")

    surf_mask = adata_true.var["is_surfaceome"].to_numpy(dtype=bool)
    esc_mask = adata_true.var["is_efflux_or_bypass"].to_numpy(dtype=bool)

    prec_at_k = compute_surfaceome_precision_at_k(
        pred_mat,
        true_mat,
        ctrl_mat,
        surf_mask,
        ks=ks,
        min_true_delta=min_surfaceome_delta,
        aggregation=aggregation,
        tail_quantile=tail_quantile,
        normalize_by_available_positives=normalize_by_available_positives,
    )
    escape_auroc = compute_resistance_escape_auroc(
        pred_mat,
        true_mat,
        ctrl_mat,
        esc_mask,
        induction_threshold=escape_induction_threshold,
    )

    return PharmacologyMetrics(
        surfaceome_precision_at_k=prec_at_k,
        resistance_escape_auroc=escape_auroc,
        n_surfaceome_genes=int(surf_mask.sum()),
        n_escape_genes=int(esc_mask.sum()),
    )
