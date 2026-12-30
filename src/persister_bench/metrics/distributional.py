"""Subclonal & persister tail fidelity metrics (SPEC.md Section 6.2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import anndata as ad
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist

from persister_bench.schema import assert_tier3_malignant_purity

DEFAULT_DTP_MARKERS: tuple[str, ...] = (
    "VIM",
    "ZEB1",
    "ZEB2",
    "SNAI1",
    "TWIST1",
    "CDKN1A",
    "CDKN1B",
    "GDF15",
    "CYP1A1",
    "ALDH1A1",
    "KDM5A",
    "GPX4",
    "FN1",
    "SERPINE1",
    "TGFB1",
)

_MULTISCALE_RBF_FACTORS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)


@dataclass(frozen=True)
class DistributionalMetrics:
    """Container for subclonal & persister tail fidelity metrics (SPEC.md Section 6.2)."""

    rbf_mmd: float
    sliced_wasserstein2: float
    persister_recall_at_5pct: float
    n_pcs_used: int
    n_dtp_genes_used: int
    excess_persister_recall_at_5pct: float = float("nan")
    control_tail_persister_recall_at_5pct: float = float("nan")
    dtp_variance_retention_ratio: float = float("nan")


def _to_dense_2d(matrix: np.ndarray | sp.spmatrix, *, name: str) -> np.ndarray:
    """Convert a 2D sparse or dense matrix into a finite float64 numpy array."""
    arr = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}.")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty along both axes, got shape {arr.shape}.")
    out = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return out


def _resolve_gene_indices(
    mask_or_indices: np.ndarray | Sequence[int] | Sequence[bool],
    n_genes: int,
    *,
    allow_empty: bool = False,
) -> np.ndarray:
    """Convert a boolean gene mask or integer index sequence into validated column indices."""
    arr = np.asarray(mask_or_indices)
    if arr.dtype == np.dtype(bool):
        if arr.ndim != 1 or arr.shape[0] != n_genes:
            raise ValueError(f"Boolean gene mask must have shape ({n_genes},), got {arr.shape}.")
        idx = np.flatnonzero(arr)
    else:
        if arr.ndim != 1:
            raise ValueError(f"Gene index sequence must be 1D, got shape {arr.shape}.")
        if arr.size == 0:
            idx = np.empty(0, dtype=np.intp)
        else:
            if not np.issubdtype(arr.dtype, np.integer):
                raise ValueError(
                    f"dtp_gene_mask must be boolean or integer indices, got dtype {arr.dtype}."
                )
            idx = arr.astype(np.intp, copy=False)
            if (idx < 0).any() or (idx >= n_genes).any():
                raise ValueError(f"Gene indices out of bounds for n_genes={n_genes}.")
    if not allow_empty and idx.size == 0:
        raise ValueError("At least one DTP marker gene must be selected.")
    return idx


def _extract_adata_matrix(adata: ad.AnnData, layer: str | None) -> np.ndarray:
    """Extract dense 2D float64 expression matrix from AnnData layer or .X."""
    if layer is None:
        if adata.X is None:
            raise ValueError("adata.X is None and no layer was specified.")
        return _to_dense_2d(adata.X, name="adata.X")
    if layer not in adata.layers:
        raise KeyError(f"Layer {layer!r} not found in AnnData.layers.")
    return _to_dense_2d(adata.layers[layer], name=f"adata.layers[{layer!r}]")


def project_pca_plus_dtp_space(
    y_pred: np.ndarray | sp.spmatrix,
    y_true: np.ndarray | sp.spmatrix,
    *,
    y_reference: np.ndarray | sp.spmatrix | None = None,
    dtp_gene_mask: np.ndarray | Sequence[int] | Sequence[bool] | None = None,
    max_pcs: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Project predicted and true cells into top-PC + explicit DTP-signature space.

    Fits up to ``min(max_pcs, n_ref_samples, n_genes)`` principal axes via SVD on
    ``y_reference`` (defaulting to ``y_true`` when omitted) and concatenates explicit
    DTP-marker expression columns so rare persister subpopulations (<5-10% of cells)
    are not washed out by bulk variance.
    """
    pred = _to_dense_2d(y_pred, name="y_pred")
    true = _to_dense_2d(y_true, name="y_true")
    if pred.shape[1] != true.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: y_pred has {pred.shape[1]} genes, "
            f"y_true has {true.shape[1]} genes."
        )
    if max_pcs < 0:
        raise ValueError(f"max_pcs must be >= 0, got {max_pcs}.")

    n_genes = true.shape[1]
    ref = true if y_reference is None else _to_dense_2d(y_reference, name="y_reference")
    if ref.shape[1] != n_genes:
        raise ValueError(f"y_reference has {ref.shape[1]} genes, expected {n_genes}.")

    parts_pred: list[np.ndarray] = []
    parts_true: list[np.ndarray] = []

    k_pcs = min(max_pcs, ref.shape[0], n_genes)
    if k_pcs > 0:
        ref_mean = ref.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(ref - ref_mean, full_matrices=False)
        components = vt[:k_pcs]
        parts_pred.append((pred - ref_mean) @ components.T)
        parts_true.append((true - ref_mean) @ components.T)

    if dtp_gene_mask is not None:
        dtp_idx = _resolve_gene_indices(dtp_gene_mask, n_genes, allow_empty=True)
        if dtp_idx.size > 0:
            parts_pred.append(pred[:, dtp_idx])
            parts_true.append(true[:, dtp_idx])

    if not parts_pred:
        raise ValueError(
            "Subspace projection produced 0 dimensions; set max_pcs > 0 or provide DTP genes."
        )

    return np.hstack(parts_pred), np.hstack(parts_true)


def compute_rbf_mmd(
    y_pred: np.ndarray | sp.spmatrix,
    y_true: np.ndarray | sp.spmatrix,
    *,
    gammas: Sequence[float] | None = None,
) -> float:
    """Compute multi-scale RBF-kernel Maximum Mean Discrepancy (MMD).

    Returns ``sqrt(max(0.0, MMD^2))`` using the positive-definite empirical
    V-statistic over a 5-scale RBF kernel mixture, guaranteeing non-negativity,
    exact symmetry ``MMD(X, Y) == MMD(Y, X)``, and ``MMD(X, X) == 0.0``.
    """
    pred = _to_dense_2d(y_pred, name="y_pred")
    true = _to_dense_2d(y_true, name="y_true")
    if pred.shape[1] != true.shape[1]:
        raise ValueError(
            f"Dimension mismatch: y_pred has D={pred.shape[1]}, y_true has D={true.shape[1]}."
        )

    d_xx = cdist(pred, pred, metric="sqeuclidean")
    d_yy = cdist(true, true, metric="sqeuclidean")
    d_xy = cdist(pred, true, metric="sqeuclidean")

    if gammas is None:
        # Pool all unique unordered pairs symmetrically across pred U true
        iu_x = np.triu_indices(pred.shape[0], k=1)
        iu_y = np.triu_indices(true.shape[0], k=1)
        pooled_sq = np.concatenate([d_xx[iu_x], d_yy[iu_y], d_xy.ravel()])
        positive_sq = np.sort(pooled_sq[pooled_sq > 1e-12])
        median_sq_dist = float(np.median(positive_sq)) if positive_sq.size > 0 else 1.0
        denom = max(median_sq_dist, 1e-8)
        gamma_list = [factor / denom for factor in _MULTISCALE_RBF_FACTORS]
    else:
        gamma_list = [float(g) for g in gammas]
        if not gamma_list or any(g <= 0.0 or not np.isfinite(g) for g in gamma_list):
            raise ValueError("gammas must be a non-empty sequence of positive finite floats.")

    k_xx_mean = 0.0
    k_yy_mean = 0.0
    k_xy_mean = 0.0
    for gamma in gamma_list:
        k_xx_mean += float(np.exp(-gamma * d_xx).mean())
        k_yy_mean += float(np.exp(-gamma * d_yy).mean())
        k_xy_mean += float(np.exp(-gamma * d_xy).mean())

    n_scales = float(len(gamma_list))
    mmd2 = (k_xx_mean + k_yy_mean - 2.0 * k_xy_mean) / n_scales
    if mmd2 < 1e-15:
        return 0.0
    return float(np.sqrt(mmd2))


def compute_sliced_wasserstein2(
    y_pred: np.ndarray | sp.spmatrix,
    y_true: np.ndarray | sp.spmatrix,
    *,
    n_projections: int = 256,
    seed: int = 42,
) -> float:
    """Compute deterministic Sliced Wasserstein-2 distance on ``S^{D-1}``.

    Supports both equal (``N_pred == N_true``) and unequal (``N_pred != N_true``)
    sample sizes by integrating exact 1D piecewise-constant empirical quantile
    functions over ``[0, 1]`` for each unit projection direction.
    """
    pred = _to_dense_2d(y_pred, name="y_pred")
    true = _to_dense_2d(y_true, name="y_true")
    if pred.shape[1] != true.shape[1]:
        raise ValueError(
            f"Dimension mismatch: y_pred has D={pred.shape[1]}, y_true has D={true.shape[1]}."
        )
    if n_projections < 1:
        raise ValueError(f"n_projections must be >= 1, got {n_projections}.")

    dim = pred.shape[1]
    rng = np.random.default_rng(seed)
    directions = rng.standard_normal(size=(dim, n_projections))
    norms = np.maximum(np.linalg.norm(directions, axis=0, keepdims=True), 1e-12)
    directions = directions / norms

    proj_pred = np.sort(pred @ directions, axis=0)
    proj_true = np.sort(true @ directions, axis=0)

    n_pred = proj_pred.shape[0]
    n_true = proj_true.shape[0]

    if n_pred == n_true:
        w2_sq_per_proj = np.mean((proj_pred - proj_true) ** 2, axis=0)
    else:
        edges = np.unique(
            np.concatenate(
                [
                    np.linspace(0.0, 1.0, n_pred + 1),
                    np.linspace(0.0, 1.0, n_true + 1),
                ]
            )
        )
        midpoints = 0.5 * (edges[:-1] + edges[1:])
        weights = np.diff(edges)
        idx_pred = np.clip(np.floor(midpoints * n_pred).astype(np.intp), 0, n_pred - 1)
        idx_true = np.clip(np.floor(midpoints * n_true).astype(np.intp), 0, n_true - 1)
        diff_sq = (proj_pred[idx_pred] - proj_true[idx_true]) ** 2
        w2_sq_per_proj = np.sum(weights[:, None] * diff_sq, axis=0)

    mean_w2_sq = float(np.mean(w2_sq_per_proj))
    if mean_w2_sq < 1e-15:
        return 0.0
    return float(np.sqrt(mean_w2_sq))


def compute_persister_recall_at_5pct(
    y_pred: np.ndarray | sp.spmatrix,
    y_true: np.ndarray | sp.spmatrix,
    y_control: np.ndarray | sp.spmatrix,
    dtp_gene_mask: np.ndarray | Sequence[int] | Sequence[bool],
    *,
    tail_quantile: float = 0.95,
    min_true_delta: float = 0.25,
    min_recovery_ratio: float = 0.5,
) -> float:
    """Compute Persister Recall@5% on rare surviving DTP cells (SPEC.md Section 6.2).

    Identifies the top ``(1 - tail_quantile)`` persister tail in ``y_true`` and
    ``y_pred`` ranked by mean DTP-marker shift above ``y_control.mean(axis=0)``.
    Among DTP markers genuinely upregulated in the true persister tail
    (``delta_true_tail >= min_true_delta``), returns the fraction recovered in the
    predicted persister tail satisfying
    ``delta_pred_tail >= max(min_true_delta, min_recovery_ratio * delta_true_tail)``.
    Returns ``NaN`` if no DTP markers are upregulated in the true tail.
    """
    pred = _to_dense_2d(y_pred, name="y_pred")
    true = _to_dense_2d(y_true, name="y_true")
    ctrl = _to_dense_2d(y_control, name="y_control")

    n_genes = true.shape[1]
    if pred.shape[1] != n_genes or ctrl.shape[1] != n_genes:
        raise ValueError(
            f"All inputs must share gene dimension {n_genes}; "
            f"got y_pred={pred.shape[1]}, y_control={ctrl.shape[1]}."
        )
    if not (0.0 < tail_quantile < 1.0):
        raise ValueError(f"tail_quantile must be strictly in (0, 1), got {tail_quantile}.")
    if min_true_delta <= 0.0:
        raise ValueError(f"min_true_delta must be > 0, got {min_true_delta}.")
    if not (0.0 <= min_recovery_ratio <= 1.0):
        raise ValueError(f"min_recovery_ratio must be in [0, 1], got {min_recovery_ratio}.")

    dtp_idx = _resolve_gene_indices(dtp_gene_mask, n_genes, allow_empty=False)

    ctrl_dtp_mean = ctrl[:, dtp_idx].mean(axis=0)
    true_dtp = true[:, dtp_idx]
    pred_dtp = pred[:, dtp_idx]

    k_true = max(1, int(np.ceil((1.0 - tail_quantile) * true.shape[0])))
    k_pred = max(1, int(np.ceil((1.0 - tail_quantile) * pred.shape[0])))

    true_scores = (true_dtp - ctrl_dtp_mean).mean(axis=1)
    pred_scores = (pred_dtp - ctrl_dtp_mean).mean(axis=1)

    true_tail_idx = np.argsort(true_scores, kind="mergesort")[-k_true:]
    pred_tail_idx = np.argsort(pred_scores, kind="mergesort")[-k_pred:]

    delta_true_tail = true_dtp[true_tail_idx].mean(axis=0) - ctrl_dtp_mean
    delta_pred_tail = pred_dtp[pred_tail_idx].mean(axis=0) - ctrl_dtp_mean

    true_up_mask = delta_true_tail >= min_true_delta
    if not np.any(true_up_mask):
        return float("nan")

    required_delta = np.maximum(
        min_true_delta,
        min_recovery_ratio * delta_true_tail[true_up_mask],
    )
    recovered = delta_pred_tail[true_up_mask] >= required_delta
    return float(np.mean(recovered))


def compute_excess_persister_recall_at_5pct(
    y_pred: np.ndarray | sp.spmatrix,
    y_true: np.ndarray | sp.spmatrix,
    y_control: np.ndarray | sp.spmatrix,
    dtp_gene_mask: np.ndarray | Sequence[int] | Sequence[bool],
    *,
    tail_quantile: float = 0.95,
    min_true_delta: float = 0.25,
    min_recovery_ratio: float = 0.5,
) -> float:
    """Compute Identity-subtracted null-calibrated Persister Recall@5%.

    Returns ``Recall@5%(y_pred) - Recall@5%(y_control)`` so the no-change
    ``Identity`` baseline scores ``0.0`` by construction. Negative values indicate
    single-cell tail variance collapse below untreated control dispersion.
    """
    model_rec = compute_persister_recall_at_5pct(
        y_pred,
        y_true,
        y_control,
        dtp_gene_mask,
        tail_quantile=tail_quantile,
        min_true_delta=min_true_delta,
        min_recovery_ratio=min_recovery_ratio,
    )
    identity_rec = compute_persister_recall_at_5pct(
        y_control,
        y_true,
        y_control,
        dtp_gene_mask,
        tail_quantile=tail_quantile,
        min_true_delta=min_true_delta,
        min_recovery_ratio=min_recovery_ratio,
    )
    if np.isnan(model_rec) or np.isnan(identity_rec):
        return float("nan")
    return float(model_rec - identity_rec)


def compute_control_tail_persister_recall_at_5pct(
    y_pred: np.ndarray | sp.spmatrix,
    y_true: np.ndarray | sp.spmatrix,
    y_control: np.ndarray | sp.spmatrix,
    dtp_gene_mask: np.ndarray | Sequence[int] | Sequence[bool],
    *,
    tail_quantile: float = 0.95,
    min_true_delta: float = 0.25,
    min_recovery_ratio: float = 0.5,
) -> float:
    """Compute tail-over-tail Persister Recall@5% referenced to the control upper tail.

    Instead of comparing the predicted upper tail against the control *mean* (which
    rewards raw baseline noise in ``Identity``), compares both ``y_true`` and ``y_pred``
    upper ``(1 - tail_quantile)`` tails against the untreated control's own upper
    ``(1 - tail_quantile)`` tail. For ``y_pred == y_control`` (``Identity``),
    ``delta_pred_tail == 0.0`` identically, yielding ``0.0`` recall by construction.
    """
    pred = _to_dense_2d(y_pred, name="y_pred")
    true = _to_dense_2d(y_true, name="y_true")
    ctrl = _to_dense_2d(y_control, name="y_control")

    n_genes = true.shape[1]
    if pred.shape[1] != n_genes or ctrl.shape[1] != n_genes:
        raise ValueError(
            f"All inputs must share gene dimension {n_genes}; "
            f"got y_pred={pred.shape[1]}, y_control={ctrl.shape[1]}."
        )
    if not (0.0 < tail_quantile < 1.0):
        raise ValueError(f"tail_quantile must be strictly in (0, 1), got {tail_quantile}.")
    if min_true_delta <= 0.0:
        raise ValueError(f"min_true_delta must be > 0, got {min_true_delta}.")
    if not (0.0 <= min_recovery_ratio <= 1.0):
        raise ValueError(f"min_recovery_ratio must be in [0, 1], got {min_recovery_ratio}.")

    dtp_idx = _resolve_gene_indices(dtp_gene_mask, n_genes, allow_empty=False)
    ctrl_dtp = ctrl[:, dtp_idx]
    true_dtp = true[:, dtp_idx]
    pred_dtp = pred[:, dtp_idx]
    ctrl_dtp_mean = ctrl_dtp.mean(axis=0)

    k_ctrl = max(1, int(np.ceil((1.0 - tail_quantile) * ctrl.shape[0])))
    k_true = max(1, int(np.ceil((1.0 - tail_quantile) * true.shape[0])))
    k_pred = max(1, int(np.ceil((1.0 - tail_quantile) * pred.shape[0])))

    ctrl_scores = (ctrl_dtp - ctrl_dtp_mean).mean(axis=1)
    true_scores = (true_dtp - ctrl_dtp_mean).mean(axis=1)
    pred_scores = (pred_dtp - ctrl_dtp_mean).mean(axis=1)

    ctrl_tail_mean = ctrl_dtp[np.argsort(ctrl_scores, kind="mergesort")[-k_ctrl:]].mean(axis=0)
    true_tail_mean = true_dtp[np.argsort(true_scores, kind="mergesort")[-k_true:]].mean(axis=0)
    pred_tail_mean = pred_dtp[np.argsort(pred_scores, kind="mergesort")[-k_pred:]].mean(axis=0)

    delta_true_vs_ctrl_tail = true_tail_mean - ctrl_tail_mean
    delta_pred_vs_ctrl_tail = pred_tail_mean - ctrl_tail_mean

    true_up_mask = delta_true_vs_ctrl_tail >= min_true_delta
    if not np.any(true_up_mask):
        return float("nan")

    required_delta = np.maximum(
        min_true_delta,
        min_recovery_ratio * delta_true_vs_ctrl_tail[true_up_mask],
    )
    recovered = delta_pred_vs_ctrl_tail[true_up_mask] >= required_delta
    return float(np.mean(recovered))


def compute_dtp_variance_retention_ratio(
    y_pred: np.ndarray | sp.spmatrix,
    y_true: np.ndarray | sp.spmatrix,
    dtp_gene_mask: np.ndarray | Sequence[int] | Sequence[bool],
    *,
    min_true_var: float = 1e-4,
) -> float:
    """Compute single-cell variance retention ratio across DTP panel genes.

    Returns the mean per-gene variance ratio ``Var(y_pred[:, g]) / Var(y_true[:, g])``
    over DTP genes with ``Var(y_true[:, g]) >= min_true_var``. A centroid-collapsed
    pseudobulk decoder yields ``0.0``; variance-preserving predictions approach ``1.0``.
    """
    pred = _to_dense_2d(y_pred, name="y_pred")
    true = _to_dense_2d(y_true, name="y_true")
    if pred.shape[1] != true.shape[1]:
        raise ValueError(
            f"Gene dimension mismatch: y_pred={pred.shape[1]}, y_true={true.shape[1]}."
        )
    dtp_idx = _resolve_gene_indices(dtp_gene_mask, true.shape[1], allow_empty=False)
    var_true = np.var(true[:, dtp_idx], axis=0)
    var_pred = np.var(pred[:, dtp_idx], axis=0)
    active = var_true >= min_true_var
    if not np.any(active):
        return float("nan")
    return float(np.mean(var_pred[active] / var_true[active]))


def evaluate_distributional_metrics(
    adata_true: ad.AnnData,
    y_pred: np.ndarray | sp.spmatrix | ad.AnnData,
    control_adata: ad.AnnData,
    *,
    dtp_genes: Sequence[str] | None = None,
    layer: str | None = "log1p_norm",
    max_pcs: int = 50,
    n_projections: int = 256,
    tail_quantile: float = 0.95,
    min_true_delta: float = 0.25,
    min_recovery_ratio: float = 0.5,
    seed: int = 42,
    allow_tier3_microenvironment: bool = False,
) -> DistributionalMetrics:
    """Evaluate RBF-MMD, Sliced Wasserstein-2, and Persister Recall@5% on AnnData splits."""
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
        pred_mat = _extract_adata_matrix(y_pred, layer)
    else:
        pred_mat = _to_dense_2d(y_pred, name="y_pred")

    if not adata_true.var_names.equals(control_adata.var_names):
        raise ValueError("adata_true and control_adata must share identical var_names ordering.")

    true_mat = _extract_adata_matrix(adata_true, layer)
    ctrl_mat = _extract_adata_matrix(control_adata, layer)

    candidate_dtp = DEFAULT_DTP_MARKERS if dtp_genes is None else tuple(dtp_genes)
    dtp_set = set(candidate_dtp)
    dtp_mask = np.array([sym in dtp_set for sym in adata_true.var_names], dtype=bool)
    if not np.any(dtp_mask):
        raise ValueError(
            "None of the requested DTP marker genes were found in adata_true.var_names."
        )

    pred_proj, true_proj = project_pca_plus_dtp_space(
        pred_mat,
        true_mat,
        dtp_gene_mask=dtp_mask,
        max_pcs=max_pcs,
    )
    n_pcs_used = min(max_pcs, true_mat.shape[0], true_mat.shape[1])

    mmd = compute_rbf_mmd(pred_proj, true_proj)
    sw2 = compute_sliced_wasserstein2(
        pred_proj,
        true_proj,
        n_projections=n_projections,
        seed=seed,
    )
    recall_5pct = compute_persister_recall_at_5pct(
        pred_mat,
        true_mat,
        ctrl_mat,
        dtp_mask,
        tail_quantile=tail_quantile,
        min_true_delta=min_true_delta,
        min_recovery_ratio=min_recovery_ratio,
    )
    excess_recall = compute_excess_persister_recall_at_5pct(
        pred_mat,
        true_mat,
        ctrl_mat,
        dtp_mask,
        tail_quantile=tail_quantile,
        min_true_delta=min_true_delta,
        min_recovery_ratio=min_recovery_ratio,
    )
    ctrl_tail_recall = compute_control_tail_persister_recall_at_5pct(
        pred_mat,
        true_mat,
        ctrl_mat,
        dtp_mask,
        tail_quantile=tail_quantile,
        min_true_delta=min_true_delta,
        min_recovery_ratio=min_recovery_ratio,
    )
    var_ratio = compute_dtp_variance_retention_ratio(pred_mat, true_mat, dtp_mask)

    return DistributionalMetrics(
        rbf_mmd=mmd,
        sliced_wasserstein2=sw2,
        persister_recall_at_5pct=recall_5pct,
        n_pcs_used=n_pcs_used,
        n_dtp_genes_used=int(dtp_mask.sum()),
        excess_persister_recall_at_5pct=excess_recall,
        control_tail_persister_recall_at_5pct=ctrl_tail_recall,
        dtp_variance_retention_ratio=var_ratio,
    )
