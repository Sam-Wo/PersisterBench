"""Identity (No-Change) baseline and shared baseline validation helpers (SPEC.md Section 5.1)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp

from persister_bench.schema import assert_tier3_malignant_purity, validate_anndata


def _validate_baseline_anndata(
    adata: ad.AnnData,
    *,
    check_normalization_sum: bool = True,
    allow_tier3_microenvironment: bool = False,
) -> None:
    """Validate AnnData contract and Tier 3 malignant purity invariant."""
    validate_anndata(
        adata,
        check_normalization_sum=check_normalization_sum,
        allow_tier3_microenvironment=allow_tier3_microenvironment,
    )
    assert_tier3_malignant_purity(
        adata,
        allow_microenvironment_control=allow_tier3_microenvironment,
    )


def _extract_log1p_norm_dense(adata: ad.AnnData) -> np.ndarray:
    """Return an unaliased dense float32 matrix (n_cells, n_genes) from layers['log1p_norm']."""
    layer = adata.layers["log1p_norm"]
    if sp.issparse(layer):
        arr = layer.toarray().astype(np.float32, copy=False)
    else:
        arr = np.array(layer, dtype=np.float32, copy=True)
    if arr.ndim != 2 or arr.shape != adata.shape:
        raise ValueError(f"Expected 2D log1p_norm array of shape {adata.shape}, got {arr.shape}.")
    return arr


def _check_eval_alignment_and_leakage(
    *,
    eval_adata: ad.AnnData,
    fitted_var_names: tuple[str, ...],
    train_obs_names: frozenset[str],
    train_patient_ids: frozenset[str],
    strict_disjoint: bool,
    strict_disjoint_patients: bool,
) -> None:
    """Assert gene order alignment and enforce zero train-to-test cell/donor overlap."""
    eval_vars = tuple(str(g) for g in eval_adata.var_names)
    if eval_vars != fitted_var_names:
        raise ValueError(
            "Evaluation AnnData var_names do not match fitted training var_names "
            f"(n_eval={len(eval_vars)}, n_train={len(fitted_var_names)})."
        )

    if strict_disjoint:
        overlap = train_obs_names.intersection(str(c) for c in eval_adata.obs_names)
        if overlap:
            examples = sorted(overlap)[:5]
            raise ValueError(
                f"Train-to-test cell leakage detected: {len(overlap)} evaluation obs_names "
                f"overlap with fitted training obs_names (e.g., {examples})."
            )

    if strict_disjoint_patients:
        eval_pids = set(eval_adata.obs["patient_or_line_id"].astype(str).unique())
        p_overlap = train_patient_ids.intersection(eval_pids)
        if p_overlap:
            raise ValueError(
                "Train-to-test patient/line leakage detected: overlapping "
                f"patient_or_line_id values {sorted(p_overlap)}."
            )


class IdentityBaseline:
    """Identity (`No-Change`) baseline: predicts ``Y_hat = X_control`` in ``log1p_norm`` space.

    Parameters
    ----------
    check_normalization_sum
        Whether ``validate_anndata`` enforces ``expm1`` row sums equal to ``1e4``.
    allow_tier3_microenvironment
        Whether non-malignant Tier 3 cells are permitted for microenvironment control runs.
    """

    model_name: str = "Identity (No-Change)"

    def __init__(
        self,
        *,
        check_normalization_sum: bool = True,
        allow_tier3_microenvironment: bool = False,
    ) -> None:
        self.check_normalization_sum = check_normalization_sum
        self.allow_tier3_microenvironment = allow_tier3_microenvironment
        self.is_fitted_: bool = False
        self.var_names_: tuple[str, ...] | None = None
        self.train_obs_names_: frozenset[str] = frozenset()
        self.train_patient_or_line_ids_: frozenset[str] = frozenset()

    def fit(self, train_adata: ad.AnnData) -> IdentityBaseline:
        """Validate training schema and record training cells/donors for leakage checks."""
        _validate_baseline_anndata(
            train_adata,
            check_normalization_sum=self.check_normalization_sum,
            allow_tier3_microenvironment=self.allow_tier3_microenvironment,
        )
        self.var_names_ = tuple(str(g) for g in train_adata.var_names)
        self.train_obs_names_ = frozenset(str(c) for c in train_adata.obs_names)
        self.train_patient_or_line_ids_ = frozenset(
            train_adata.obs["patient_or_line_id"].astype(str).unique()
        )
        self.is_fitted_ = True
        return self

    def predict(
        self,
        control_adata: ad.AnnData,
        *,
        strict_disjoint: bool = True,
        strict_disjoint_patients: bool = False,
    ) -> np.ndarray:
        """Return ``X_control`` from ``layers['log1p_norm']`` as float32 ``(n_cells, n_genes)``."""
        _validate_baseline_anndata(
            control_adata,
            check_normalization_sum=self.check_normalization_sum,
            allow_tier3_microenvironment=self.allow_tier3_microenvironment,
        )
        if self.is_fitted_ and self.var_names_ is not None:
            _check_eval_alignment_and_leakage(
                eval_adata=control_adata,
                fitted_var_names=self.var_names_,
                train_obs_names=self.train_obs_names_,
                train_patient_ids=self.train_patient_or_line_ids_,
                strict_disjoint=strict_disjoint,
                strict_disjoint_patients=strict_disjoint_patients,
            )

        x_ctrl = _extract_log1p_norm_dense(control_adata)
        return np.maximum(np.float32(0.0), x_ctrl).astype(np.float32, copy=False)
