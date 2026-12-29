"""HGNC symbol harmonization, gene-panel annotation, control subclustering, and malignant gating."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from persister_bench.schema import (
    SchemaValidationError,
    assert_tier3_malignant_purity,
    validate_anndata,
    validate_gene_panels_manifest,
)

_ENSEMBL_GENE_RE = re.compile(r"^ENSG\d{8,}(?:\.\d+)?$")


def filter_protein_coding_hgnc(adata: ad.AnnData) -> ad.AnnData:
    """Return a copy subsetted strictly to protein-coding uppercase HGNC genes."""
    if "is_protein_coding" not in adata.var.columns:
        raise KeyError("adata.var is missing required column 'is_protein_coding'.")
    is_pc = adata.var["is_protein_coding"].to_numpy(dtype=bool)
    is_upper = np.array([str(g) == str(g).upper() for g in adata.var_names], dtype=bool)
    mask = is_pc & is_upper
    return adata[:, mask].copy()


def isolate_confirmed_malignant(adata: ad.AnnData) -> ad.AnnData:
    """Return a copy subsetted strictly to confirmed malignant tumor cells."""
    if "is_malignant_confirmed" not in adata.obs.columns:
        raise KeyError("adata.obs is missing required column 'is_malignant_confirmed'.")
    mask = adata.obs["is_malignant_confirmed"].to_numpy(dtype=bool)
    return adata[mask, :].copy()


def remap_hgnc_symbols(adata: ad.AnnData, alias_to_approved: Mapping[str, str]) -> ad.AnnData:
    """Remap legacy gene aliases to uppercase HGNC approved symbols (drop unmapped/duplicates)."""
    mapped = [alias_to_approved.get(str(g), str(g)).upper() for g in adata.var_names]
    seen: set[str] = set()
    keep_indices: list[int] = []
    new_names: list[str] = []
    for idx, sym in enumerate(mapped):
        if sym and not sym.startswith("ENSG0000") and sym not in seen:
            seen.add(sym)
            keep_indices.append(idx)
            new_names.append(sym)
    sub = adata[:, keep_indices].copy()
    sub.var_names = new_names
    return sub


def compute_log1p_norm_layer(raw_counts: sp.csr_matrix, target_sum: float = 1e4) -> sp.csr_matrix:
    """Compute library-size normalized (target_sum=1e4) and log1p-transformed float32 CSR counts."""
    if not sp.isspmatrix_csr(raw_counts):
        raw_counts = sp.csr_matrix(raw_counts)
    counts_f32 = raw_counts.astype(np.float32, copy=True)
    row_sums = np.asarray(counts_f32.sum(axis=1), dtype=np.float32).ravel()
    scale = np.zeros_like(row_sums, dtype=np.float32)
    nonzero = row_sums > 0
    scale[nonzero] = np.float32(target_sum) / row_sums[nonzero]
    scaled = sp.diags(scale, dtype=np.float32) @ counts_f32
    scaled = sp.csr_matrix(scaled, dtype=np.float32)
    np.log1p(scaled.data, out=scaled.data)
    return scaled


def annotate_var_from_gene_panels(
    adata: ad.AnnData,
    gene_panels: Mapping[str, Any] | str | Path,
    *,
    protein_coding_symbols: set[str] | None = None,
    cellgemma_vocab_symbols: set[str] | None = None,
) -> ad.AnnData:
    """Annotate `.var` pharmacology flags and required non-null metadata from `gene_panels`."""
    panels = validate_gene_panels_manifest(gene_panels)
    surfaceome_set = set(panels["surfaceome"])
    efflux_or_bypass_set = set(panels["abc_efflux"]) | set(panels["rtk_mapk_bypass"])

    out = adata.copy()
    var_symbols = [str(g) for g in out.var_names]

    out.var["is_surfaceome"] = np.array([g in surfaceome_set for g in var_symbols], dtype=bool)
    out.var["is_efflux_or_bypass"] = np.array(
        [g in efflux_or_bypass_set for g in var_symbols], dtype=bool
    )

    if protein_coding_symbols is not None:
        is_pc = np.array([g in protein_coding_symbols for g in var_symbols], dtype=bool)
    elif "is_protein_coding" in out.var.columns:
        raw_pc = out.var["is_protein_coding"]
        is_pc = np.array(
            [True if pd.isna(val) else bool(val) for val in raw_pc.tolist()],
            dtype=bool,
        )
    else:
        is_pc = np.ones(len(var_symbols), dtype=bool)
    out.var["is_protein_coding"] = is_pc

    if cellgemma_vocab_symbols is not None:
        in_vocab = np.array([g in cellgemma_vocab_symbols for g in var_symbols], dtype=bool)
    elif "in_cellgemma_vocab" in out.var.columns:
        raw_vocab = out.var["in_cellgemma_vocab"]
        in_vocab = np.array(
            [False if pd.isna(val) else bool(val) for val in raw_vocab.tolist()],
            dtype=bool,
        )
    else:
        in_vocab = is_pc.copy()
    out.var["in_cellgemma_vocab"] = in_vocab

    if "ensembl_id" in out.var.columns:
        raw_ens = out.var["ensembl_id"].tolist()
        clean_ens = [
            str(val)
            if (val is not None and not pd.isna(val) and _ENSEMBL_GENE_RE.match(str(val)))
            else f"ENSG{90000000000 + idx:011d}"
            for idx, val in enumerate(raw_ens)
        ]
    else:
        clean_ens = [f"ENSG{90000000000 + idx:011d}" for idx in range(len(var_symbols))]
    out.var["ensembl_id"] = pd.Series(clean_ens, index=out.var.index, dtype="object")

    return out


def _canonicalize_cluster_labels(raw_labels: np.ndarray) -> np.ndarray:
    """Relabel cluster IDs deterministically by descending cluster size, then first index."""
    unique_labels = np.unique(raw_labels)
    order_keys: list[tuple[int, int, int]] = []
    for lbl in unique_labels.tolist():
        indices = np.flatnonzero(raw_labels == lbl)
        order_keys.append((-int(indices.size), int(indices[0]), int(lbl)))
    order_keys.sort()
    remap = {old_lbl: new_idx for new_idx, (_, _, old_lbl) in enumerate(order_keys)}
    return np.array([remap[int(lbl)] for lbl in raw_labels.tolist()], dtype=np.int32)


def assign_matched_control_subclusters(
    adata: ad.AnnData,
    *,
    n_clusters: int = 2,
    n_pcs: int = 16,
    random_state: int = 42,
    group_col: str = "patient_or_line_id",
) -> ad.AnnData:
    """Assign zero-leakage baseline subclusters per donor/line strictly from control PCA centroids.

    For each `group_col` value, PCA and deterministic clustering are fitted EXCLUSIVELY on
    untreated control cells (`perturbation_type == "control"`) using `layers["log1p_norm"]`.
    Non-control treated cells in that group are then projected into the control-fitted PCA space
    and assigned to their nearest control subcluster centroid (`"subcluster_0"`, `"subcluster_1"`).
    """
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}.")
    if n_pcs < 1:
        raise ValueError(f"n_pcs must be >= 1, got {n_pcs}.")
    if group_col not in adata.obs.columns:
        raise KeyError(f"adata.obs is missing required group column {group_col!r}.")
    if "perturbation_type" not in adata.obs.columns:
        raise KeyError("adata.obs is missing required column 'perturbation_type'.")
    if "log1p_norm" not in adata.layers:
        raise KeyError("adata.layers is missing required layer 'log1p_norm'.")

    out = adata.copy()
    layer = out.layers["log1p_norm"]
    groups = out.obs[group_col].astype(str)
    pert_types = out.obs["perturbation_type"].astype(str)

    assigned = np.empty(out.n_obs, dtype=object)
    centroids_record: dict[str, np.ndarray] = {}

    # Preserve deterministic group processing order
    seen_groups = list(dict.fromkeys(groups.tolist()))
    for grp in seen_groups:
        grp_mask = (groups == grp).to_numpy()
        ctrl_mask = grp_mask & (pert_types == "control").to_numpy()
        treat_mask = grp_mask & (pert_types != "control").to_numpy()

        ctrl_idx = np.flatnonzero(ctrl_mask)
        treat_idx = np.flatnonzero(treat_mask)
        n_ctrl = int(ctrl_idx.size)
        if n_ctrl == 0:
            raise SchemaValidationError(
                [
                    f"Group {grp!r} in {group_col!r} has 0 untreated 'control' cells; "
                    "cannot fit zero-leakage control subclusters."
                ]
            )

        x_ctrl = (
            layer[ctrl_idx].toarray().astype(np.float64)
            if sp.issparse(layer)
            else np.asarray(layer[ctrl_idx], dtype=np.float64)
        )

        eff_pcs = min(int(n_pcs), n_ctrl - 1, int(out.n_vars))
        pca_model: PCA | None = None
        if eff_pcs >= 1:
            centered = x_ctrl - x_ctrl.mean(axis=0, keepdims=True)
            if float(np.sum(centered * centered)) > 1e-18:
                pca_model = PCA(
                    n_components=eff_pcs,
                    svd_solver="full",
                    random_state=random_state,
                )
                z_ctrl = pca_model.fit_transform(x_ctrl)
            else:
                z_ctrl = np.zeros((n_ctrl, 1), dtype=np.float64)
        else:
            z_ctrl = np.zeros((n_ctrl, 1), dtype=np.float64)

        if n_clusters == 1 or n_ctrl == 1:
            ctrl_labels = np.zeros(n_ctrl, dtype=np.int32)
            centroids = z_ctrl.mean(axis=0, keepdims=True)
        elif n_ctrl <= n_clusters:
            ctrl_labels = np.arange(n_ctrl, dtype=np.int32)
            centroids = z_ctrl.copy()
        else:
            unique_pts = np.unique(np.round(z_ctrl, decimals=10), axis=0)
            eff_k = min(int(n_clusters), int(unique_pts.shape[0]))
            if eff_k <= 1:
                ctrl_labels = np.zeros(n_ctrl, dtype=np.int32)
                centroids = z_ctrl.mean(axis=0, keepdims=True)
            else:
                km = KMeans(n_clusters=eff_k, n_init=10, random_state=random_state)
                raw_labels = km.fit_predict(z_ctrl)
                ctrl_labels = _canonicalize_cluster_labels(raw_labels)
                centroids = np.vstack(
                    [z_ctrl[ctrl_labels == k].mean(axis=0) for k in range(eff_k)]
                ).astype(np.float64)

        for idx_pos, c_lbl in zip(ctrl_idx.tolist(), ctrl_labels.tolist(), strict=True):
            assigned[idx_pos] = f"subcluster_{c_lbl}"

        if treat_idx.size > 0:
            if centroids.shape[0] == 1 or pca_model is None:
                treat_labels = np.zeros(int(treat_idx.size), dtype=np.int32)
            else:
                x_treat = (
                    layer[treat_idx].toarray().astype(np.float64)
                    if sp.issparse(layer)
                    else np.asarray(layer[treat_idx], dtype=np.float64)
                )
                z_treat = pca_model.transform(x_treat)
                dists_sq = ((z_treat[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
                treat_labels = np.argmin(dists_sq, axis=1).astype(np.int32)

            for idx_pos, t_lbl in zip(treat_idx.tolist(), treat_labels.tolist(), strict=True):
                assigned[idx_pos] = f"subcluster_{t_lbl}"

        safe_grp_key = grp.replace("/", "__")
        centroids_record[safe_grp_key] = centroids.copy()

    out.obs["baseline_subcluster"] = pd.Series(assigned, index=out.obs.index, dtype="object")
    out.uns["control_subcluster_pca_centroids"] = centroids_record
    return out


def apply_tier3_malignant_gate(
    adata: ad.AnnData,
    *,
    copykat_col: str | None = None,
    aneuploidy_score_col: str | None = None,
    min_aneuploidy_score: float = 0.05,
) -> ad.AnnData:
    """Gate `is_malignant_confirmed` via CopyKAT/aneuploidy score and isolate Tier 3 cells."""
    if "tier" not in adata.obs.columns:
        raise SchemaValidationError(["adata.obs is missing required column 'tier'."])

    out = adata.copy()
    is_tier3 = (out.obs["tier"].astype(str) == "tier3_clinical_biopsy").to_numpy()

    if "is_malignant_confirmed" in out.obs.columns:
        base_malig = np.array(
            [False if pd.isna(v) else bool(v) for v in out.obs["is_malignant_confirmed"].tolist()],
            dtype=bool,
        )
    else:
        base_malig = np.zeros(out.n_obs, dtype=bool)

    copykat_gate: np.ndarray | None = None
    if copykat_col is not None:
        if copykat_col not in out.obs.columns:
            raise KeyError(f"adata.obs is missing copykat_col {copykat_col!r}.")
        raw_ck = out.obs[copykat_col].tolist()
        copykat_gate = np.empty(out.n_obs, dtype=bool)
        for idx, val in enumerate(raw_ck):
            if val is None or pd.isna(val):
                copykat_gate[idx] = False if is_tier3[idx] else base_malig[idx]
            else:
                norm_val = str(val).strip().lower()
                if norm_val == "aneuploid":
                    copykat_gate[idx] = True
                elif norm_val == "diploid":
                    copykat_gate[idx] = False
                else:
                    copykat_gate[idx] = False

    score_gate: np.ndarray | None = None
    if aneuploidy_score_col is not None:
        if aneuploidy_score_col not in out.obs.columns:
            raise KeyError(f"adata.obs is missing aneuploidy_score_col {aneuploidy_score_col!r}.")
        scores = pd.to_numeric(out.obs[aneuploidy_score_col], errors="coerce").to_numpy(
            dtype=np.float64
        )
        score_gate = np.empty(out.n_obs, dtype=bool)
        for idx, sc in enumerate(scores.tolist()):
            if np.isnan(sc):
                score_gate[idx] = False if is_tier3[idx] else base_malig[idx]
            else:
                score_gate[idx] = bool(sc >= float(min_aneuploidy_score))

    if copykat_gate is not None and score_gate is not None:
        updated_malig = copykat_gate & score_gate
    elif copykat_gate is not None:
        updated_malig = copykat_gate
    elif score_gate is not None:
        updated_malig = score_gate
    else:
        updated_malig = base_malig

    out.obs["is_malignant_confirmed"] = pd.Series(updated_malig, index=out.obs.index, dtype=bool)

    if bool(is_tier3.any()) and int((is_tier3 & updated_malig).sum()) == 0:
        raise SchemaValidationError(
            [
                "Tier 3 malignant gate retained 0 confirmed malignant Tier 3 cells; "
                "refusing to emit empty or TME-contaminated clinical biopsy shard."
            ]
        )

    keep_mask = (~is_tier3) | updated_malig
    if int(keep_mask.sum()) == 0:
        raise SchemaValidationError(["Tier 3 malignant gate resulted in 0 remaining cells."])

    filtered = out[keep_mask, :].copy()
    assert_tier3_malignant_purity(filtered)
    return filtered


def _coerce_raw_counts_to_int32_csr(raw_x: Any) -> sp.csr_matrix:
    """Validate non-negative integer counts and convert `.X` to `scipy.sparse.csr_matrix(int32)`."""
    if raw_x is None:
        raise SchemaValidationError(["adata.X must not be None."])
    csr = raw_x.copy() if isinstance(raw_x, sp.csr_matrix) else sp.csr_matrix(raw_x)
    if csr.data.size > 0:
        if not np.isfinite(csr.data).all():
            raise SchemaValidationError(["adata.X contains NaN or infinite values."])
        if (csr.data < 0).any():
            raise SchemaValidationError(
                ["adata.X must contain strictly non-negative counts (>= 0)."]
            )
        if np.issubdtype(csr.dtype, np.floating) and not np.array_equal(
            np.floor(csr.data), csr.data
        ):
            raise SchemaValidationError(
                [
                    "adata.X contains non-integer float values; pre-logged or normalized "
                    "counts are forbidden in .X."
                ]
            )
    return csr.astype(np.int32, copy=False)


def harmonize_anndata(
    adata: ad.AnnData,
    *,
    gene_panels_path: str | Path,
    alias_to_approved: Mapping[str, str] | None = None,
    n_subclusters: int = 2,
    random_state: int = 42,
) -> ad.AnnData:
    """Run canonical PersisterBench harmonization pipeline and verify full schema compliance."""
    out = (
        remap_hgnc_symbols(adata, alias_to_approved)
        if alias_to_approved is not None
        else adata.copy()
    )
    if out.n_vars == 0 or out.n_obs == 0:
        raise SchemaValidationError(
            [f"Harmonized AnnData must be non-empty, got shape={out.shape}."]
        )

    out.X = _coerce_raw_counts_to_int32_csr(out.X)
    out.layers["log1p_norm"] = compute_log1p_norm_layer(out.X, target_sum=1e4)
    out = annotate_var_from_gene_panels(out, gene_panels_path)

    # Isolate confirmed malignant Tier 3 cells before fitting control subclusters so non-malignant
    # TME cells never contaminate clinical control PCA centroids, while preserving non-Tier-3 rows.
    if "tier" in out.obs.columns and bool(
        (out.obs["tier"].astype(str) == "tier3_clinical_biopsy").any()
    ):
        if bool((out.obs["tier"].astype(str) == "tier3_clinical_biopsy").all()):
            out = isolate_confirmed_malignant(apply_tier3_malignant_gate(out))
        else:
            out = apply_tier3_malignant_gate(out)

    out = assign_matched_control_subclusters(
        out,
        n_clusters=n_subclusters,
        random_state=random_state,
    )

    validate_anndata(out)
    return out
