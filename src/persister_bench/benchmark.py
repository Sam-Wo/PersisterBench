# SPDX-License-Identifier: Apache-2.0
"""Mandatory-baseline benchmark & standardized leaderboard orchestrator (SPEC.md Sections 5 & 6).

Enforces AGENTS.md Rule 2 (strict disk-artifact firewall for external model runners) and
Rule 3 (simultaneous computation of `Identity (No-Change)`, `Global Mean-Shift`, and
`Linear Ridge` on the exact same cell splits, zero train-to-test leakage, and Tier 3
clinical biopsy malignant purity).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import duckdb
import numpy as np
import polars as pl
import scipy.sparse as sp

from persister_bench.baselines import (
    GlobalMeanShiftBaseline,
    IdentityBaseline,
    RidgeContextProbe,
)
from persister_bench.metrics import (
    DEFAULT_DTP_MARKERS,
    build_leaderboard_frame,
    compute_persister_recall_at_5pct,
    compute_rbf_mmd,
    compute_resistance_escape_auroc,
    compute_sliced_wasserstein2,
    compute_surfaceome_precision_at_k,
    evaluate_celleval,
    evaluate_distributional_metrics,
    evaluate_pharmacology_metrics,
    project_pca_plus_dtp_space,
)
from persister_bench.schema import (
    assert_tier3_malignant_purity,
    validate_anndata,
    validate_leaderboard_parquet,
)

MANDATORY_BASELINE_NAMES: tuple[str, str, str] = (
    "Identity (No-Change)",
    "Global Mean-Shift",
    "Linear Ridge",
)

ExternalPredictionInput = np.ndarray | sp.spmatrix | ad.AnnData | str | Path


def _extract_dense_float32(adata: ad.AnnData, *, layer: str = "log1p_norm") -> np.ndarray:
    """Extract dense `(N, G)` float32 expression matrix from `adata.layers[layer]`."""
    if layer not in adata.layers:
        raise KeyError(f"AnnData is missing required layer {layer!r}.")
    mat = adata.layers[layer]
    arr = mat.toarray() if sp.issparse(mat) else np.asarray(mat)
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim != 2 or out.shape != adata.shape:
        raise ValueError(f"Expected 2D matrix of shape {adata.shape}, got {out.shape}.")
    if not np.isfinite(out).all():
        raise ValueError(f"adata.layers[{layer!r}] contains NaN or infinite values.")
    return out


def load_external_prediction_matrix(
    artifact: ExternalPredictionInput,
    *,
    expected_var_names: Sequence[str],
    layer: str = "log1p_norm",
    allow_tier3_microenvironment: bool = False,
) -> np.ndarray:
    """Load and validate an external runner's prediction matrix across the disk-artifact firewall.

    Accepts `.npy` paths, `.h5ad` paths, in-memory `np.ndarray`, `scipy.sparse` matrices,
    or `anndata.AnnData` objects produced by `runners/cellgemma/`, `runners/tahoex1/`, or
    `runners/plugin_arc_state/`.
    """
    n_genes = len(expected_var_names)
    expected_tuple = tuple(str(g) for g in expected_var_names)

    if isinstance(artifact, str | Path):
        path = Path(artifact)
        if not path.exists():
            raise FileNotFoundError(f"External prediction artifact not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".npy":
            raw = np.load(path, allow_pickle=False)
            mat = np.asarray(raw, dtype=np.float32)
        elif suffix == ".h5ad":
            pred_adata = ad.read_h5ad(path)
            if "tier" in pred_adata.obs.columns and "is_malignant_confirmed" in pred_adata.obs:
                assert_tier3_malignant_purity(
                    pred_adata,
                    allow_microenvironment_control=allow_tier3_microenvironment,
                )
            if tuple(str(g) for g in pred_adata.var_names) != expected_tuple:
                raise ValueError(
                    f"External .h5ad {path} var_names do not match evaluation var_names."
                )
            raw_layer = pred_adata.layers[layer] if layer in pred_adata.layers else pred_adata.X
            if raw_layer is None:
                raise ValueError(f"External .h5ad {path} contains neither layer {layer!r} nor .X.")
            arr = raw_layer.toarray() if sp.issparse(raw_layer) else np.asarray(raw_layer)
            mat = np.asarray(arr, dtype=np.float32)
        else:
            raise ValueError(
                f"Unsupported external prediction file extension {suffix!r} for {path}; "
                "expected '.npy' or '.h5ad'."
            )
    elif isinstance(artifact, ad.AnnData):
        if "tier" in artifact.obs.columns and "is_malignant_confirmed" in artifact.obs.columns:
            assert_tier3_malignant_purity(
                artifact,
                allow_microenvironment_control=allow_tier3_microenvironment,
            )
        if tuple(str(g) for g in artifact.var_names) != expected_tuple:
            raise ValueError("External AnnData var_names do not match evaluation var_names.")
        raw_layer = artifact.layers[layer] if layer in artifact.layers else artifact.X
        if raw_layer is None:
            raise ValueError(f"External AnnData contains neither layer {layer!r} nor .X.")
        arr = raw_layer.toarray() if sp.issparse(raw_layer) else np.asarray(raw_layer)
        mat = np.asarray(arr, dtype=np.float32)
    else:
        arr = artifact.toarray() if sp.issparse(artifact) else np.asarray(artifact)
        mat = np.asarray(arr, dtype=np.float32)

    if mat.ndim == 1:
        mat = mat[np.newaxis, :]
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] != n_genes:
        raise ValueError(
            f"External prediction matrix must have shape (N >= 1, {n_genes}), got {mat.shape}."
        )
    if not np.isfinite(mat).all():
        raise ValueError("External prediction matrix contains NaN or infinite values.")
    if (mat < -1e-5).any():
        raise ValueError(
            "External prediction matrix contains negative values; expected non-negative log1p_norm."
        )
    return np.maximum(np.float32(0.0), mat).astype(np.float32, copy=False)


def _fast_pearsonr_1d(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Fast 1D Pearson correlation matching `wrapper_celleval._safe_pearsonr`."""
    if np.allclose(vec_a, vec_b, rtol=1e-12, atol=1e-12):
        return 1.0
    a_c = vec_a - vec_a.mean()
    b_c = vec_b - vec_b.mean()
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(float(np.dot(a_c, b_c) / denom), -1.0, 1.0))


def _extract_single_obs_field(obs_df: Any, col: str, *, label: str) -> str:
    vals = obs_df[col].astype(str).unique().tolist()
    if len(vals) != 1:
        raise ValueError(f"Expected homogeneous {col!r} in {label}, got {vals}.")
    return str(vals[0])


def _evaluate_all_metrics_for_prediction(
    pred_mat: np.ndarray,
    *,
    test_control_adata: ad.AnnData,
    test_treated_true_adata: ad.AnnData,
    ctrl_mat: np.ndarray,
    true_mat: np.ndarray,
    dtp_mask: np.ndarray,
    surf_mask: np.ndarray,
    esc_mask: np.ndarray,
    surfaceome_ks: tuple[int, ...],
    top_n_degs: int,
    n_bootstraps: int,
    ci: float,
    seed: int,
    allow_tier3_microenvironment: bool,
) -> list[tuple[str, float, float, float]]:
    """Compute exact full-split point metrics and bootstrap 95% CIs across all 3 pillars."""
    celleval = evaluate_celleval(
        pred_mat,
        true_mat,
        ctrl_mat,
        adata_obs_context=test_treated_true_adata,
        allow_tier3_microenvironment=allow_tier3_microenvironment,
        top_n_degs=top_n_degs,
        seed=seed,
    )
    distrib = evaluate_distributional_metrics(
        test_treated_true_adata,
        pred_mat,
        test_control_adata,
        seed=seed,
        allow_tier3_microenvironment=allow_tier3_microenvironment,
    )
    pharm = evaluate_pharmacology_metrics(
        test_treated_true_adata,
        pred_mat,
        test_control_adata,
        ks=surfaceome_ks,
        allow_tier3_microenvironment=allow_tier3_microenvironment,
    )

    point_metrics: list[tuple[str, float]] = [
        ("pearson_delta", celleval.pearson_delta),
        ("noise_corrected_pearson_delta", celleval.noise_corrected_pearson_delta),
        ("mse", celleval.mse),
        ("directional_deg_recall", celleval.directional_deg_recall),
        ("rbf_mmd", distrib.rbf_mmd),
        ("sliced_wasserstein2", distrib.sliced_wasserstein2),
        ("persister_recall_at_5pct", distrib.persister_recall_at_5pct),
    ]
    for k in surfaceome_ks:
        point_metrics.append((f"surfaceome_precision_at_{k}", pharm.surfaceome_precision_at_k[k]))
    point_metrics.append(("resistance_escape_auroc", pharm.resistance_escape_auroc))

    if n_bootstraps <= 1:
        return [(m_name, val, val, val) for m_name, val in point_metrics]

    boot_samples: dict[str, list[float]] = {m_name: [] for m_name, _ in point_metrics}
    rng = np.random.default_rng(seed)
    n_pred = pred_mat.shape[0]
    n_true = true_mat.shape[0]
    n_ctrl = ctrl_mat.shape[0]

    pred_64 = pred_mat.astype(np.float64, copy=False)
    true_64 = true_mat.astype(np.float64, copy=False)
    ctrl_64 = ctrl_mat.astype(np.float64, copy=False)

    # Fit the top-50 PC + DTP coordinate subspace once across the evaluated condition
    # rather than re-running full-genome SVD inside every bootstrap replicate.
    p_proj_full, t_proj_full = project_pca_plus_dtp_space(
        pred_64,
        true_64,
        dtp_gene_mask=dtp_mask,
        max_pcs=50,
    )

    # Pre-slice panel submatrices once outside the bootstrap loop so we never
    # allocate/copy full (N, 25000) genome matrices inside each bootstrap replicate.
    pred_dtp = pred_64[:, dtp_mask]
    true_dtp = true_64[:, dtp_mask]
    ctrl_dtp = ctrl_64[:, dtp_mask]
    all_dtp = np.ones(pred_dtp.shape[1], dtype=bool)

    pred_surf = pred_64[:, surf_mask]
    true_surf = true_64[:, surf_mask]
    ctrl_surf = ctrl_64[:, surf_mask]
    all_surf = np.ones(pred_surf.shape[1], dtype=bool)

    pred_esc = pred_64[:, esc_mask]
    true_esc = true_64[:, esc_mask]
    ctrl_esc = ctrl_64[:, esc_mask]
    all_esc = np.ones(pred_esc.shape[1], dtype=bool)

    n_genes = true_64.shape[1]
    k_deg = min(int(top_n_degs), n_genes)

    for b_idx in range(n_bootstraps):
        p_idx = rng.integers(0, n_pred, size=n_pred)
        t_idx = rng.integers(0, n_true, size=n_true)
        c_idx = rng.integers(0, n_ctrl, size=n_ctrl)

        w_p = np.bincount(p_idx, minlength=n_pred).astype(np.float64) / float(n_pred)
        w_t = np.bincount(t_idx, minlength=n_true).astype(np.float64) / float(n_true)
        w_c = np.bincount(c_idx, minlength=n_ctrl).astype(np.float64) / float(n_ctrl)

        p_mean = w_p @ pred_64
        t_mean = w_t @ true_64
        c_mean = w_c @ ctrl_64

        delta_pred = p_mean - c_mean
        delta_true = t_mean - c_mean
        r_b = _fast_pearsonr_1d(delta_pred, delta_true)

        if n_true >= 4:
            rng_ce = np.random.default_rng(seed + b_idx + 1)
            half = n_true // 2
            split_corrs: list[float] = []
            for _ in range(4):
                perm = rng_ce.permutation(n_true)
                wa = np.bincount(t_idx[perm[:half]], minlength=n_true).astype(np.float64) / float(
                    half
                )
                wb = np.bincount(t_idx[perm[half:]], minlength=n_true).astype(np.float64) / float(
                    n_true - half
                )
                split_corrs.append(_fast_pearsonr_1d(wa @ true_64 - c_mean, wb @ true_64 - c_mean))
            ceil_b = float(np.clip(float(np.mean(split_corrs)), 1e-3, 1.0))
        else:
            ceil_b = 1.0

        nc_r_b = float(np.clip(r_b / np.sqrt(ceil_b), -1.0, 1.0))
        mse_b = float(np.mean((p_mean - t_mean) ** 2))

        true_ranked = np.argsort(-np.abs(delta_true), kind="mergesort")[:k_deg]
        active_degs = [int(i) for i in true_ranked if abs(delta_true[i]) > 1e-12]
        if not active_degs:
            deg_rec_b = 1.0 if np.allclose(delta_pred, 0.0, atol=1e-12) else 0.0
        else:
            pred_top = set(np.argsort(-np.abs(delta_pred), kind="mergesort")[:k_deg].tolist())
            hits = sum(
                1
                for i in active_degs
                if i in pred_top and np.sign(delta_pred[i]) == np.sign(delta_true[i])
            )
            deg_rec_b = float(hits) / float(len(active_degs))

        boot_samples["pearson_delta"].append(r_b)
        boot_samples["noise_corrected_pearson_delta"].append(nc_r_b)
        boot_samples["mse"].append(mse_b)
        boot_samples["directional_deg_recall"].append(deg_rec_b)

        p_proj_b = p_proj_full[p_idx]
        t_proj_b = t_proj_full[t_idx]
        boot_samples["rbf_mmd"].append(compute_rbf_mmd(p_proj_b, t_proj_b))
        boot_samples["sliced_wasserstein2"].append(
            compute_sliced_wasserstein2(
                p_proj_b,
                t_proj_b,
                n_projections=64,
                seed=seed + b_idx + 1,
            )
        )
        boot_samples["persister_recall_at_5pct"].append(
            compute_persister_recall_at_5pct(
                pred_dtp[p_idx], true_dtp[t_idx], ctrl_dtp[c_idx], all_dtp
            )
        )

        surf_b = compute_surfaceome_precision_at_k(
            pred_surf[p_idx],
            true_surf[t_idx],
            ctrl_surf[c_idx],
            all_surf,
            ks=surfaceome_ks,
        )
        for k in surfaceome_ks:
            boot_samples[f"surfaceome_precision_at_{k}"].append(surf_b[k])

        boot_samples["resistance_escape_auroc"].append(
            compute_resistance_escape_auroc(
                pred_esc[p_idx], true_esc[t_idx], ctrl_esc[c_idx], all_esc
            )
        )

    alpha = 0.5 * (1.0 - ci)
    summarized: list[tuple[str, float, float, float]] = []
    for m_name, point_val in point_metrics:
        if not np.isfinite(point_val):
            summarized.append((m_name, float("nan"), float("nan"), float("nan")))
            continue
        arr_b = np.asarray(boot_samples[m_name], dtype=np.float64)
        valid_b = arr_b[np.isfinite(arr_b)]
        if valid_b.size == 0:
            summarized.append((m_name, point_val, point_val, point_val))
        else:
            lo = float(np.quantile(valid_b, alpha))
            hi = float(np.quantile(valid_b, 1.0 - alpha))
            summarized.append((m_name, point_val, min(lo, point_val), max(hi, point_val)))

    return summarized


def run_condition_benchmark(
    train_adata: ad.AnnData,
    test_control_adata: ad.AnnData,
    test_treated_true_adata: ad.AnnData,
    *,
    external_predictions: Mapping[str, ExternalPredictionInput] | None = None,
    n_bootstraps: int = 100,
    ci: float = 0.95,
    seed: int = 42,
    strict_disjoint_patients: bool = False,
    check_normalization_sum: bool = True,
    allow_tier3_microenvironment: bool = False,
    surfaceome_ks: Sequence[int] = (10, 25, 50),
    top_n_degs: int = 20,
) -> pl.DataFrame:
    """Fit all 3 mandatory baselines on `train_adata` and benchmark alongside external models.

    Enforces:
    1. Canonical AnnData schema & Tier 3 clinical malignant purity (`validate_anndata`,
       `assert_tier3_malignant_purity`).
    2. Zero train-to-test cell overlap (`obs_names` strictly disjoint across `train_adata`,
       `test_control_adata`, and `test_treated_true_adata`).
    3. Mandatory inclusion of `"Identity (No-Change)"`, `"Global Mean-Shift"`, and
       `"Linear Ridge"` (`RidgeContextProbe`) fitted strictly on `train_adata` (AGENTS.md Rule 3).
    4. Standardized `.parquet`-ready Polars leaderboard validated by `validate_leaderboard_parquet`.
    """
    if n_bootstraps < 1:
        raise ValueError(f"n_bootstraps must be >= 1, got {n_bootstraps}.")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be strictly in (0, 1), got {ci}.")
    ks_tuple = tuple(int(k) for k in surfaceome_ks)
    if not ks_tuple or any(k < 1 for k in ks_tuple):
        raise ValueError(f"surfaceome_ks must be positive integers, got {surfaceome_ks!r}.")

    for split_name, split_adata in (
        ("train_adata", train_adata),
        ("test_control_adata", test_control_adata),
        ("test_treated_true_adata", test_treated_true_adata),
    ):
        validate_anndata(
            split_adata,
            check_normalization_sum=check_normalization_sum,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        assert_tier3_malignant_purity(
            split_adata,
            allow_microenvironment_control=allow_tier3_microenvironment,
        )
        if split_adata.n_obs == 0:
            raise ValueError(f"{split_name} must contain at least 1 cell.")

    train_vars = tuple(str(g) for g in train_adata.var_names)
    if tuple(str(g) for g in test_control_adata.var_names) != train_vars:
        raise ValueError("test_control_adata.var_names do not match train_adata.var_names.")
    if tuple(str(g) for g in test_treated_true_adata.var_names) != train_vars:
        raise ValueError("test_treated_true_adata.var_names do not match train_adata.var_names.")

    # Strict disjointness across train, test_control, and test_treated_true
    train_obs_set = frozenset(str(c) for c in train_adata.obs_names)
    ctrl_obs_set = frozenset(str(c) for c in test_control_adata.obs_names)
    true_obs_set = frozenset(str(c) for c in test_treated_true_adata.obs_names)

    overlap_train_ctrl = train_obs_set & ctrl_obs_set
    if overlap_train_ctrl:
        raise ValueError(
            f"Train-to-test_control cell leakage detected: {sorted(overlap_train_ctrl)[:5]}."
        )
    overlap_train_true = train_obs_set & true_obs_set
    if overlap_train_true:
        raise ValueError(
            f"Train-to-test_treated cell leakage detected: {sorted(overlap_train_true)[:5]}."
        )
    overlap_ctrl_true = ctrl_obs_set & true_obs_set
    if overlap_ctrl_true:
        raise ValueError(
            f"test_control_adata and test_treated_true_adata share overlapping obs_names: "
            f"{sorted(overlap_ctrl_true)[:5]}."
        )

    if strict_disjoint_patients:
        train_pids = set(train_adata.obs["patient_or_line_id"].astype(str).unique())
        test_pids = set(test_control_adata.obs["patient_or_line_id"].astype(str).unique()) | set(
            test_treated_true_adata.obs["patient_or_line_id"].astype(str).unique()
        )
        p_overlap = train_pids & test_pids
        if p_overlap:
            raise ValueError(f"Train-to-test patient/line leakage detected: {sorted(p_overlap)}.")

    # Validate perturbation roles of test control vs test treated splits
    ctrl_perts = set(test_control_adata.obs["perturbation_type"].astype(str).unique())
    if ctrl_perts != {"control"}:
        raise ValueError(
            f"test_control_adata must contain strictly 'control' cells, got {sorted(ctrl_perts)}."
        )
    true_perts = set(test_treated_true_adata.obs["perturbation_type"].astype(str).unique())
    if "control" in true_perts:
        raise ValueError("test_treated_true_adata must not contain 'control' cells.")

    dataset_id = _extract_single_obs_field(
        test_treated_true_adata.obs, "dataset_id", label="test_treated_true_adata"
    )
    tier = _extract_single_obs_field(
        test_treated_true_adata.obs, "tier", label="test_treated_true_adata"
    )
    leakage_status = _extract_single_obs_field(
        test_treated_true_adata.obs, "leakage_status", label="test_treated_true_adata"
    )
    drug_name = _extract_single_obs_field(
        test_treated_true_adata.obs, "drug_name", label="test_treated_true_adata"
    )
    drug_smiles = _extract_single_obs_field(
        test_treated_true_adata.obs, "drug_smiles", label="test_treated_true_adata"
    )
    conc_arr = test_treated_true_adata.obs["concentration_um"].to_numpy(dtype=np.float64)
    if not np.allclose(conc_arr, conc_arr[0], rtol=0.0, atol=1e-12):
        raise ValueError(
            "Expected homogeneous concentration_um across test_treated_true_adata condition."
        )
    concentration_um = float(conc_arr[0])

    # Check external_predictions keys never shadow mandatory baselines
    if external_predictions is not None:
        reserved = set(MANDATORY_BASELINE_NAMES)
        for ext_name in external_predictions:
            if not isinstance(ext_name, str) or not ext_name.strip():
                raise ValueError("External model names must be non-empty strings.")
            if ext_name in reserved:
                raise ValueError(
                    f"external_predictions cannot override mandatory baseline {ext_name!r}."
                )

    # Fit & predict all 3 mandatory baselines strictly on train_adata
    identity_pred = (
        IdentityBaseline(
            check_normalization_sum=check_normalization_sum,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        .fit(train_adata)
        .predict(
            test_control_adata,
            strict_disjoint=True,
            strict_disjoint_patients=strict_disjoint_patients,
        )
    )

    mean_shift_pred = (
        GlobalMeanShiftBaseline(
            check_normalization_sum=check_normalization_sum,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        .fit(train_adata)
        .predict(
            test_control_adata,
            drug_name=drug_name,
            strict_disjoint=True,
            strict_disjoint_patients=strict_disjoint_patients,
        )
    )

    ridge_pred = (
        RidgeContextProbe(
            seed=seed,
            check_normalization_sum=check_normalization_sum,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        .fit(train_adata)
        .predict(
            test_control_adata,
            drug_smiles=drug_smiles,
            concentration_um=concentration_um,
            strict_disjoint=True,
            strict_disjoint_patients=strict_disjoint_patients,
        )
    )

    ordered_predictions: list[tuple[str, np.ndarray]] = [
        (MANDATORY_BASELINE_NAMES[0], identity_pred),
        (MANDATORY_BASELINE_NAMES[1], mean_shift_pred),
        (MANDATORY_BASELINE_NAMES[2], ridge_pred),
    ]

    if external_predictions is not None:
        for ext_name, ext_artifact in external_predictions.items():
            ext_mat = load_external_prediction_matrix(
                ext_artifact,
                expected_var_names=train_vars,
                allow_tier3_microenvironment=allow_tier3_microenvironment,
            )
            ordered_predictions.append((ext_name, ext_mat))

    ctrl_mat = _extract_dense_float32(test_control_adata)
    true_mat = _extract_dense_float32(test_treated_true_adata)
    dtp_set = set(DEFAULT_DTP_MARKERS)
    dtp_mask = np.array([sym in dtp_set for sym in train_vars], dtype=bool)
    surf_mask = test_treated_true_adata.var["is_surfaceome"].to_numpy(dtype=bool)
    esc_mask = test_treated_true_adata.var["is_efflux_or_bypass"].to_numpy(dtype=bool)

    records: list[dict[str, Any]] = []
    for model_idx, (model_name, pred_mat) in enumerate(ordered_predictions):
        metric_rows = _evaluate_all_metrics_for_prediction(
            pred_mat,
            test_control_adata=test_control_adata,
            test_treated_true_adata=test_treated_true_adata,
            ctrl_mat=ctrl_mat,
            true_mat=true_mat,
            dtp_mask=dtp_mask,
            surf_mask=surf_mask,
            esc_mask=esc_mask,
            surfaceome_ks=ks_tuple,
            top_n_degs=top_n_degs,
            n_bootstraps=n_bootstraps,
            ci=ci,
            seed=seed + model_idx * 1009,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        for metric_name, val, lo, hi in metric_rows:
            records.append(
                {
                    "dataset_id": dataset_id,
                    "tier": tier,
                    "leakage_status": leakage_status,
                    "model_name": model_name,
                    "metric_name": metric_name,
                    "metric_value": val,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )

    leaderboard_df = build_leaderboard_frame(records, n_boot=n_bootstraps, ci=ci, seed=seed)
    validate_leaderboard_parquet(leaderboard_df)
    return leaderboard_df


def summarize_leaderboard_wide(leaderboard_df: pl.DataFrame) -> pl.DataFrame:
    """Pivot a standardized leaderboard via DuckDB with the 3 mandatory baselines always first."""
    validate_leaderboard_parquet(leaderboard_df)
    selected = leaderboard_df.select(
        [
            "dataset_id",
            "tier",
            "leakage_status",
            "model_name",
            "metric_name",
            "metric_value",
            "ci95_low",
            "ci95_high",
        ]
    )
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TEMP TABLE lb_records (
                dataset_id VARCHAR,
                tier VARCHAR,
                leakage_status VARCHAR,
                model_name VARCHAR,
                metric_name VARCHAR,
                metric_value DOUBLE,
                ci95_low DOUBLE,
                ci95_high DOUBLE
            )
            """
        )
        if selected.height > 0:
            con.executemany(
                "INSERT INTO lb_records VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                selected.rows(),
            )
        cur = con.execute(
            """
            SELECT
                dataset_id,
                tier,
                leakage_status,
                model_name,
                MAX(CASE WHEN metric_name = 'pearson_delta' THEN metric_value END)
                    AS pearson_delta,
                MAX(CASE WHEN metric_name = 'mse' THEN metric_value END)
                    AS mse,
                MAX(CASE WHEN metric_name = 'rbf_mmd' THEN metric_value END)
                    AS rbf_mmd,
                MAX(CASE WHEN metric_name = 'sliced_wasserstein2' THEN metric_value END)
                    AS sliced_w2,
                MAX(CASE WHEN metric_name = 'persister_recall_at_5pct' THEN metric_value END)
                    AS persister_recall_5pct,
                MAX(CASE WHEN metric_name = 'surfaceome_precision_at_10' THEN metric_value END)
                    AS surf_p_at_10,
                MAX(CASE WHEN metric_name = 'resistance_escape_auroc' THEN metric_value END)
                    AS escape_auroc
            FROM lb_records
            GROUP BY dataset_id, tier, leakage_status, model_name
            ORDER BY
                CASE model_name
                    WHEN 'Identity (No-Change)' THEN 1
                    WHEN 'Global Mean-Shift' THEN 2
                    WHEN 'Linear Ridge' THEN 3
                    ELSE 4
                END,
                model_name
            """
        )
        rows = cur.fetchall()
    finally:
        con.close()

    wide_schema = {
        "dataset_id": pl.String,
        "tier": pl.String,
        "leakage_status": pl.String,
        "model_name": pl.String,
        "pearson_delta": pl.Float64,
        "mse": pl.Float64,
        "rbf_mmd": pl.Float64,
        "sliced_w2": pl.Float64,
        "persister_recall_5pct": pl.Float64,
        "surf_p_at_10": pl.Float64,
        "escape_auroc": pl.Float64,
    }
    return pl.DataFrame(rows, schema=wide_schema, orient="row")


__all__ = [
    "ExternalPredictionInput",
    "MANDATORY_BASELINE_NAMES",
    "load_external_prediction_matrix",
    "run_condition_benchmark",
    "summarize_leaderboard_wide",
]
