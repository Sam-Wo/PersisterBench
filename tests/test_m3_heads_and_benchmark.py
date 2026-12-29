# SPDX-License-Identifier: Apache-2.0
"""Milestone 3 tests for Tahoe-x1 heads, CellGemma decoding, and benchmark orchestration.

Runs strictly against `fixtures/mock_50cells_200genes.h5ad` (`mock_adata`) with zero
external large-file loads and zero warnings under `-W error`.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import polars as pl
import pytest

from persister_bench.adapters import (
    CellGemmaExpressionDecoder,
    CellGemmaSamplingConfig,
    FewShotCalibrationTriplet,
    MeanDeltaGlobalArtifact,
    PerturbationSpec,
    TahoeX1ConditionalFlowMatchingHead,
    TahoeX1LinearExpressionDecoder,
    TahoeX1RidgeHead,
    aggregate_subcluster_mixture_rollouts,
    build_pseudobulk_prompt,
    build_subcluster_mixture_prompts,
    build_tahoex1_conditioning_features,
    compute_ot_coupling,
    compute_pseudobulk_log1p,
    parse_residual_shift_tokens,
    parse_rollout_batch,
)
from persister_bench.baselines import GlobalMeanShiftBaseline
from persister_bench.benchmark import (
    MANDATORY_BASELINE_NAMES,
    run_condition_benchmark,
    summarize_leaderboard_wide,
)
from persister_bench.metrics import evaluate_celleval, evaluate_distributional_metrics
from persister_bench.schema import SchemaValidationError, validate_leaderboard_parquet

FORBIDDEN_CORE_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "composer",
        "mosaicml",
        "flash_attn",
        "arc_state",
        "state",
    }
)


def _dense_log1p(adata: ad.AnnData) -> np.ndarray:
    layer = adata.layers["log1p_norm"]
    return layer.toarray().astype(np.float32) if hasattr(layer, "toarray") else np.asarray(layer)


def test_core_package_strict_import_firewall() -> None:
    """Verify `src/persister_bench/` never imports torch, transformers, composer, or arc_state."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "persister_bench"
    py_files = sorted(src_root.rglob("*.py"))
    assert len(py_files) >= 10

    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in FORBIDDEN_CORE_IMPORTS, (
                        f"Forbidden import {alias.name!r} in {py_path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in FORBIDDEN_CORE_IMPORTS, (
                    f"Forbidden from-import {node.module!r} in {py_path}"
                )


def test_tahoex1_ridge_and_ot_cfm_heads_preserve_heterogeneity_without_leakage(
    mock_adata: ad.AnnData,
) -> None:
    """Test Tahoe-x1 conditioning, Ridge, OT-CFM, and expression decoder on A549 -> PC9."""
    train_adata = mock_adata[mock_adata.obs["patient_or_line_id"] == "A549"].copy()
    test_ctrl = mock_adata[mock_adata.obs["sample_id"] == "PC9_ctrl_d0"].copy()
    test_trt = mock_adata[mock_adata.obs["sample_id"] == "PC9_osi_d7"].copy()

    # Derive deterministic 16-d synthetic Tahoe-x1 embeddings strictly via training-only SVD basis
    x_train = _dense_log1p(train_adata)
    train_mean = x_train.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd((x_train - train_mean).astype(np.float64), full_matrices=False)
    proj_basis = vt[:12].T.astype(np.float32)  # (200, 12) fitted strictly on A549

    z_train = ((x_train - train_mean) @ proj_basis).astype(np.float32)
    z_test_ctrl = ((_dense_log1p(test_ctrl) - train_mean) @ proj_basis).astype(np.float32)

    train_ctrl_mask = (train_adata.obs["perturbation_type"] == "control").to_numpy()
    train_sm_mask = (train_adata.obs["perturbation_type"] == "small_molecule").to_numpy()

    z0_train = z_train[train_ctrl_mask]  # (4, 12)
    z1_train = z_train[train_sm_mask]  # (8, 12) unequal cardinality vs z0_train!
    sm_smiles = train_adata.obs.loc[train_sm_mask, "drug_smiles"].astype(str).tolist()
    sm_concs = train_adata.obs.loc[train_sm_mask, "concentration_um"].to_numpy(dtype=np.float64)

    query_smiles = str(test_trt.obs["drug_smiles"].iloc[0])
    query_conc = float(test_trt.obs["concentration_um"].iloc[0])

    # 1. Conditioning feature builder
    cond_feats = build_tahoex1_conditioning_features(z_test_ctrl, query_smiles, query_conc)
    assert cond_feats.shape == (test_ctrl.n_obs, 12 + 2048 + 1)
    assert cond_feats.dtype == np.float32
    assert np.isfinite(cond_feats).all()

    # Non-chemical fallback ("" SMILES + 0.0 uM)
    non_chem_feats = build_tahoex1_conditioning_features(z_test_ctrl[:2], "", 0.0)
    assert non_chem_feats.shape == (2, 2061)
    assert np.all(non_chem_feats[:, 12:2060] == 0.0)
    assert np.allclose(non_chem_feats[:, -1], -6.0)

    # 2. Backward-compatible TahoeX1RidgeHead + perturbation helper
    z0_matched_mean = np.repeat(z0_train.mean(axis=0, keepdims=True), z1_train.shape[0], axis=0)
    x_ridge_train = build_tahoex1_conditioning_features(z0_matched_mean, sm_smiles, sm_concs)
    ridge_head = TahoeX1RidgeHead(alpha=5.0).fit(
        x_ridge_train,
        z1_train,
        train_obs_names=train_adata.obs_names.tolist(),
    )
    z1_hat_ridge = ridge_head.predict(
        cond_feats,
        eval_obs_names=test_ctrl.obs_names.tolist(),
    )
    assert z1_hat_ridge.shape == (test_ctrl.n_obs, 12)
    assert z1_hat_ridge.dtype == np.float32

    # Leakage guard on TahoeX1RidgeHead
    with pytest.raises(ValueError, match="leakage"):
        ridge_head.predict(cond_feats[:1], eval_obs_names=[str(train_adata.obs_names[0])])

    # 3. OT coupling + TahoeX1ConditionalFlowMatchingHead (both orthogonal and PCA modes)
    ot_z0, ot_z1 = compute_ot_coupling(z0_train, z1_train, seed=42)
    assert ot_z0.shape == (8, 12)
    assert ot_z1.shape == (8, 12)

    for proj_mode in ("orthogonal", "pca"):
        cfm_head = TahoeX1ConditionalFlowMatchingHead(
            alpha=1.0,
            d_cond_proj=16,
            n_time_knots=10,
            n_rff_components=128,
            cond_projection=proj_mode,  # type: ignore[arg-type]
            seed=42,
        )
        cfm_head.fit(
            z0_train,
            z1_train,
            drug_smiles=sm_smiles,
            concentration_um=sm_concs.tolist(),
            control_group_ids=["A549"] * z0_train.shape[0],
            treated_group_ids=["A549"] * z1_train.shape[0],
            train_obs_names=train_adata.obs_names.tolist(),
        )

        vel_mid = cfm_head.evaluate_velocity(
            z_test_ctrl,
            0.5,
            drug_smiles=query_smiles,
            concentration_um=query_conc,
        )
        assert vel_mid.shape == (test_ctrl.n_obs, 12)
        assert vel_mid.dtype == np.float32

        z1_hat_cfm = cfm_head.predict(
            z_test_ctrl,
            drug_smiles=query_smiles,
            concentration_um=query_conc,
            n_steps=16,
            eval_obs_names=test_ctrl.obs_names.tolist(),
            eval_group_ids=["PC9"] * test_ctrl.n_obs,
        )
        assert z1_hat_cfm.shape == (test_ctrl.n_obs, 12)
        assert z1_hat_cfm.dtype == np.float32
        assert np.isfinite(z1_hat_cfm).all()
        # Verify OT-CFM preserves multi-cell variance across heterogeneous control cells
        assert np.all(z1_hat_cfm.std(axis=0) > 1e-4)

        with pytest.raises(ValueError, match="leakage"):
            cfm_head.predict(
                z_test_ctrl,
                drug_smiles=query_smiles,
                concentration_um=query_conc,
                eval_group_ids=["A549"] * test_ctrl.n_obs,
            )

    # 4. TahoeX1LinearExpressionDecoder strictly fitted on A549 training cells
    decoder = TahoeX1LinearExpressionDecoder(alpha=1.0).fit(
        z_train,
        x_train,
        train_obs_names=train_adata.obs_names.tolist(),
        train_group_ids=["A549"],
    )
    y_hat_cfm = decoder.decode(
        z1_hat_cfm,
        eval_obs_names=test_ctrl.obs_names.tolist(),
        eval_group_ids=["PC9"],
    )
    assert y_hat_cfm.shape == (test_ctrl.n_obs, mock_adata.n_vars)
    assert y_hat_cfm.dtype == np.float32
    assert float(y_hat_cfm.min()) >= 0.0
    assert float(y_hat_cfm.std(axis=0).max()) > 1e-3

    with pytest.raises(ValueError, match="leakage"):
        decoder.predict(z1_hat_cfm[:1], eval_obs_names=[str(train_adata.obs_names[0])])


def test_cellgemma_token_parser_and_few_shot_clinical_alignment(
    mock_adata: ad.AnnData,
) -> None:
    """Test rollout shift-token parsing, decoder pairing, and PT01 -> PT02 few-shot calibration."""
    gene_names = tuple(str(g) for g in mock_adata.var_names)
    g_idx = {sym: i for i, sym in enumerate(gene_names)}

    rollout = (
        "  +TACSTD2 -MKI67 +AXL +ABCB1 +UNKNOWN_FAKE_GENE -TACSTD2 malformed_token <turn|><eos>\n"
    )
    scores = parse_residual_shift_tokens(rollout, gene_names)
    assert scores.shape == (len(gene_names),)
    assert scores.dtype == np.float32
    assert float(scores.min()) >= -1.0 and float(scores.max()) <= 1.0
    # 4 accepted unique in-vocab tokens: +TACSTD2 (rank 0), -MKI67 (rank 1),
    # +AXL (rank 2), +ABCB1 (rank 3). Duplicate -TACSTD2 ignored (first occurrence wins).
    assert np.isclose(scores[g_idx["TACSTD2"]], 1.0)
    assert np.isclose(scores[g_idx["MKI67"]], -0.75)
    assert np.isclose(scores[g_idx["AXL"]], 0.50)
    assert np.isclose(scores[g_idx["ABCB1"]], 0.25)
    assert scores[g_idx["GAPDH"]] == 0.0

    # Decoder name mismatch check (AGENTS.md Rule 3)
    decoder = CellGemmaExpressionDecoder(gene_names, decoder_name="tahoe", residual_scale=1.2)
    wrong_artifact = MeanDeltaGlobalArtifact(
        decoder_name="10x_clinical_wrong",
        gene_deltas={"TACSTD2": 0.4},
    )
    with pytest.raises(ValueError, match="ExpressionDecoder mismatch"):
        decoder.decode(np.zeros(len(gene_names), dtype=np.float32), wrong_artifact, scores)

    # Tier 3 Clinical Cross-Assay Few-Shot Calibration:
    # Fit mean_delta_global on in vitro Parse Evercode A549 training data (simulating assay gap),
    # calibrate few-shot decoder on held-in clinical patient PT01 (`seen_calibration_only`),
    # and evaluate on strictly disjoint clinical patient PT02 (`strict_unseen_accession`).
    a549_train = mock_adata[mock_adata.obs["patient_or_line_id"] == "A549"].copy()
    ms_invitro = GlobalMeanShiftBaseline().fit(a549_train)
    # Exaggerate an uncalibrated cross-chemistry scale/offset mismatch in the stock artifact
    biased_deltas = {g: float(val) + 1.15 for g, val in ms_invitro.to_gene_delta_dict().items()}
    mean_delta_art = MeanDeltaGlobalArtifact(decoder_name="tahoe", gene_deltas=biased_deltas)

    pt01_pre = mock_adata[mock_adata.obs["sample_id"] == "PT01_pre"].copy()
    pt01_ontx = mock_adata[mock_adata.obs["sample_id"] == "PT01_ontx"].copy()
    pt02_pre = mock_adata[mock_adata.obs["sample_id"] == "PT02_pre"].copy()
    pt02_ontx = mock_adata[mock_adata.obs["sample_id"] == "PT02_ontx"].copy()

    clinical_rollouts = [
        "+TACSTD2 +ERBB3 +MET +CD274 +ABCB1 +ABCG2 +ABCC1 -MKI67 -TOP2A -PCNA <turn|>",
        "+TACSTD2 +ABCB1 +STAT3 +BCL2L1 +FOLR1 +CD276 -CDK1 -CCNB1 -MKI67 <turn|>",
    ]

    # Zero-shot evaluation on PT02
    zs_decoder = CellGemmaExpressionDecoder(
        gene_names,
        decoder_name="tahoe",
        residual_scale=2.2,
        shared_alpha=0.5,
        per_gene_alpha=3.0,
    )
    pt02_scores = parse_rollout_batch(clinical_rollouts, gene_names).mean(axis=0)
    y_pred_zs = zs_decoder.decode(pt02_pre, mean_delta_art, pt02_scores)
    assert y_pred_zs.shape == (pt02_pre.n_obs, mock_adata.n_vars)
    assert y_pred_zs.dtype == np.float32

    # Few-shot alignment strictly on PT01 clinical pair
    cal_triplet = FewShotCalibrationTriplet.from_anndata_pair(
        pt01_pre,
        pt01_ontx,
        mean_delta_global=mean_delta_art,
        rollout_texts_or_scores=clinical_rollouts,
    )
    fs_decoder = CellGemmaExpressionDecoder(
        gene_names,
        decoder_name="tahoe",
        residual_scale=2.2,
        shared_alpha=0.5,
        per_gene_alpha=3.0,
    ).fit_few_shot([cal_triplet])

    assert fs_decoder.is_few_shot_aligned_
    # Reject accidental evaluation on PT01 calibration biopsy
    with pytest.raises(ValueError, match="leakage"):
        fs_decoder.decode(pt01_pre, mean_delta_art, pt02_scores)

    y_pred_fs = fs_decoder.decode(pt02_pre, mean_delta_art, pt02_scores)
    assert y_pred_fs.shape == (pt02_pre.n_obs, mock_adata.n_vars)
    assert y_pred_fs.dtype == np.float32
    assert float(y_pred_fs.min()) >= 0.0

    ce_zs = evaluate_celleval(
        y_pred_zs,
        _dense_log1p(pt02_ontx),
        _dense_log1p(pt02_pre),
        adata_obs_context=pt02_ontx,
    )
    ce_fs = evaluate_celleval(
        y_pred_fs,
        _dense_log1p(pt02_ontx),
        _dense_log1p(pt02_pre),
        adata_obs_context=pt02_ontx,
    )
    assert ce_fs.mse < ce_zs.mse, (
        f"Expected Few-Shot clinical calibration to reduce PT02 MSE "
        f"(few_shot={ce_fs.mse:.4f} vs zero_shot={ce_zs.mse:.4f})."
    )


def test_cellgemma_mode_b_subcluster_mixture_beats_mode_a_on_bimodal_persister_recall(
    mock_adata: ad.AnnData,
) -> None:
    """Prove Mode B subcluster-mixture rollouts beat Mode A pseudobulk on Persister Recall@5%."""
    a549_train = mock_adata[mock_adata.obs["patient_or_line_id"] == "A549"].copy()
    pc9_ctrl = mock_adata[mock_adata.obs["sample_id"] == "PC9_ctrl_d0"].copy()
    pc9_osi_d7 = mock_adata[mock_adata.obs["sample_id"] == "PC9_osi_d7"].copy()

    gene_names = tuple(str(g) for g in mock_adata.var_names)
    ms_train = GlobalMeanShiftBaseline().fit(a549_train)
    mean_delta_art = MeanDeltaGlobalArtifact(
        decoder_name="tahoe",
        gene_deltas=ms_train.to_gene_delta_dict(),
    )
    pert_spec = PerturbationSpec.from_obs(pc9_osi_d7)
    sampling_cfg = CellGemmaSamplingConfig(n_rollouts=16)

    # Build Mode A (whole-sample) and Mode B (subcluster-mixture) prompt bundles
    bundle_mode_a = build_pseudobulk_prompt(
        pc9_ctrl,
        pert_spec,
        mean_delta_art,
        sampling_config=sampling_cfg,
    )
    bundle_mode_b = build_subcluster_mixture_prompts(
        pc9_ctrl,
        pert_spec,
        mean_delta_art,
        sampling_config=sampling_cfg,
    )
    assert bundle_mode_a.mode == "pseudobulk"
    assert bundle_mode_b.mode == "subcluster_mixture"
    assert len(bundle_mode_b.subcluster_prompts) == 2

    decoder = CellGemmaExpressionDecoder(gene_names, decoder_name="tahoe", residual_scale=2.4)

    # Mode A whole-sample pseudobulk rollouts reflect the 75%-dominated sensitive bulk
    bulk_rollouts = [
        "+TACSTD2 +ERBB3 +MET +CD274 +ABCB1 +ABCG2 -MKI67 -TOP2A -PCNA -CDK1 <turn|>"
        for _ in range(16)
    ]
    ctrl_pb_all = compute_pseudobulk_log1p(pc9_ctrl)
    mode_a_rollout_preds = decoder.decode_rollout_texts(
        ctrl_pb_all,
        mean_delta_art,
        bulk_rollouts,
    )
    # Reconstruct 12 cells from Mode A whole-sample rollouts
    y_pred_mode_a = aggregate_subcluster_mixture_rollouts(
        {"ALL": mode_a_rollout_preds},
        {"ALL": 1.0},
        total_cells=pc9_osi_d7.n_obs,
        seed=42,
    )

    # Mode B subcluster-specific rollouts: subcluster_1 primed pre-persisters induce DTP program
    dtp_genes_cycle = [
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
    ]
    dtp_persister_rollouts = []
    for r_idx in range(16):
        shifted_dtp = (
            dtp_genes_cycle[r_idx % len(dtp_genes_cycle) :]
            + dtp_genes_cycle[: r_idx % len(dtp_genes_cycle)]
        )
        tokens = " ".join(f"+{g}" for g in shifted_dtp) + " +AXL +ROR1 -MKI67 <turn|>"
        dtp_persister_rollouts.append(tokens)

    sub_preds: dict[str, np.ndarray] = {}
    sub_weights: dict[str, float] = {}
    for sub_p in bundle_mode_b.subcluster_prompts:
        cid = sub_p.subcluster_id
        sub_weights[cid] = sub_p.mixture_weight
        sub_slice = pc9_ctrl[pc9_ctrl.obs["baseline_subcluster"].astype(str) == cid]
        sub_ctrl_pb = compute_pseudobulk_log1p(sub_slice)
        rollouts_c = dtp_persister_rollouts if cid == "subcluster_1" else bulk_rollouts
        sub_preds[cid] = decoder.decode_rollout_texts(sub_ctrl_pb, mean_delta_art, rollouts_c)

    y_pred_mode_b = aggregate_subcluster_mixture_rollouts(
        sub_preds,
        sub_weights,
        total_cells=pc9_osi_d7.n_obs,
        seed=42,
    )
    assert y_pred_mode_a.shape == (pc9_osi_d7.n_obs, mock_adata.n_vars)
    assert y_pred_mode_b.shape == (pc9_osi_d7.n_obs, mock_adata.n_vars)
    assert y_pred_mode_b.dtype == np.float32

    dist_mode_a = evaluate_distributional_metrics(pc9_osi_d7, y_pred_mode_a, pc9_ctrl)
    dist_mode_b = evaluate_distributional_metrics(pc9_osi_d7, y_pred_mode_b, pc9_ctrl)

    assert dist_mode_b.persister_recall_at_5pct >= dist_mode_a.persister_recall_at_5pct + 0.45, (
        f"Expected Mode B Subcluster-Mixture Persister Recall@5% "
        f"({dist_mode_b.persister_recall_at_5pct:.3f}) to markedly exceed collapsed Mode A "
        f"({dist_mode_a.persister_recall_at_5pct:.3f})."
    )
    assert dist_mode_b.rbf_mmd < dist_mode_a.rbf_mmd
    assert dist_mode_b.sliced_wasserstein2 < dist_mode_a.sliced_wasserstein2


def test_run_condition_benchmark_and_cli_enforce_mandatory_baselines_and_parquet_schema(
    mock_adata: ad.AnnData,
    fixture_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test `run_condition_benchmark` and `scripts/run_benchmark.py` CLI end-to-end."""
    train_adata = mock_adata[mock_adata.obs["patient_or_line_id"] == "A549"].copy()
    test_ctrl = mock_adata[mock_adata.obs["sample_id"] == "PC9_ctrl_d0"].copy()
    test_trt = mock_adata[mock_adata.obs["sample_id"] == "PC9_osi_d7"].copy()

    # Stage disk-firewall external prediction artifacts (.npy and .h5ad) in tmp_path
    rng = np.random.default_rng(123)
    ctrl_dense = _dense_log1p(test_ctrl)
    true_dense = _dense_log1p(test_trt)

    pred_cellgemma = np.maximum(
        np.float32(0.0),
        0.5 * ctrl_dense.mean(axis=0, keepdims=True)
        + 0.5 * true_dense
        + rng.normal(0.0, 0.05, size=true_dense.shape).astype(np.float32),
    )
    npy_path = tmp_path / "cellgemma_subcluster_mixture.npy"
    np.save(npy_path, pred_cellgemma)

    pred_state_adata = ad.AnnData(
        X=np.zeros_like(true_dense, dtype=np.float32),
        obs=test_trt.obs.copy(),
        var=test_trt.var.copy(),
    )
    pred_state_adata.layers["log1p_norm"] = np.maximum(
        np.float32(0.0),
        0.3 * ctrl_dense.mean(axis=0, keepdims=True) + 0.7 * true_dense,
    ).astype(np.float32)
    h5ad_pred_path = tmp_path / "arc_state_plugin_pred.h5ad"
    pred_state_adata.write_h5ad(h5ad_pred_path)

    # 1. Direct Python API check
    lb_df = run_condition_benchmark(
        train_adata,
        test_ctrl,
        test_trt,
        external_predictions={
            "CellGemma-Subcluster-Mixture": npy_path,
            "Arc-STATE-SetTx": h5ad_pred_path,
        },
        n_bootstraps=25,
        seed=42,
        strict_disjoint_patients=True,
    )
    validate_leaderboard_parquet(lb_df)

    observed_models = lb_df["model_name"].unique(maintain_order=True).to_list()
    assert tuple(observed_models[:3]) == MANDATORY_BASELINE_NAMES
    assert "CellGemma-Subcluster-Mixture" in observed_models
    assert "Arc-STATE-SetTx" in observed_models

    expected_metrics = {
        "pearson_delta",
        "noise_corrected_pearson_delta",
        "mse",
        "directional_deg_recall",
        "rbf_mmd",
        "sliced_wasserstein2",
        "persister_recall_at_5pct",
        "surfaceome_precision_at_10",
        "surfaceome_precision_at_25",
        "surfaceome_precision_at_50",
        "resistance_escape_auroc",
    }
    assert set(lb_df["metric_name"].unique().to_list()) == expected_metrics

    # Shadowing a mandatory baseline name is strictly rejected
    with pytest.raises(ValueError, match="mandatory baseline"):
        run_condition_benchmark(
            train_adata,
            test_ctrl,
            test_trt,
            external_predictions={"Linear Ridge": npy_path},
            n_bootstraps=5,
        )

    # Train-to-test cell leakage is strictly rejected
    leaked_train = ad.concat([train_adata, test_ctrl[:1]], merge="same")
    with pytest.raises(ValueError, match="leakage"):
        run_condition_benchmark(leaked_train, test_ctrl, test_trt, n_bootstraps=5)

    # Tier 3 impure biopsy is strictly rejected
    pt02_pre = mock_adata[mock_adata.obs["sample_id"] == "PT02_pre"].copy()
    pt02_ontx = mock_adata[mock_adata.obs["sample_id"] == "PT02_ontx"].copy()
    impure_pt02 = pt02_ontx.copy()
    impure_pt02.obs["is_malignant_confirmed"] = [True, False]
    with pytest.raises(SchemaValidationError, match="purity"):
        run_condition_benchmark(train_adata, pt02_pre, impure_pt02, n_bootstraps=5)

    # 2. End-to-end CLI check (`scripts/run_benchmark.py`)
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark_cli", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    out_parquet = tmp_path / "m3_leaderboard.parquet"
    exit_code = cli_mod.main(
        [
            "--h5ad",
            str(fixture_path),
            "--train-lines",
            "A549",
            "--test-control-sample",
            "PC9_ctrl_d0",
            "--test-treated-sample",
            "PC9_osi_d7",
            "--pred-npy",
            f"CellGemma-Subcluster-Mixture={npy_path}",
            "--pred-npy",
            f"Arc-STATE-SetTx={h5ad_pred_path}",
            "--out-parquet",
            str(out_parquet),
            "--n-bootstraps",
            "20",
            "--seed",
            "42",
        ]
    )
    assert exit_code == 0
    assert out_parquet.exists()

    reloaded_df = pl.read_parquet(out_parquet)
    validate_leaderboard_parquet(reloaded_df)
    wide_df = summarize_leaderboard_wide(reloaded_df)
    assert tuple(wide_df["model_name"].to_list()[:3]) == MANDATORY_BASELINE_NAMES

    captured = capsys.readouterr()
    for mandatory_name in MANDATORY_BASELINE_NAMES:
        assert mandatory_name in captured.out
