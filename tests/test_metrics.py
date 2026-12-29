"""Unit tests for PersisterBench evaluation pillars (SPEC.md Section 6).

Runs strictly against the synthetic 50x200 fixture (`mock_adata`).
"""

from __future__ import annotations

import math

import anndata as ad
import numpy as np
import pytest

from persister_bench.metrics import (
    DEFAULT_DTP_MARKERS,
    CellEvalMetrics,
    DistributionalMetrics,
    PharmacologyMetrics,
    bootstrap_metric_ci,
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
from persister_bench.schema import SchemaValidationError, validate_leaderboard_parquet


def _split_sample(adata: ad.AnnData, sample_id: str) -> ad.AnnData:
    mask = (adata.obs["sample_id"].astype(str) == sample_id).to_numpy()
    return adata[mask].copy()


class TestDistributionalMetrics:
    """Tests for RBF-MMD, Sliced Wasserstein-2, and Persister Recall@5%."""

    def test_mmd_and_sw2_identity_symmetry_and_unequal_counts(self, mock_adata: ad.AnnData) -> None:
        ctrl = _split_sample(mock_adata, "PC9_ctrl_d0")
        osi = _split_sample(mock_adata, "PC9_osi_d7")

        x_ctrl = ctrl.layers["log1p_norm"]
        x_osi = osi.layers["log1p_norm"]

        # Exact zero on identical empirical distributions (including sparse input)
        assert compute_rbf_mmd(x_osi, x_osi) == pytest.approx(0.0, abs=1e-7)
        assert compute_sliced_wasserstein2(x_osi, x_osi) == pytest.approx(0.0, abs=1e-7)

        # Symmetry and unequal cell counts (8 control cells vs 12 treated cells)
        mmd_ab = compute_rbf_mmd(x_ctrl, x_osi)
        mmd_ba = compute_rbf_mmd(x_osi, x_ctrl)
        assert mmd_ab > 0.0
        assert mmd_ab == pytest.approx(mmd_ba, abs=1e-12)

        sw2_ab = compute_sliced_wasserstein2(x_ctrl, x_osi, n_projections=256, seed=17)
        sw2_ba = compute_sliced_wasserstein2(x_osi, x_ctrl, n_projections=256, seed=17)
        assert sw2_ab > 0.0
        assert sw2_ab == pytest.approx(sw2_ba, abs=1e-12)

        # Exact empirical quantile invariance when duplicating every cell (24 vs 12 cells)
        x_osi_dense = x_osi.toarray()
        x_osi_doubled = np.vstack([x_osi_dense, x_osi_dense])
        assert compute_sliced_wasserstein2(x_osi_doubled, x_osi_dense) == pytest.approx(
            0.0, abs=1e-7
        )
        assert compute_rbf_mmd(x_osi_doubled, x_osi_dense) == pytest.approx(0.0, abs=1e-7)

    def test_bimodal_dtp_collapse_penalized_by_mmd_sw2_and_persister_recall(
        self, mock_adata: ad.AnnData
    ) -> None:
        ctrl = _split_sample(mock_adata, "PC9_ctrl_d0")
        osi = _split_sample(mock_adata, "PC9_osi_d7")

        dtp_set = set(DEFAULT_DTP_MARKERS)
        dtp_mask = np.array([g in dtp_set for g in osi.var_names], dtype=bool)
        assert int(dtp_mask.sum()) == 15

        y_ctrl = ctrl.layers["log1p_norm"].toarray()
        y_true = osi.layers["log1p_norm"].toarray()

        # Dying-bulk-only subset & DTP-blind bulk collapse (omitting subcluster_1 DTP)
        dying_mask = (osi.obs["baseline_subcluster"].astype(str) == "subcluster_0").to_numpy()
        assert int(dying_mask.sum()) == 11
        y_dying_only = y_true[dying_mask]
        y_dying_mean_collapsed = np.repeat(
            y_dying_only.mean(axis=0, keepdims=True), repeats=y_true.shape[0], axis=0
        )
        y_whole_pseudobulk_collapsed = np.repeat(
            y_true.mean(axis=0, keepdims=True), repeats=y_true.shape[0], axis=0
        )

        # Construct bimodal-preserving noisy prediction (small perturbation around y_true)
        rng = np.random.default_rng(123)
        y_bimodal_noisy = np.clip(y_true + rng.normal(0.0, 0.03, size=y_true.shape), 0.0, None)

        # Project into top-50 PC + explicit DTP-signature space
        oracle_proj, true_proj = project_pca_plus_dtp_space(
            y_true, y_true, dtp_gene_mask=dtp_mask, max_pcs=50
        )
        assert oracle_proj.shape == (12, min(50, 12, 200) + 15)

        dying_subset_proj, _ = project_pca_plus_dtp_space(
            y_dying_only, y_true, dtp_gene_mask=dtp_mask, max_pcs=50
        )
        dying_collapsed_proj, _ = project_pca_plus_dtp_space(
            y_dying_mean_collapsed, y_true, dtp_gene_mask=dtp_mask, max_pcs=50
        )
        bimodal_noisy_proj, _ = project_pca_plus_dtp_space(
            y_bimodal_noisy, y_true, dtp_gene_mask=dtp_mask, max_pcs=50
        )

        # Oracle achieves 0.0 distance; bimodal survivor model beats dying-bulk collapse
        assert compute_rbf_mmd(oracle_proj, true_proj) == pytest.approx(0.0, abs=1e-7)
        assert compute_sliced_wasserstein2(oracle_proj, true_proj) == pytest.approx(0.0, abs=1e-7)

        assert compute_rbf_mmd(bimodal_noisy_proj, true_proj) < compute_rbf_mmd(
            dying_subset_proj, true_proj
        )
        assert compute_rbf_mmd(bimodal_noisy_proj, true_proj) < compute_rbf_mmd(
            dying_collapsed_proj, true_proj
        )
        assert compute_sliced_wasserstein2(
            bimodal_noisy_proj, true_proj
        ) < compute_sliced_wasserstein2(dying_subset_proj, true_proj)
        assert compute_sliced_wasserstein2(
            bimodal_noisy_proj, true_proj
        ) < compute_sliced_wasserstein2(dying_collapsed_proj, true_proj)

        # Persister Recall@5%: oracle == 1.0, DTP-blind dying-bulk collapse == 0.0
        recall_oracle = compute_persister_recall_at_5pct(y_true, y_true, y_ctrl, dtp_mask)
        recall_dying_subset = compute_persister_recall_at_5pct(
            y_dying_only, y_true, y_ctrl, dtp_mask
        )
        recall_dying_collapsed = compute_persister_recall_at_5pct(
            y_dying_mean_collapsed, y_true, y_ctrl, dtp_mask
        )
        recall_whole_pseudobulk = compute_persister_recall_at_5pct(
            y_whole_pseudobulk_collapsed, y_true, y_ctrl, dtp_mask
        )
        assert recall_oracle == pytest.approx(1.0)
        assert recall_dying_collapsed == pytest.approx(0.0)
        assert recall_whole_pseudobulk < recall_oracle
        assert recall_dying_subset < recall_oracle

    def test_evaluate_distributional_metrics_wrapper_and_tier3_guard(
        self, mock_adata: ad.AnnData
    ) -> None:
        ctrl = _split_sample(mock_adata, "PC9_ctrl_d0")
        osi = _split_sample(mock_adata, "PC9_osi_d7")

        res = evaluate_distributional_metrics(osi, osi.layers["log1p_norm"], ctrl)
        assert isinstance(res, DistributionalMetrics)
        assert res.rbf_mmd == pytest.approx(0.0, abs=1e-7)
        assert res.sliced_wasserstein2 == pytest.approx(0.0, abs=1e-7)
        assert res.persister_recall_at_5pct == pytest.approx(1.0)
        assert res.n_pcs_used == 12
        assert res.n_dtp_genes_used == 15

        # Tier 3 purity violation must raise SchemaValidationError
        pt01_pre = _split_sample(mock_adata, "PT01_pre")
        pt01_ontx = _split_sample(mock_adata, "PT01_ontx")
        contaminated = pt01_ontx.copy()
        contaminated.obs["is_malignant_confirmed"] = [True, False, True]

        with pytest.raises(SchemaValidationError, match="Tier 3 clinical biopsy purity"):
            evaluate_distributional_metrics(
                contaminated, contaminated.layers["log1p_norm"], pt01_pre
            )


class TestPharmacologyMetrics:
    """Tests for Surfaceome Precision@K and Resistance Escape AUROC."""

    def test_surfaceome_precision_at_k_tier1_and_tier2(self, mock_adata: ad.AnnData) -> None:
        a549_ctrl = _split_sample(mock_adata, "A549_ctrl")
        a549_tram = _split_sample(mock_adata, "A549_trametinib")
        surf_mask = mock_adata.var["is_surfaceome"].to_numpy(dtype=bool)
        assert int(surf_mask.sum()) == 25

        y_ctrl = a549_ctrl.layers["log1p_norm"]
        y_true = a549_tram.layers["log1p_norm"]

        # Oracle precision across K in {10, 25, 50}
        prec_std = compute_surfaceome_precision_at_k(
            y_true, y_true, y_ctrl, surf_mask, ks=(10, 25, 50)
        )
        assert set(prec_std.keys()) == {10, 25, 50}
        assert prec_std[10] >= 0.5
        # K=50 caps k_eff at n_surfaceome == 25
        assert prec_std[25] == pytest.approx(prec_std[50])

        # Normalized by available positives -> oracle achieves exact 1.0 across all K
        prec_norm = compute_surfaceome_precision_at_k(
            y_true,
            y_true,
            y_ctrl,
            surf_mask,
            ks=(10, 25, 50),
            normalize_by_available_positives=True,
        )
        for k in (10, 25, 50):
            assert prec_norm[k] == pytest.approx(1.0)

        # Identity / downregulated predictions must never nominate upregulated ADC targets
        prec_identity = compute_surfaceome_precision_at_k(
            y_ctrl, y_true, y_ctrl, surf_mask, ks=(10, 25, 50)
        )
        y_down = np.maximum(0.0, y_ctrl.toarray().mean(axis=0, keepdims=True) - 0.5)
        prec_down = compute_surfaceome_precision_at_k(
            y_down, y_true, y_ctrl, surf_mask, ks=(10, 25, 50)
        )
        for k in (10, 25, 50):
            assert prec_identity[k] == pytest.approx(0.0)
            assert prec_down[k] == pytest.approx(0.0)

        # Upper-tail mode on bimodal Tier 1 osimertinib cells
        pc9_ctrl = _split_sample(mock_adata, "PC9_ctrl_d0")
        pc9_osi = _split_sample(mock_adata, "PC9_osi_d7")
        prec_tail = compute_surfaceome_precision_at_k(
            pc9_osi.layers["log1p_norm"],
            pc9_osi.layers["log1p_norm"],
            pc9_ctrl.layers["log1p_norm"],
            surf_mask,
            ks=(10, 25, 50),
            aggregation="upper_tail",
            tail_quantile=0.90,
        )
        assert prec_tail[10] >= 0.7

        # Empty surfaceome mask raises ValueError
        with pytest.raises(ValueError, match="selects 0 genes"):
            compute_surfaceome_precision_at_k(
                y_true, y_true, y_ctrl, np.zeros(mock_adata.n_vars, dtype=bool)
            )

    def test_resistance_escape_auroc_single_multi_and_degenerate(
        self, mock_adata: ad.AnnData
    ) -> None:
        esc_mask = mock_adata.var["is_efflux_or_bypass"].to_numpy(dtype=bool)
        assert int(esc_mask.sum()) == 25

        a549_ctrl = _split_sample(mock_adata, "A549_ctrl").layers["log1p_norm"].toarray()
        a549_tram = _split_sample(mock_adata, "A549_trametinib").layers["log1p_norm"].toarray()
        a549_erlo = _split_sample(mock_adata, "A549_erlotinib").layers["log1p_norm"].toarray()
        mcf7_ctrl = _split_sample(mock_adata, "MCF7_ctrl").layers["log1p_norm"].toarray()
        mcf7_lapa = _split_sample(mock_adata, "MCF7_lapatinib").layers["log1p_norm"].toarray()

        # Single-condition oracle -> 1.0, sign-inverted -> 0.0
        auroc_oracle = compute_resistance_escape_auroc(a549_tram, a549_tram, a549_ctrl, esc_mask)
        assert auroc_oracle == pytest.approx(1.0)

        ctrl_mean = a549_ctrl.mean(axis=0, keepdims=True)
        tram_mean = a549_tram.mean(axis=0, keepdims=True)
        y_inverted = ctrl_mean - (tram_mean - ctrl_mean)
        auroc_inv = compute_resistance_escape_auroc(y_inverted, a549_tram, a549_ctrl, esc_mask)
        assert auroc_inv == pytest.approx(0.0)

        # Multi-condition pooled sequence across Tier 2 perturbations
        preds_multi = [a549_tram, a549_erlo, mcf7_lapa]
        trues_multi = [a549_tram, a549_erlo, mcf7_lapa]
        ctrls_multi = [a549_ctrl, a549_ctrl, mcf7_ctrl]
        assert compute_resistance_escape_auroc(
            preds_multi, trues_multi, ctrls_multi, esc_mask
        ) == pytest.approx(1.0)

        inv_multi = [
            2.0 * c.mean(axis=0, keepdims=True) - t.mean(axis=0, keepdims=True)
            for t, c in zip(trues_multi, ctrls_multi, strict=True)
        ]
        assert compute_resistance_escape_auroc(
            inv_multi, trues_multi, ctrls_multi, esc_mask
        ) == pytest.approx(0.0)

        # Degenerate single-class ground truth (all 0s or all 1s) -> clean NaN
        auroc_all_zero = compute_resistance_escape_auroc(a549_tram, a549_ctrl, a549_ctrl, esc_mask)
        auroc_all_one = compute_resistance_escape_auroc(
            a549_tram, a549_tram, a549_ctrl, esc_mask, induction_threshold=-100.0
        )
        assert math.isnan(auroc_all_zero)
        assert math.isnan(auroc_all_one)

    def test_evaluate_pharmacology_metrics_wrapper_and_tier3_guard(
        self, mock_adata: ad.AnnData
    ) -> None:
        pt01_pre = _split_sample(mock_adata, "PT01_pre")
        pt01_ontx = _split_sample(mock_adata, "PT01_ontx")

        pharm = evaluate_pharmacology_metrics(pt01_ontx, pt01_ontx, pt01_pre)
        assert isinstance(pharm, PharmacologyMetrics)
        assert pharm.n_surfaceome_genes == 25
        assert pharm.n_escape_genes == 25
        assert pharm.resistance_escape_auroc == pytest.approx(1.0)
        assert pharm.surfaceome_precision_at_k[10] > 0.0

        contaminated = pt01_ontx.copy()
        contaminated.obs["is_malignant_confirmed"] = [False, True, True]
        with pytest.raises(SchemaValidationError, match="Tier 3 clinical biopsy purity"):
            evaluate_pharmacology_metrics(contaminated, contaminated, pt01_pre)


class TestCellEvalWrapperAndLeaderboard:
    """Tests for Milestone 1 cell-eval stub and standardized Polars leaderboard builder."""

    def test_evaluate_celleval_oracle_baselines_and_tier3_purity(
        self, mock_adata: ad.AnnData
    ) -> None:
        pc9_ctrl = _split_sample(mock_adata, "PC9_ctrl_d0")
        pc9_osi = _split_sample(mock_adata, "PC9_osi_d7")

        y_ctrl = pc9_ctrl.layers["log1p_norm"]
        y_true = pc9_osi.layers["log1p_norm"]

        oracle = evaluate_celleval(y_true, y_true, y_ctrl, adata_obs_context=pc9_osi, top_n_degs=20)
        assert isinstance(oracle, CellEvalMetrics)
        assert oracle.backend == "stub_native"
        assert oracle.pearson_delta == pytest.approx(1.0)
        assert oracle.noise_corrected_pearson_delta == pytest.approx(1.0)
        assert oracle.mse == pytest.approx(0.0, abs=1e-12)
        assert oracle.directional_deg_recall == pytest.approx(1.0)
        assert 1e-3 <= oracle.inter_replicate_ceiling <= 1.0

        # Identity baseline -> zero delta correlation & zero directional DEG recall
        identity = evaluate_celleval(y_ctrl, y_true, y_ctrl, top_n_degs=20)
        assert identity.pearson_delta == pytest.approx(0.0)
        assert identity.directional_deg_recall == pytest.approx(0.0)
        assert identity.mse > 0.0

        # Sign-inverted delta -> -1.0 Pearson delta & 0.0 directional DEG recall (wrong sign)
        ctrl_mean = y_ctrl.toarray().mean(axis=0, keepdims=True)
        true_mean = y_true.toarray().mean(axis=0, keepdims=True)
        y_inv = ctrl_mean - (true_mean - ctrl_mean)
        inverted = evaluate_celleval(y_inv, y_true, y_ctrl, top_n_degs=20)
        assert inverted.pearson_delta == pytest.approx(-1.0)
        assert inverted.directional_deg_recall == pytest.approx(0.0)

        # Tier 3 malignant purity check on adata_obs_context
        pt01_pre = _split_sample(mock_adata, "PT01_pre")
        pt01_ontx = _split_sample(mock_adata, "PT01_ontx")
        valid_t3 = evaluate_celleval(
            pt01_ontx.layers["log1p_norm"],
            pt01_ontx.layers["log1p_norm"],
            pt01_pre.layers["log1p_norm"],
            adata_obs_context=pt01_ontx,
        )
        assert valid_t3.pearson_delta == pytest.approx(1.0)

        bad_t3 = pt01_ontx.copy()
        bad_t3.obs["is_malignant_confirmed"] = [True, True, False]
        with pytest.raises(SchemaValidationError, match="Tier 3 clinical biopsy purity"):
            evaluate_celleval(
                bad_t3.layers["log1p_norm"],
                bad_t3.layers["log1p_norm"],
                pt01_pre.layers["log1p_norm"],
                adata_obs_context=bad_t3,
            )

        # Explicit microenvironment control override permits unseparated Tier 3 controls
        allowed_t3 = evaluate_celleval(
            bad_t3.layers["log1p_norm"],
            bad_t3.layers["log1p_norm"],
            pt01_pre.layers["log1p_norm"],
            adata_obs_context=bad_t3,
            allow_tier3_microenvironment=True,
        )
        assert allowed_t3.pearson_delta == pytest.approx(1.0)

    def test_bootstrap_ci_and_leaderboard_parquet_schema(self, mock_adata: ad.AnnData) -> None:
        mean_val, lo, hi = bootstrap_metric_ci([0.70, 0.75, 0.80, 0.85, 0.90], n_boot=500, seed=7)
        assert mean_val == pytest.approx(0.80)
        assert lo <= mean_val <= hi
        assert lo < hi

        nan_mean, nan_lo, nan_hi = bootstrap_metric_ci([float("nan")])
        assert math.isnan(nan_mean) and math.isnan(nan_lo) and math.isnan(nan_hi)

        dataset_id = str(mock_adata.obs["dataset_id"].iloc[0])
        records = [
            {
                "dataset_id": dataset_id,
                "tier": "tier1_dtp",
                "leakage_status": "strict_unseen_accession",
                "model_name": "Identity",
                "metric_name": "persister_recall_at_5pct",
                "replicate_values": [0.0, 0.0, 0.0],
            },
            {
                "dataset_id": dataset_id,
                "tier": "tier1_dtp",
                "leakage_status": "strict_unseen_accession",
                "model_name": "GlobalMeanShift",
                "metric_name": "persister_recall_at_5pct",
                "replicate_values": [0.0, 0.07, 0.0],
            },
            {
                "dataset_id": dataset_id,
                "tier": "tier1_dtp",
                "leakage_status": "strict_unseen_accession",
                "model_name": "LinearRidge",
                "metric_name": "persister_recall_at_5pct",
                "metric_value": 0.20,
                "ci95_low": 0.10,
                "ci95_high": 0.30,
            },
        ]
        df = build_leaderboard_frame(records, n_boot=500, seed=42)
        validate_leaderboard_parquet(df)
        assert df.shape == (3, 8)

        # Invalid tier in record must fail schema validation
        with pytest.raises(SchemaValidationError, match="invalid tier"):
            build_leaderboard_frame(
                [
                    {
                        "dataset_id": dataset_id,
                        "tier": "invalid_tier",
                        "leakage_status": "strict_unseen_accession",
                        "model_name": "Identity",
                        "metric_name": "mse",
                        "metric_value": 0.5,
                    }
                ]
            )
