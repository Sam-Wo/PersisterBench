# SPDX-License-Identifier: Apache-2.0
"""Unit tests for null-calibrated tail metrics, variance retention, and paired Wilcoxon tests."""

from __future__ import annotations

import math

import anndata as ad
import numpy as np
import polars as pl
import pytest

from persister_bench.metrics import (
    DEFAULT_DTP_MARKERS,
    compute_control_tail_persister_recall_at_5pct,
    compute_dtp_variance_retention_ratio,
    compute_excess_persister_recall_at_5pct,
    evaluate_distributional_metrics,
)
from persister_bench.statistics import (
    benjamini_hochberg_fdr,
    compute_cohort_clustered_macro_summary,
    compute_paired_benchmark_statistics,
    load_condition_frames_with_null_calibration,
)


def _split_sample(adata: ad.AnnData, sample_id: str) -> ad.AnnData:
    mask = (adata.obs["sample_id"].astype(str) == sample_id).to_numpy()
    return adata[mask].copy()


def test_null_calibrated_persister_tail_and_variance_retention(mock_adata: ad.AnnData) -> None:
    ctrl = _split_sample(mock_adata, "PC9_ctrl_d0")
    osi = _split_sample(mock_adata, "PC9_osi_d7")

    dtp_set = set(DEFAULT_DTP_MARKERS)
    dtp_mask = np.array([g in dtp_set for g in osi.var_names], dtype=bool)

    y_ctrl = ctrl.layers["log1p_norm"].toarray()
    y_true = osi.layers["log1p_norm"].toarray()
    y_centroid = np.repeat(y_true.mean(axis=0, keepdims=True), repeats=y_true.shape[0], axis=0)

    # Identity (y_pred == y_ctrl) MUST score 0.0 on both null-calibrated tail metrics
    assert compute_excess_persister_recall_at_5pct(
        y_ctrl, y_true, y_ctrl, dtp_mask
    ) == pytest.approx(0.0, abs=1e-12)
    assert compute_control_tail_persister_recall_at_5pct(
        y_ctrl, y_true, y_ctrl, dtp_mask
    ) == pytest.approx(0.0, abs=1e-12)

    # Oracle (y_pred == y_true) achieves 1.0 control-tail recall and non-negative excess recall
    assert compute_control_tail_persister_recall_at_5pct(
        y_true, y_true, y_ctrl, dtp_mask
    ) == pytest.approx(1.0)
    assert compute_excess_persister_recall_at_5pct(y_true, y_true, y_ctrl, dtp_mask) >= 0.0

    # Variance retention: 1.0 on y_true, 0.0 on centroid-collapsed prediction
    assert compute_dtp_variance_retention_ratio(y_true, y_true, dtp_mask) == pytest.approx(1.0)
    assert compute_dtp_variance_retention_ratio(y_centroid, y_true, dtp_mask) == pytest.approx(
        0.0, abs=1e-12
    )

    # Wrapper populates all 3 new diagnostic fields cleanly
    wrapped_id = evaluate_distributional_metrics(osi, y_ctrl, ctrl)
    assert wrapped_id.excess_persister_recall_at_5pct == pytest.approx(0.0, abs=1e-12)
    assert wrapped_id.control_tail_persister_recall_at_5pct == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(wrapped_id.dtp_variance_retention_ratio)


def test_benjamini_hochberg_fdr_monotonicity_and_nans() -> None:
    p_vals = [0.001, float("nan"), 0.04, 0.03, 0.50]
    q_vals = benjamini_hochberg_fdr(p_vals)
    assert len(q_vals) == 5
    assert math.isnan(q_vals[1])
    # m = 4 finite p-values: sorted [0.001, 0.03, 0.04, 0.50]
    # raw q: [0.004, 0.06, 0.053333..., 0.50] -> monotonic: [0.004, 0.053333..., 0.053333..., 0.50]
    assert q_vals[0] == pytest.approx(0.004)
    assert q_vals[3] == pytest.approx(4.0 / 3.0 * 0.04)
    assert q_vals[2] == pytest.approx(4.0 / 3.0 * 0.04)
    assert q_vals[4] == pytest.approx(0.50)


def test_paired_benchmark_statistics_and_cohort_clustering() -> None:
    # Build 4 synthetic conditions nested inside 3 independent cohorts (cohort_B has 2 drugs)
    cond_specs = [
        ("cond_a1", "cohort_A", "tier1_dtp"),
        ("cond_b1", "cohort_B", "tier2_tahoe_holdout"),
        ("cond_b2", "cohort_B", "tier2_tahoe_holdout"),
        ("cond_c1", "cohort_C", "tier3_clinical_biopsy"),
    ]
    frames: dict[str, pl.DataFrame] = {}
    for idx, (cid, did, tier) in enumerate(cond_specs):
        base_r = 0.30 + 0.02 * idx
        rows = [
            # Pearson delta: Probe beats Mean-Shift on all 4 conditions with non-overlapping CIs
            (
                did,
                tier,
                "strict_unseen_accession",
                "Identity (No-Change)",
                "pearson_delta",
                0.0,
                0.0,
                0.0,
            ),
            (
                did,
                tier,
                "strict_unseen_accession",
                "Global Mean-Shift",
                "pearson_delta",
                base_r,
                base_r - 0.02,
                base_r + 0.02,
            ),
            (
                did,
                tier,
                "strict_unseen_accession",
                "ProbeModel",
                "pearson_delta",
                base_r + 0.15,
                base_r + 0.10,
                base_r + 0.20,
            ),
            # RBF-MMD (lower is better): Probe loses to Identity on all 4 conditions
            (
                did,
                tier,
                "strict_unseen_accession",
                "Identity (No-Change)",
                "rbf_mmd",
                0.25,
                0.22,
                0.28,
            ),
            (
                did,
                tier,
                "strict_unseen_accession",
                "Global Mean-Shift",
                "rbf_mmd",
                0.27,
                0.24,
                0.30,
            ),
            (did, tier, "strict_unseen_accession", "ProbeModel", "rbf_mmd", 0.55, 0.50, 0.60),
            # Persister Recall@5%: Probe collapses below Identity (0.60 -> 0.15 => excess = -0.45)
            (
                did,
                tier,
                "strict_unseen_accession",
                "Identity (No-Change)",
                "persister_recall_at_5pct",
                0.60,
                0.55,
                0.65,
            ),
            (
                did,
                tier,
                "strict_unseen_accession",
                "Global Mean-Shift",
                "persister_recall_at_5pct",
                0.62,
                0.57,
                0.67,
            ),
            (
                did,
                tier,
                "strict_unseen_accession",
                "ProbeModel",
                "persister_recall_at_5pct",
                0.15,
                0.10,
                0.20,
            ),
        ]
        frames[cid] = pl.DataFrame(
            rows,
            schema=[
                "dataset_id",
                "tier",
                "leakage_status",
                "model_name",
                "metric_name",
                "metric_value",
                "ci95_low",
                "ci95_high",
            ],
            orient="row",
        )

    calibrated = load_condition_frames_with_null_calibration(frames)
    id_excess = calibrated.filter(
        (pl.col("model_name") == "Identity (No-Change)")
        & (pl.col("metric_name") == "excess_persister_recall_at_5pct")
    )["metric_value"].to_numpy()
    assert np.allclose(id_excess, 0.0)

    stats = compute_paired_benchmark_statistics(
        frames,
        metrics=("pearson_delta", "rbf_mmd", "excess_persister_recall_at_5pct"),
        n_cluster_bootstraps=500,
        seed=7,
    )

    probe_vs_ms = stats.filter(
        (pl.col("reference_model") == "Global Mean-Shift")
        & (pl.col("model_name") == "ProbeModel")
        & (pl.col("metric_name") == "pearson_delta")
    )
    assert probe_vs_ms.height == 1
    assert int(probe_vs_ms["n_conditions"][0]) == 4
    assert int(probe_vs_ms["n_cohorts"][0]) == 3
    assert int(probe_vs_ms["wins"][0]) == 4
    assert int(probe_vs_ms["losses"][0]) == 0
    assert int(probe_vs_ms["ci95_nonoverlap_wins"][0]) == 4
    assert float(probe_vs_ms["mean_diff"][0]) == pytest.approx(0.15)
    assert float(probe_vs_ms["cohort_diff_ci95_low"][0]) > 0.0

    # Lower-is-better metric (rbf_mmd): +0.30 higher MMD must be counted as 0 wins, 4 losses
    probe_mmd_vs_id = stats.filter(
        (pl.col("reference_model") == "Identity (No-Change)")
        & (pl.col("model_name") == "ProbeModel")
        & (pl.col("metric_name") == "rbf_mmd")
    )
    assert int(probe_mmd_vs_id["wins"][0]) == 0
    assert int(probe_mmd_vs_id["losses"][0]) == 4
    assert int(probe_mmd_vs_id["ci95_nonoverlap_losses"][0]) == 4

    # Cohort macro summary weights the 3 independent cohorts equally (not 4 conditions)
    coh_macro = compute_cohort_clustered_macro_summary(
        frames,
        metrics=("pearson_delta", "excess_persister_recall_at_5pct"),
    )
    probe_macro = coh_macro.filter(pl.col("model_name") == "ProbeModel")
    assert int(probe_macro["n_cohorts"][0]) == 3
    # Cohort means of base_r: A=0.30, B=mean(0.32,0.34)=0.33, C=0.36 -> mean=0.33 (+0.15 = 0.48)
    assert float(probe_macro["pearson_delta"][0]) == pytest.approx(0.48)
    assert float(probe_macro["excess_persister_recall_at_5pct"][0]) == pytest.approx(-0.45)
