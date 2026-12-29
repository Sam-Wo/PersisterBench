# SPDX-License-Identifier: Apache-2.0
"""Milestone 4 methods ablation suite and multi-tier DuckDB/Polars leaderboard aggregator.

Implements SPEC.md Sections 5.2, 6, and 7:
  1. Side-by-side ablation of `CellGemma-Pseudobulk-ZeroShot` (Mode A),
     `CellGemma-Subcluster-Mixture` (Mode B), `CellGemma-FewShot-Aligned` (Mode C),
     and `CellGemma-Subcluster-FewShot` (Mode B + Mode C) alongside mandatory baselines
     (`Identity (No-Change)`, `Global Mean-Shift`, `Linear Ridge`) and external embeddings
     (`Tahoe-x1-3B-Ridge`, `Tahoe-x1-3B-OT-CFM`).
  2. Strict zero-leakage firewall isolating `seen_calibration_only` cohorts from primary
     `strict_unseen_accession` and `unseen_drug_cell_combo` multi-tier averages.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import duckdb
import numpy as np
import polars as pl
import scipy.sparse as sp

from persister_bench.adapters.cellgemma_decode import (
    CellGemmaExpressionDecoder,
    FewShotCalibrationTriplet,
    aggregate_subcluster_mixture_rollouts,
    parse_rollout_batch,
)
from persister_bench.adapters.cellgemma_prep import MeanDeltaGlobalArtifact
from persister_bench.baselines import GlobalMeanShiftBaseline
from persister_bench.benchmark import (
    MANDATORY_BASELINE_NAMES,
    ExternalPredictionInput,
    run_condition_benchmark,
)
from persister_bench.schema import (
    assert_tier3_malignant_purity,
    validate_anndata,
    validate_leaderboard_parquet,
)

PRIMARY_EVAL_LEAKAGE_TAGS: tuple[str, str] = (
    "strict_unseen_accession",
    "unseen_drug_cell_combo",
)


@dataclass(frozen=True)
class MultiTierAggregationResult:
    """Quarantine-aware multi-tier leaderboard aggregation across Tiers 1–3."""

    combined_long_df: pl.DataFrame
    primary_tier_summary_df: pl.DataFrame
    primary_overall_summary_df: pl.DataFrame
    quarantined_calibration_df: pl.DataFrame


def _dense_log1p(adata: ad.AnnData) -> np.ndarray:
    mat = adata.layers["log1p_norm"]
    arr = mat.toarray() if sp.issparse(mat) else np.asarray(mat)
    return np.asarray(arr, dtype=np.float32)


def _decode_mode_a_matrix(
    decoder: CellGemmaExpressionDecoder,
    test_control_adata: ad.AnnData,
    mean_delta_artifact: MeanDeltaGlobalArtifact,
    mode_a_rollouts: Sequence[str],
    *,
    enforce_disjoint_patient_ids: bool = True,
    allow_tier3_microenvironment: bool = False,
) -> np.ndarray:
    """Decode whole-sample pseudobulk rollouts into `(N_ctrl, G)` single-cell replications."""
    genes = list(decoder.gene_names)
    ctrl_dense = _dense_log1p(test_control_adata)
    ctrl_mean = ctrl_dense.mean(axis=0)
    score_batch = parse_rollout_batch(mode_a_rollouts, genes)
    mean_scores = score_batch.mean(axis=0)

    eval_obs = tuple(str(c) for c in test_control_adata.obs_names)
    eval_pids = (
        tuple(str(p) for p in test_control_adata.obs["patient_or_line_id"].astype(str).unique())
        if enforce_disjoint_patient_ids
        else None
    )
    eval_sids = tuple(str(s) for s in test_control_adata.obs["sample_id"].astype(str).unique())

    decoded_vec = decoder.decode(
        ctrl_mean,
        mean_delta_artifact,
        mean_scores,
        eval_obs_names=eval_obs,
        eval_patient_ids=eval_pids,
        eval_sample_ids=eval_sids,
        strict_disjoint=True,
        allow_tier3_microenvironment=allow_tier3_microenvironment,
    )
    return np.repeat(decoded_vec[np.newaxis, :], repeats=test_control_adata.n_obs, axis=0).astype(
        np.float32, copy=False
    )


def _decode_mode_b_matrix(
    decoder: CellGemmaExpressionDecoder,
    test_control_adata: ad.AnnData,
    mean_delta_artifact: MeanDeltaGlobalArtifact,
    subcluster_rollouts: Mapping[str, Sequence[str]],
    subcluster_weights: Mapping[str, float],
    *,
    seed: int = 42,
    enforce_disjoint_patient_ids: bool = True,
    allow_tier3_microenvironment: bool = False,
) -> np.ndarray:
    """Decode per-subcluster stochastic rollouts and sample proportional mixture distribution."""
    genes = list(decoder.gene_names)
    ctrl_dense = _dense_log1p(test_control_adata)
    obs_subclusters = test_control_adata.obs["baseline_subcluster"].astype(str).to_numpy()

    eval_obs = tuple(str(c) for c in test_control_adata.obs_names)
    eval_pids = (
        tuple(str(p) for p in test_control_adata.obs["patient_or_line_id"].astype(str).unique())
        if enforce_disjoint_patient_ids
        else None
    )
    eval_sids = tuple(str(s) for s in test_control_adata.obs["sample_id"].astype(str).unique())

    sub_preds: dict[str, np.ndarray] = {}
    for cid, rollout_texts in subcluster_rollouts.items():
        mask = obs_subclusters == str(cid)
        if not bool(mask.any()):
            raise ValueError(
                f"Subcluster {cid!r} in subcluster_rollouts has 0 matching cells in "
                "test_control_adata.obs['baseline_subcluster']."
            )
        sub_ctrl_mean = ctrl_dense[mask].mean(axis=0)
        scores_c = parse_rollout_batch(rollout_texts, genes)
        decoded_rows = [
            decoder.decode(
                sub_ctrl_mean,
                mean_delta_artifact,
                s_row,
                eval_obs_names=eval_obs,
                eval_patient_ids=eval_pids,
                eval_sample_ids=eval_sids,
                strict_disjoint=True,
                allow_tier3_microenvironment=allow_tier3_microenvironment,
            )
            for s_row in scores_c
        ]
        sub_preds[str(cid)] = np.vstack(decoded_rows).astype(np.float32, copy=False)

    return aggregate_subcluster_mixture_rollouts(
        sub_preds,
        {str(k): float(v) for k, v in subcluster_weights.items()},
        total_cells=test_control_adata.n_obs,
        seed=seed,
    )


def evaluate_cellgemma_ablation_suite(
    train_adata: ad.AnnData,
    test_control_adata: ad.AnnData,
    test_treated_true_adata: ad.AnnData,
    *,
    mode_a_rollouts: Sequence[str],
    subcluster_rollouts: Mapping[str, Sequence[str]],
    subcluster_weights: Mapping[str, float],
    calibration_triplets: Sequence[FewShotCalibrationTriplet] | None = None,
    extra_predictions: Mapping[str, ExternalPredictionInput] | None = None,
    decoder_name: str = "tahoe",
    n_bootstraps: int = 100,
    seed: int = 42,
    enforce_disjoint_patient_ids: bool = True,
    allow_tier3_microenvironment: bool = False,
) -> pl.DataFrame:
    """Run unified Milestone 4 methods ablation (Modes A, B, C, B+C + baselines + extra models).

    Guarantees:
      - Zero train-to-test or calibration-to-test leakage (checks cell, sample, and donor IDs).
      - Tier 3 clinical malignant purity (`is_malignant_confirmed == True`).
      - Mandatory baselines (`Identity`, `Global Mean-Shift`, `Linear Ridge`) evaluated first.
    """
    for slice_ad in (train_adata, test_control_adata, test_treated_true_adata):
        validate_anndata(slice_ad)
        assert_tier3_malignant_purity(
            slice_ad, allow_microenvironment_control=allow_tier3_microenvironment
        )

    gene_names = tuple(str(g) for g in test_control_adata.var_names)
    mean_shift = GlobalMeanShiftBaseline().fit(train_adata)
    delta_artifact = MeanDeltaGlobalArtifact(
        decoder_name=decoder_name,
        gene_deltas=mean_shift.to_gene_delta_dict(),
    )

    zeroshot_decoder = CellGemmaExpressionDecoder(
        gene_names=gene_names,
        decoder_name=decoder_name,
    )

    external_preds: dict[str, ExternalPredictionInput] = {}
    external_preds["CellGemma-Pseudobulk-ZeroShot"] = _decode_mode_a_matrix(
        zeroshot_decoder,
        test_control_adata,
        delta_artifact,
        mode_a_rollouts,
        allow_tier3_microenvironment=allow_tier3_microenvironment,
    )
    external_preds["CellGemma-Subcluster-Mixture"] = _decode_mode_b_matrix(
        zeroshot_decoder,
        test_control_adata,
        delta_artifact,
        subcluster_rollouts,
        subcluster_weights,
        seed=seed,
        allow_tier3_microenvironment=allow_tier3_microenvironment,
    )

    if calibration_triplets:
        # Also verify calibration triplets do not overlap test_treated_true_adata IDs
        fewshot_decoder = CellGemmaExpressionDecoder(
            gene_names=gene_names,
            decoder_name=decoder_name,
        ).fit_few_shot(
            calibration_triplets,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        fewshot_decoder._check_calibration_disjointness(
            eval_obs_names=tuple(str(c) for c in test_treated_true_adata.obs_names),
            eval_patient_ids=(
                tuple(
                    str(p)
                    for p in test_treated_true_adata.obs["patient_or_line_id"].astype(str).unique()
                )
                if enforce_disjoint_patient_ids
                else None
            ),
            eval_sample_ids=tuple(
                str(s) for s in test_treated_true_adata.obs["sample_id"].astype(str).unique()
            ),
            strict_disjoint=True,
        )

        external_preds["CellGemma-FewShot-Aligned"] = _decode_mode_a_matrix(
            fewshot_decoder,
            test_control_adata,
            delta_artifact,
            mode_a_rollouts,
            enforce_disjoint_patient_ids=enforce_disjoint_patient_ids,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        external_preds["CellGemma-Subcluster-FewShot"] = _decode_mode_b_matrix(
            fewshot_decoder,
            test_control_adata,
            delta_artifact,
            subcluster_rollouts,
            subcluster_weights,
            seed=seed,
            enforce_disjoint_patient_ids=enforce_disjoint_patient_ids,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )

    if extra_predictions:
        for model_name, pred_obj in extra_predictions.items():
            if model_name in MANDATORY_BASELINE_NAMES or model_name in external_preds:
                raise ValueError(f"Duplicate or reserved model_name {model_name!r} in ablations.")
            external_preds[model_name] = pred_obj

    return run_condition_benchmark(
        train_adata,
        test_control_adata,
        test_treated_true_adata,
        external_predictions=external_preds,
        n_bootstraps=n_bootstraps,
        seed=seed,
        allow_tier3_microenvironment=allow_tier3_microenvironment,
    )


def aggregate_multitier_leaderboards(
    leaderboards: Sequence[pl.DataFrame | str | Path] | Mapping[str, pl.DataFrame | str | Path],
) -> MultiTierAggregationResult:
    """Join multi-tier `.parquet` leaderboards via DuckDB while quarantining calibration cohorts.

    Primary benchmark tables (`primary_tier_summary_df` and `primary_overall_summary_df`) include
    ONLY `strict_unseen_accession` and `unseen_drug_cell_combo` conditions; any
    `seen_calibration_only` condition is strictly isolated into `quarantined_calibration_df`.
    """
    if isinstance(leaderboards, Mapping):
        named_items: list[tuple[str, pl.DataFrame | str | Path]] = list(leaderboards.items())
    else:
        named_items = [(f"cond_{idx:02d}", item) for idx, item in enumerate(leaderboards)]

    if not named_items:
        raise ValueError("leaderboards must contain at least 1 DataFrame or Parquet path.")

    frames: list[pl.DataFrame] = []
    for cond_id, src in named_items:
        df = pl.read_parquet(Path(src)) if isinstance(src, str | Path) else src.clone()
        validate_leaderboard_parquet(df)
        # Ensure mandatory baselines are present in every single condition frame
        present_models = set(df["model_name"].unique().to_list())
        missing_baselines = [b for b in MANDATORY_BASELINE_NAMES if b not in present_models]
        if missing_baselines:
            raise ValueError(
                f"Condition {cond_id!r} is missing mandatory baselines {missing_baselines}."
            )
        if "condition_id" in df.columns:
            df = df.drop("condition_id")
        df = df.with_columns(pl.lit(str(cond_id)).alias("condition_id"))
        frames.append(
            df.select(
                [
                    "condition_id",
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
        )

    combined_long = pl.concat(frames, how="vertical")

    baseline_rank_sql = """
        CASE model_name
            WHEN 'Identity (No-Change)' THEN 0
            WHEN 'Global Mean-Shift' THEN 1
            WHEN 'Linear Ridge' THEN 2
            WHEN 'CellGemma-Pseudobulk-ZeroShot' THEN 3
            WHEN 'CellGemma-Subcluster-Mixture' THEN 4
            WHEN 'CellGemma-FewShot-Aligned' THEN 5
            WHEN 'CellGemma-Subcluster-FewShot' THEN 6
            WHEN 'Tahoe-x1-3B-Ridge' THEN 7
            WHEN 'Tahoe-x1-3B-OT-CFM' THEN 8
            WHEN 'Tahoe-x1-3B-Spherical-OT-CFM' THEN 9
            ELSE 99
        END
    """

    metric_sql = """
        AVG(metric_value) FILTER (
            WHERE metric_name = 'pearson_delta' AND NOT isnan(metric_value)
        ) AS pearson_delta,
        AVG(metric_value) FILTER (
            WHERE metric_name = 'noise_corrected_pearson_delta' AND NOT isnan(metric_value)
        ) AS noise_corrected_pearson_delta,
        AVG(metric_value) FILTER (
            WHERE metric_name = 'mse' AND NOT isnan(metric_value)
        ) AS mse,
        AVG(metric_value) FILTER (
            WHERE metric_name = 'directional_deg_recall' AND NOT isnan(metric_value)
        ) AS directional_deg_recall,
        AVG(metric_value) FILTER (
            WHERE metric_name = 'rbf_mmd' AND NOT isnan(metric_value)
        ) AS rbf_mmd,
        AVG(metric_value) FILTER (
            WHERE metric_name = 'sliced_wasserstein2' AND NOT isnan(metric_value)
        ) AS sliced_wasserstein2,
        AVG(metric_value) FILTER (
            WHERE metric_name = 'persister_recall_at_5pct' AND NOT isnan(metric_value)
        ) AS persister_recall_at_5pct,
        AVG(metric_value) FILTER (
            WHERE metric_name = 'surfaceome_precision_at_10' AND NOT isnan(metric_value)
        ) AS surfaceome_precision_at_10,
        AVG(metric_value) FILTER (
            WHERE metric_name = 'resistance_escape_auroc' AND NOT isnan(metric_value)
        ) AS resistance_escape_auroc
    """

    tier_schema = {
        "tier": pl.String,
        "model_name": pl.String,
        "n_conditions": pl.Int64,
        "pearson_delta": pl.Float64,
        "noise_corrected_pearson_delta": pl.Float64,
        "mse": pl.Float64,
        "directional_deg_recall": pl.Float64,
        "rbf_mmd": pl.Float64,
        "sliced_wasserstein2": pl.Float64,
        "persister_recall_at_5pct": pl.Float64,
        "surfaceome_precision_at_10": pl.Float64,
        "resistance_escape_auroc": pl.Float64,
    }
    overall_schema = {
        "model_name": pl.String,
        "n_tiers": pl.Int64,
        "n_conditions": pl.Int64,
        "pearson_delta": pl.Float64,
        "noise_corrected_pearson_delta": pl.Float64,
        "mse": pl.Float64,
        "directional_deg_recall": pl.Float64,
        "rbf_mmd": pl.Float64,
        "sliced_wasserstein2": pl.Float64,
        "persister_recall_at_5pct": pl.Float64,
        "surfaceome_precision_at_10": pl.Float64,
        "resistance_escape_auroc": pl.Float64,
    }
    quarantine_schema = {
        "condition_id": pl.String,
        "dataset_id": pl.String,
        "tier": pl.String,
        "model_name": pl.String,
        "pearson_delta": pl.Float64,
        "mse": pl.Float64,
        "persister_recall_at_5pct": pl.Float64,
    }

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TEMP TABLE lb_long (
                condition_id VARCHAR,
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
        if combined_long.height > 0:
            con.executemany(
                "INSERT INTO lb_long VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                combined_long.rows(),
            )

        tier_rows = con.execute(
            f"""
            SELECT
                tier,
                model_name,
                COUNT(DISTINCT condition_id) AS n_conditions,
                {metric_sql}
            FROM lb_long
            WHERE leakage_status IN ('strict_unseen_accession', 'unseen_drug_cell_combo')
            GROUP BY tier, model_name
            ORDER BY tier, {baseline_rank_sql}, model_name
            """
        ).fetchall()

        overall_rows = con.execute(
            f"""
            SELECT
                model_name,
                COUNT(DISTINCT tier) AS n_tiers,
                COUNT(DISTINCT condition_id) AS n_conditions,
                {metric_sql}
            FROM lb_long
            WHERE leakage_status IN ('strict_unseen_accession', 'unseen_drug_cell_combo')
            GROUP BY model_name
            ORDER BY {baseline_rank_sql}, model_name
            """
        ).fetchall()

        quarantined_rows = con.execute(
            f"""
            SELECT
                condition_id,
                dataset_id,
                tier,
                model_name,
                AVG(metric_value) FILTER (
                    WHERE metric_name = 'pearson_delta' AND NOT isnan(metric_value)
                ) AS pearson_delta,
                AVG(metric_value) FILTER (
                    WHERE metric_name = 'mse' AND NOT isnan(metric_value)
                ) AS mse,
                AVG(metric_value) FILTER (
                    WHERE metric_name = 'persister_recall_at_5pct' AND NOT isnan(metric_value)
                ) AS persister_recall_at_5pct
            FROM lb_long
            WHERE leakage_status = 'seen_calibration_only'
            GROUP BY condition_id, dataset_id, tier, model_name
            ORDER BY tier, condition_id, {baseline_rank_sql}, model_name
            """
        ).fetchall()
    finally:
        con.close()

    return MultiTierAggregationResult(
        combined_long_df=combined_long,
        primary_tier_summary_df=pl.DataFrame(tier_rows, schema=tier_schema, orient="row"),
        primary_overall_summary_df=pl.DataFrame(overall_rows, schema=overall_schema, orient="row"),
        quarantined_calibration_df=pl.DataFrame(
            quarantined_rows, schema=quarantine_schema, orient="row"
        ),
    )
