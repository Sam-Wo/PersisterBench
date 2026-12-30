"""PersisterBench evaluation pillars and standardized leaderboard builders (SPEC.md Section 6)."""

from __future__ import annotations

from persister_bench.metrics.distributional import (
    DEFAULT_DTP_MARKERS,
    DistributionalMetrics,
    compute_control_tail_persister_recall_at_5pct,
    compute_dtp_variance_retention_ratio,
    compute_excess_persister_recall_at_5pct,
    compute_persister_recall_at_5pct,
    compute_rbf_mmd,
    compute_sliced_wasserstein2,
    evaluate_distributional_metrics,
    project_pca_plus_dtp_space,
)
from persister_bench.metrics.pharmacology import (
    PharmacologyMetrics,
    compute_resistance_escape_auroc,
    compute_surfaceome_precision_at_k,
    evaluate_pharmacology_metrics,
)
from persister_bench.metrics.wrapper_celleval import (
    CellEvalMetrics,
    bootstrap_metric_ci,
    build_leaderboard_frame,
    evaluate_celleval,
    has_external_celleval,
)

__all__ = [
    "CellEvalMetrics",
    "DEFAULT_DTP_MARKERS",
    "DistributionalMetrics",
    "PharmacologyMetrics",
    "bootstrap_metric_ci",
    "build_leaderboard_frame",
    "compute_control_tail_persister_recall_at_5pct",
    "compute_dtp_variance_retention_ratio",
    "compute_excess_persister_recall_at_5pct",
    "compute_persister_recall_at_5pct",
    "compute_rbf_mmd",
    "compute_resistance_escape_auroc",
    "compute_sliced_wasserstein2",
    "compute_surfaceome_precision_at_k",
    "evaluate_celleval",
    "evaluate_distributional_metrics",
    "evaluate_pharmacology_metrics",
    "has_external_celleval",
    "project_pca_plus_dtp_space",
]
