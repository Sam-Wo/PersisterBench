# SPDX-License-Identifier: Apache-2.0
"""Model-specific adapters for PersisterBench (Apache-2.0)."""

from __future__ import annotations

from persister_bench.adapters.cellgemma_decode import (
    CellGemmaExpressionDecoder,
    FewShotCalibrationTriplet,
    aggregate_subcluster_mixture_rollouts,
    parse_residual_shift_tokens,
    parse_rollout_batch,
)
from persister_bench.adapters.cellgemma_prep import (
    CELLGEMMA_PREAMBLE,
    CELLGEMMA_TARGET_SUM_DEFAULT,
    CELLGEMMA_TOP_K_DEFAULT,
    CellGemmaPromptBundle,
    CellGemmaSamplingConfig,
    CellGemmaSubclusterPrompt,
    MeanDeltaGlobalArtifact,
    PerturbationSpec,
    allocate_mixture_rollouts,
    build_pseudobulk_prompt,
    build_subcluster_mixture_prompts,
    compute_mean_global_shifted_log1p,
    compute_pseudobulk_log1p,
    format_cellgemma_prompt,
    rank_top_genes,
    tokenize_cellgemma_prompt,
    validate_cellgemma_prompt,
)
from persister_bench.adapters.tahoex1_heads import (
    TahoeX1ConditionalFlowMatchingHead,
    TahoeX1ConditionSet,
    TahoeX1LinearExpressionDecoder,
    TahoeX1RidgeHead,
    build_tahoex1_conditioning_features,
    compute_ot_coupling,
)

__all__ = [
    "CELLGEMMA_PREAMBLE",
    "CELLGEMMA_TARGET_SUM_DEFAULT",
    "CELLGEMMA_TOP_K_DEFAULT",
    "CellGemmaExpressionDecoder",
    "CellGemmaPromptBundle",
    "CellGemmaSamplingConfig",
    "CellGemmaSubclusterPrompt",
    "FewShotCalibrationTriplet",
    "MeanDeltaGlobalArtifact",
    "PerturbationSpec",
    "TahoeX1ConditionSet",
    "TahoeX1ConditionalFlowMatchingHead",
    "TahoeX1LinearExpressionDecoder",
    "TahoeX1RidgeHead",
    "aggregate_subcluster_mixture_rollouts",
    "allocate_mixture_rollouts",
    "build_pseudobulk_prompt",
    "build_subcluster_mixture_prompts",
    "build_tahoex1_conditioning_features",
    "compute_mean_global_shifted_log1p",
    "compute_ot_coupling",
    "compute_pseudobulk_log1p",
    "format_cellgemma_prompt",
    "parse_residual_shift_tokens",
    "parse_rollout_batch",
    "rank_top_genes",
    "tokenize_cellgemma_prompt",
    "validate_cellgemma_prompt",
]
