# SPDX-License-Identifier: Apache-2.0
"""CellGemma residual shift-token parser, ExpressionDecoder, and subcluster-mixture aggregator.

Implements SPEC.md Section 5.2 decoding, Mode B (`CellGemma-Subcluster-Mixture`) single-cell
distribution reconstruction, and Mode C (`CellGemma-FewShot-Aligned`) clinical cross-assay
decoder calibration without importing `transformers` or `torch` into `persister_bench`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from persister_bench.adapters.cellgemma_prep import (
    MeanDeltaGlobalArtifact,
    allocate_mixture_rollouts,
)
from persister_bench.schema import assert_tier3_malignant_purity

_HGNC_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9-]*$")
_ENSEMBL_PREFIX_RE = re.compile(r"^ENSG\d")
_SPECIAL_ROLLOUT_TAGS: tuple[str, ...] = (
    "<turn|>",
    "<eos>",
    "<end_of_turn>",
    "<bos>",
    "<pad>",
)


def _validate_gene_vocabulary(gene_names: Sequence[str]) -> tuple[str, ...]:
    """Validate an ordered sequence of unique uppercase HGNC symbols."""
    genes = tuple(gene_names)
    if len(genes) == 0:
        raise ValueError("gene_names must contain at least 1 gene symbol.")
    seen: set[str] = set()
    for sym in genes:
        if not isinstance(sym, str) or not sym:
            raise ValueError(f"Gene symbol must be a non-empty string, got {sym!r}.")
        if _ENSEMBL_PREFIX_RE.match(sym) or sym != sym.upper() or not _HGNC_SYMBOL_RE.match(sym):
            raise ValueError(
                f"Invalid gene symbol {sym!r}: must be uppercase HGNC (never Ensembl ID)."
            )
        if sym in seen:
            raise ValueError(f"Duplicate gene symbol {sym!r} in gene_names.")
        seen.add(sym)
    return genes


def parse_residual_shift_tokens(
    rollout_text: str,
    gene_names: Sequence[str],
    *,
    max_tokens: int | None = None,
) -> np.ndarray:
    """Parse a CellGemma rollout string (`+TACSTD2 -MKI67 ...`) into signed rank-decayed scores.

    Ignores `<turn|>`, `<eos>`, whitespace/newlines, malformed tokens, and unknown/non-vocab
    tokens. For each unique recognized gene (first occurrence wins per rollout), assigns
    `+1 * (1 - rank / eff_max_tokens)` for `+GENE` and `-1 * (1 - rank / eff_max_tokens)`
    for `-GENE`, returning a dense `float32` vector `s in [-1, 1]^G`.
    """
    if not isinstance(rollout_text, str):
        raise ValueError(f"rollout_text must be a str, got {type(rollout_text).__name__}.")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1 when specified, got {max_tokens!r}.")

    genes = _validate_gene_vocabulary(gene_names)
    gene_to_idx = {sym: idx for idx, sym in enumerate(genes)}
    n_genes = len(genes)
    scores = np.zeros(n_genes, dtype=np.float32)

    cleaned = rollout_text
    for tag in _SPECIAL_ROLLOUT_TAGS:
        if tag in cleaned:
            cleaned = cleaned.replace(tag, " ")

    raw_tokens = cleaned.split()
    if not raw_tokens:
        return scores

    accepted: list[tuple[int, float]] = []
    seen_genes: set[str] = set()

    for tok in raw_tokens:
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            continue
        sign = 1.0 if tok[0] == "+" else -1.0
        sym = tok[1:]
        if sym in seen_genes:
            continue
        g_idx = gene_to_idx.get(sym)
        if g_idx is None:
            continue
        seen_genes.add(sym)
        accepted.append((g_idx, sign))

    if not accepted:
        return scores

    denom = float(max_tokens) if max_tokens is not None else float(len(accepted))
    for rank, (g_idx, sign) in enumerate(accepted):
        decay = max(0.0, 1.0 - float(rank) / denom)
        scores[g_idx] = np.float32(sign * decay)

    return np.clip(scores, np.float32(-1.0), np.float32(1.0))


def parse_rollout_batch(
    rollout_texts: Sequence[str],
    gene_names: Sequence[str],
    *,
    max_tokens: int | None = None,
) -> np.ndarray:
    """Parse a sequence of `R` stochastic CellGemma rollouts into `(R, G)` `float32` scores."""
    if len(rollout_texts) == 0:
        raise ValueError("rollout_texts must contain at least 1 rollout string.")
    genes = _validate_gene_vocabulary(gene_names)
    rows = [
        parse_residual_shift_tokens(text, genes, max_tokens=max_tokens) for text in rollout_texts
    ]
    return np.vstack(rows).astype(np.float32, copy=False)


def _extract_dense_log1p(
    source: np.ndarray | sp.spmatrix | pd.Series | ad.AnnData,
    genes: tuple[str, ...],
    *,
    name: str,
    allow_tier3_microenvironment: bool = False,
) -> tuple[np.ndarray, bool]:
    """Extract `(N, G)` float64 expression array and a flag indicating whether input was 1D."""
    n_genes = len(genes)
    if isinstance(source, ad.AnnData):
        assert_tier3_malignant_purity(
            source, allow_microenvironment_control=allow_tier3_microenvironment
        )
        if tuple(str(g) for g in source.var_names) != genes:
            raise ValueError(
                f"{name}.var_names do not match CellGemmaExpressionDecoder.gene_names."
            )
        if "log1p_norm" not in source.layers:
            raise KeyError(f"{name}.layers is missing required layer 'log1p_norm'.")
        layer = source.layers["log1p_norm"]
        arr = layer.toarray() if sp.issparse(layer) else np.asarray(layer)
        mat = np.asarray(arr, dtype=np.float64)
        was_1d = False
    elif isinstance(source, pd.Series):
        vals = [float(source.get(g, 0.0)) for g in genes]
        mat = np.asarray(vals, dtype=np.float64)[np.newaxis, :]
        was_1d = True
    else:
        raw = source.toarray() if sp.issparse(source) else np.asarray(source)
        if raw.ndim == 1:
            if raw.shape[0] != n_genes:
                raise ValueError(
                    f"1D {name} length {raw.shape[0]} does not match n_genes={n_genes}."
                )
            mat = np.asarray(raw, dtype=np.float64)[np.newaxis, :]
            was_1d = True
        elif raw.ndim == 2:
            if raw.shape[1] != n_genes:
                raise ValueError(
                    f"2D {name} column count {raw.shape[1]} does not match n_genes={n_genes}."
                )
            if raw.shape[0] < 1:
                raise ValueError(f"{name} must contain at least 1 row.")
            mat = np.asarray(raw, dtype=np.float64)
            was_1d = False
        else:
            raise ValueError(f"{name} must be 1D or 2D, got shape {raw.shape}.")

    if not np.isfinite(mat).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return mat, was_1d


@dataclass(frozen=True)
class FewShotCalibrationTriplet:
    """Held-in clinical control/treated calibration record for `CellGemma-FewShot-Aligned`."""

    control_log1p: np.ndarray | pd.Series | ad.AnnData
    mean_delta_global: np.ndarray | Mapping[str, float] | MeanDeltaGlobalArtifact
    signed_rank_scores: np.ndarray
    target_treated_log1p: np.ndarray | pd.Series | ad.AnnData
    sample_id: str = ""
    patient_id: str = ""
    obs_names: tuple[str, ...] = ()

    @classmethod
    def from_anndata_pair(
        cls,
        control_adata: ad.AnnData,
        treated_adata: ad.AnnData,
        *,
        mean_delta_global: np.ndarray | Mapping[str, float] | MeanDeltaGlobalArtifact,
        rollout_texts_or_scores: Sequence[str] | np.ndarray,
        allow_tier3_microenvironment: bool = False,
    ) -> FewShotCalibrationTriplet:
        """Construct a clinical calibration pair from matched pre/on-treatment AnnData slices."""
        assert_tier3_malignant_purity(
            control_adata, allow_microenvironment_control=allow_tier3_microenvironment
        )
        assert_tier3_malignant_purity(
            treated_adata, allow_microenvironment_control=allow_tier3_microenvironment
        )
        if not control_adata.var_names.equals(treated_adata.var_names):
            raise ValueError("control_adata and treated_adata must share identical var_names.")

        genes = tuple(str(g) for g in control_adata.var_names)
        if isinstance(rollout_texts_or_scores, np.ndarray):
            scores = np.asarray(rollout_texts_or_scores, dtype=np.float32)
            score_vec = scores.mean(axis=0) if scores.ndim == 2 else scores
        else:
            batch = parse_rollout_batch(list(rollout_texts_or_scores), genes)
            score_vec = batch.mean(axis=0)

        ctrl_mat, _ = _extract_dense_log1p(
            control_adata,
            genes,
            name="control_adata",
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        trt_mat, _ = _extract_dense_log1p(
            treated_adata,
            genes,
            name="treated_adata",
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )

        pids = sorted(
            set(control_adata.obs["patient_or_line_id"].astype(str).unique())
            | set(treated_adata.obs["patient_or_line_id"].astype(str).unique())
        )
        sids = sorted(
            set(control_adata.obs["sample_id"].astype(str).unique())
            | set(treated_adata.obs["sample_id"].astype(str).unique())
        )
        all_obs = tuple(str(c) for c in control_adata.obs_names) + tuple(
            str(c) for c in treated_adata.obs_names
        )

        return cls(
            control_log1p=ctrl_mat.mean(axis=0).astype(np.float32),
            mean_delta_global=mean_delta_global,
            signed_rank_scores=score_vec.astype(np.float32),
            target_treated_log1p=trt_mat.mean(axis=0).astype(np.float32),
            sample_id=",".join(sids),
            patient_id=",".join(pids),
            obs_names=all_obs,
        )


class CellGemmaExpressionDecoder:
    """Zero-Shot and Few-Shot Clinical ExpressionDecoder for `google/cellgemma-e4b`.

    Enforces exact `decoder_name` pairing with `MeanDeltaGlobalArtifact` (AGENTS.md Rule 3),
    decodes `(control_log1p, mean_delta_global, signed_rank_scores)` into continuous
    non-negative `float32` `log1p_norm` expression, and supports lightweight frozen-LLM
    `fit_few_shot(...)` clinical cross-assay calibration (`CellGemma-FewShot-Aligned`).
    """

    def __init__(
        self,
        gene_names: Sequence[str],
        *,
        decoder_name: str = "tahoe",
        residual_scale: float = 1.25,
        shared_alpha: float = 1.0,
        per_gene_alpha: float = 5.0,
    ) -> None:
        if not isinstance(decoder_name, str) or not decoder_name.strip():
            raise ValueError("decoder_name must be a non-empty string.")
        if not math.isfinite(residual_scale) or residual_scale < 0.0:
            raise ValueError(f"residual_scale must be finite and >= 0.0, got {residual_scale!r}.")
        if not math.isfinite(shared_alpha) or shared_alpha <= 0.0:
            raise ValueError(f"shared_alpha must be finite and > 0.0, got {shared_alpha!r}.")
        if not math.isfinite(per_gene_alpha) or per_gene_alpha <= 0.0:
            raise ValueError(f"per_gene_alpha must be finite and > 0.0, got {per_gene_alpha!r}.")

        self.gene_names: tuple[str, ...] = _validate_gene_vocabulary(gene_names)
        self.decoder_name: str = decoder_name
        self.residual_scale: float = float(residual_scale)
        self.shared_alpha: float = float(shared_alpha)
        self.per_gene_alpha: float = float(per_gene_alpha)

        # Shared cross-assay parameters: (w_ctrl, w_mean_delta, w_residual, w_bias)
        self.shared_weights_: np.ndarray = np.array(
            [1.0, 1.0, float(residual_scale), 0.0], dtype=np.float64
        )
        # Per-gene L2-shrunk adjustments around shared alignment
        self.per_gene_residual_offset_: np.ndarray = np.zeros(
            len(self.gene_names), dtype=np.float64
        )
        self.per_gene_bias_offset_: np.ndarray = np.zeros(len(self.gene_names), dtype=np.float64)

        self.is_few_shot_aligned_: bool = False
        self.calibration_obs_names_: frozenset[str] = frozenset()
        self.calibration_patient_ids_: frozenset[str] = frozenset()
        self.calibration_sample_ids_: frozenset[str] = frozenset()

    @property
    def n_genes(self) -> int:
        """Number of genes in the decoder vocabulary."""
        return len(self.gene_names)

    def _resolve_mean_delta_vector(
        self,
        mean_delta_global: np.ndarray | Mapping[str, float] | MeanDeltaGlobalArtifact,
        *,
        mean_delta_decoder_name: str | None = None,
    ) -> np.ndarray:
        """Validate decoder pairing and extract `(G,)` float64 `mean_delta_global` vector."""
        if isinstance(mean_delta_global, MeanDeltaGlobalArtifact):
            if (
                mean_delta_decoder_name is not None
                and mean_delta_decoder_name != mean_delta_global.decoder_name
            ):
                raise ValueError(
                    f"Conflicting mean_delta_decoder_name={mean_delta_decoder_name!r} vs "
                    f"MeanDeltaGlobalArtifact.decoder_name={mean_delta_global.decoder_name!r}."
                )
            if mean_delta_global.decoder_name != self.decoder_name:
                raise ValueError(
                    f"ExpressionDecoder mismatch: active decoder is {self.decoder_name!r}, "
                    f"but mean_delta_global was built for {mean_delta_global.decoder_name!r}."
                )
            mapping = mean_delta_global.gene_deltas
            vec = np.array([float(mapping.get(g, 0.0)) for g in self.gene_names], dtype=np.float64)
        elif isinstance(mean_delta_global, Mapping):
            if mean_delta_decoder_name is not None and mean_delta_decoder_name != self.decoder_name:
                raise ValueError(
                    f"ExpressionDecoder mismatch: active decoder is {self.decoder_name!r}, "
                    f"but mean_delta_global was built for {mean_delta_decoder_name!r}."
                )
            vec = np.array(
                [float(mean_delta_global.get(g, 0.0)) for g in self.gene_names], dtype=np.float64
            )
        else:
            if mean_delta_decoder_name is not None and mean_delta_decoder_name != self.decoder_name:
                raise ValueError(
                    f"ExpressionDecoder mismatch: active decoder is {self.decoder_name!r}, "
                    f"but mean_delta_global was built for {mean_delta_decoder_name!r}."
                )
            arr = np.asarray(mean_delta_global, dtype=np.float64)
            if arr.ndim != 1 or arr.shape[0] != self.n_genes:
                raise ValueError(
                    f"mean_delta_global array must have shape ({self.n_genes},), got {arr.shape}."
                )
            vec = arr

        if not np.isfinite(vec).all():
            raise ValueError("mean_delta_global contains NaN or infinite values.")
        return vec

    def _check_calibration_disjointness(
        self,
        *,
        eval_obs_names: Sequence[str] | None,
        eval_patient_ids: Sequence[str] | None,
        eval_sample_ids: Sequence[str] | None,
        strict_disjoint: bool,
    ) -> None:
        if not strict_disjoint or not self.is_few_shot_aligned_:
            return
        if eval_obs_names is not None and self.calibration_obs_names_:
            overlap = self.calibration_obs_names_.intersection(str(c) for c in eval_obs_names)
            if overlap:
                raise ValueError(
                    f"Few-shot calibration cell leakage detected: overlapping obs_names "
                    f"{sorted(overlap)[:5]}."
                )
        if eval_patient_ids is not None and self.calibration_patient_ids_:
            p_overlap = self.calibration_patient_ids_.intersection(
                str(p) for p in eval_patient_ids if str(p)
            )
            if p_overlap:
                raise ValueError(
                    f"Few-shot calibration patient/donor leakage detected: overlapping "
                    f"patient_or_line_id {sorted(p_overlap)}."
                )
        if eval_sample_ids is not None and self.calibration_sample_ids_:
            s_overlap = self.calibration_sample_ids_.intersection(
                str(s) for s in eval_sample_ids if str(s)
            )
            if s_overlap:
                raise ValueError(
                    f"Few-shot calibration sample leakage detected: overlapping "
                    f"sample_id {sorted(s_overlap)}."
                )

    def decode(
        self,
        control_log1p: np.ndarray | sp.spmatrix | pd.Series | ad.AnnData,
        mean_delta_global: np.ndarray | Mapping[str, float] | MeanDeltaGlobalArtifact,
        signed_rank_scores: np.ndarray,
        *,
        mean_delta_decoder_name: str | None = None,
        eval_obs_names: Sequence[str] | None = None,
        eval_patient_ids: Sequence[str] | None = None,
        eval_sample_ids: Sequence[str] | None = None,
        strict_disjoint: bool = True,
        allow_tier3_microenvironment: bool = False,
    ) -> np.ndarray:
        """Decode `(control_log1p, mean_delta_global, signed_rank_scores)` -> `log1p_norm`.

        Returns a `float32` vector `(G,)` when both `control_log1p` and `signed_rank_scores`
        are 1D, or a 2D `float32` matrix `(N, G)` when either input is 2D (e.g., `R=16`
        stochastic rollouts or `N` single cells), clamped strictly `>= 0.0`.
        """
        if isinstance(control_log1p, ad.AnnData):
            auto_obs = tuple(str(c) for c in control_log1p.obs_names)
            auto_pids = (
                tuple(str(p) for p in control_log1p.obs["patient_or_line_id"].astype(str).unique())
                if "patient_or_line_id" in control_log1p.obs.columns
                else None
            )
            auto_sids = (
                tuple(str(s) for s in control_log1p.obs["sample_id"].astype(str).unique())
                if "sample_id" in control_log1p.obs.columns
                else None
            )
            eval_obs_names = auto_obs if eval_obs_names is None else eval_obs_names
            eval_patient_ids = auto_pids if eval_patient_ids is None else eval_patient_ids
            eval_sample_ids = auto_sids if eval_sample_ids is None else eval_sample_ids

        self._check_calibration_disjointness(
            eval_obs_names=eval_obs_names,
            eval_patient_ids=eval_patient_ids,
            eval_sample_ids=eval_sample_ids,
            strict_disjoint=strict_disjoint,
        )

        ctrl_mat, ctrl_was_1d = _extract_dense_log1p(
            control_log1p,
            self.gene_names,
            name="control_log1p",
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        delta_vec = self._resolve_mean_delta_vector(
            mean_delta_global,
            mean_delta_decoder_name=mean_delta_decoder_name,
        )
        scores_mat, scores_was_1d = _extract_dense_log1p(
            signed_rank_scores,
            self.gene_names,
            name="signed_rank_scores",
        )

        if ctrl_mat.shape[0] != 1 and scores_mat.shape[0] != 1:
            if ctrl_mat.shape[0] != scores_mat.shape[0]:
                raise ValueError(
                    f"Row count mismatch between control_log1p ({ctrl_mat.shape[0]}) "
                    f"and signed_rank_scores ({scores_mat.shape[0]})."
                )

        w_ctrl, w_mean, w_res, w_bias = self.shared_weights_
        eff_res_gain = w_res + self.per_gene_residual_offset_
        eff_bias = w_bias + self.per_gene_bias_offset_

        raw_pred = (
            w_ctrl * ctrl_mat
            + w_mean * delta_vec[np.newaxis, :]
            + scores_mat * eff_res_gain[np.newaxis, :]
            + eff_bias[np.newaxis, :]
        )
        clamped = np.maximum(0.0, raw_pred).astype(np.float32, copy=False)
        if ctrl_was_1d and scores_was_1d:
            return clamped[0]
        return clamped

    def decode_rollout_texts(
        self,
        control_log1p: np.ndarray | sp.spmatrix | pd.Series | ad.AnnData,
        mean_delta_global: np.ndarray | Mapping[str, float] | MeanDeltaGlobalArtifact,
        rollout_texts: Sequence[str],
        *,
        max_tokens: int | None = None,
        mean_delta_decoder_name: str | None = None,
        eval_obs_names: Sequence[str] | None = None,
        eval_patient_ids: Sequence[str] | None = None,
        eval_sample_ids: Sequence[str] | None = None,
        strict_disjoint: bool = True,
        allow_tier3_microenvironment: bool = False,
    ) -> np.ndarray:
        """Parse `R` rollout strings and decode into `(R, G)` `float32` `log1p_norm` profiles."""
        score_batch = parse_rollout_batch(rollout_texts, self.gene_names, max_tokens=max_tokens)
        out = self.decode(
            control_log1p,
            mean_delta_global,
            score_batch,
            mean_delta_decoder_name=mean_delta_decoder_name,
            eval_obs_names=eval_obs_names,
            eval_patient_ids=eval_patient_ids,
            eval_sample_ids=eval_sample_ids,
            strict_disjoint=strict_disjoint,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        return out[np.newaxis, :] if out.ndim == 1 else out

    def fit_few_shot(
        self,
        calibration_triplets: Sequence[
            FewShotCalibrationTriplet | Mapping[str, Any] | tuple[Any, ...]
        ],
        *,
        allow_tier3_microenvironment: bool = False,
    ) -> CellGemmaExpressionDecoder:
        """Calibrate lightweight cross-assay linear scale/offset weights on held-in clinical pairs.

        Implements `CellGemma-FewShot-Aligned` (SPEC.md Section 5.2): keeps the 8B CellGemma
        rollouts frozen while fitting L2-regularized shared assay scale/gain/intercept weights
        around the zero-shot prior `(1, 1, residual_scale, 0)` plus shrunk per-gene residual
        gain and offset corrections. Records all calibration cell/patient/sample IDs so test
        decoding strictly rejects any calibration-to-test overlap.
        """
        if len(calibration_triplets) == 0:
            raise ValueError("calibration_triplets must contain at least 1 calibration pair.")

        ctrl_blocks: list[np.ndarray] = []
        delta_blocks: list[np.ndarray] = []
        score_blocks: list[np.ndarray] = []
        target_blocks: list[np.ndarray] = []

        cal_obs: set[str] = set()
        cal_patients: set[str] = set()
        cal_samples: set[str] = set()

        for idx, item in enumerate(calibration_triplets):
            if isinstance(item, FewShotCalibrationTriplet):
                trip = item
            elif isinstance(item, Mapping):
                trip = FewShotCalibrationTriplet(
                    control_log1p=item["control_log1p"],
                    mean_delta_global=item["mean_delta_global"],
                    signed_rank_scores=item["signed_rank_scores"],
                    target_treated_log1p=item["target_treated_log1p"],
                    sample_id=str(item.get("sample_id", "")),
                    patient_id=str(item.get("patient_id", "")),
                    obs_names=tuple(str(x) for x in item.get("obs_names", ())),
                )
            elif isinstance(item, tuple) and len(item) in (4, 5, 6, 7):
                trip = FewShotCalibrationTriplet(*item)
            else:
                raise ValueError(
                    f"calibration_triplets[{idx}] must be a FewShotCalibrationTriplet, mapping, "
                    "or 4+-tuple (control_log1p, mean_delta_global, signed_rank_scores, target)."
                )

            for maybe_adata in (trip.control_log1p, trip.target_treated_log1p):
                if isinstance(maybe_adata, ad.AnnData):
                    cal_obs.update(str(c) for c in maybe_adata.obs_names)
                    if "patient_or_line_id" in maybe_adata.obs.columns:
                        cal_patients.update(
                            str(p) for p in maybe_adata.obs["patient_or_line_id"].astype(str)
                        )
                    if "sample_id" in maybe_adata.obs.columns:
                        cal_samples.update(str(s) for s in maybe_adata.obs["sample_id"].astype(str))

            cal_obs.update(str(c) for c in trip.obs_names if str(c))
            if trip.patient_id:
                cal_patients.update(p.strip() for p in trip.patient_id.split(",") if p.strip())
            if trip.sample_id:
                cal_samples.update(s.strip() for s in trip.sample_id.split(",") if s.strip())

            c_mat, _ = _extract_dense_log1p(
                trip.control_log1p,
                self.gene_names,
                name=f"calibration[{idx}].control_log1p",
                allow_tier3_microenvironment=allow_tier3_microenvironment,
            )
            y_mat, _ = _extract_dense_log1p(
                trip.target_treated_log1p,
                self.gene_names,
                name=f"calibration[{idx}].target_treated_log1p",
                allow_tier3_microenvironment=allow_tier3_microenvironment,
            )
            s_mat, _ = _extract_dense_log1p(
                trip.signed_rank_scores,
                self.gene_names,
                name=f"calibration[{idx}].signed_rank_scores",
            )
            d_vec = self._resolve_mean_delta_vector(trip.mean_delta_global)

            # Align to condition pseudobulk if row counts differ across unpaired pre/ontx biopsies
            if c_mat.shape[0] != y_mat.shape[0]:
                c_mat = c_mat.mean(axis=0, keepdims=True)
                y_mat = y_mat.mean(axis=0, keepdims=True)
            if s_mat.shape[0] != c_mat.shape[0]:
                s_mat = np.repeat(s_mat.mean(axis=0, keepdims=True), repeats=c_mat.shape[0], axis=0)

            n_rows = c_mat.shape[0]
            ctrl_blocks.append(c_mat)
            delta_blocks.append(np.repeat(d_vec[np.newaxis, :], repeats=n_rows, axis=0))
            score_blocks.append(s_mat)
            target_blocks.append(y_mat)

        c_all = np.vstack(ctrl_blocks)  # (M, G)
        d_all = np.vstack(delta_blocks)  # (M, G)
        s_all = np.vstack(score_blocks)  # (M, G)
        y_all = np.vstack(target_blocks)  # (M, G)

        # Stage 1: Closed-form Ridge around zero-shot prior w0 = [1.0, 1.0, residual_scale, 0.0]
        w_prior = np.array([1.0, 1.0, self.residual_scale, 0.0], dtype=np.float64)
        design_shared = np.column_stack(
            [
                c_all.ravel(),
                d_all.ravel(),
                s_all.ravel(),
                np.ones(c_all.size, dtype=np.float64),
            ]
        )
        prior_pred = design_shared @ w_prior
        residual_flat = y_all.ravel() - prior_pred

        gram = design_shared.T @ design_shared + self.shared_alpha * np.eye(4, dtype=np.float64)
        rhs = design_shared.T @ residual_flat
        delta_w = np.linalg.solve(gram, rhs)
        shared_w = w_prior + delta_w
        # Enforce physically non-negative expression & residual gains
        shared_w[0] = max(0.0, float(shared_w[0]))
        shared_w[2] = max(0.0, float(shared_w[2]))

        # Stage 2: L2-shrunk per-gene residual gain & offset calibration
        shared_pred_mat = (
            shared_w[0] * c_all + shared_w[1] * d_all + shared_w[2] * s_all + shared_w[3]
        )
        rem_mat = y_all - shared_pred_mat  # (M, G)

        m_obs = float(c_all.shape[0])
        s_sq_sum = np.sum(s_all**2, axis=0)  # (G,)
        s_sum = np.sum(s_all, axis=0)  # (G,)
        sr_sum = np.sum(s_all * rem_mat, axis=0)  # (G,)
        r_sum = np.sum(rem_mat, axis=0)  # (G,)

        # Vectorized 2x2 Ridge solve per gene: [[sum(s^2) + alpha, sum(s)], [sum(s), M + alpha]]
        a11 = s_sq_sum + self.per_gene_alpha
        a12 = s_sum
        a22 = np.full(self.n_genes, m_obs + self.per_gene_alpha, dtype=np.float64)
        det = np.maximum(a11 * a22 - a12 * a12, 1e-12)

        gene_gain_offset = (a22 * sr_sum - a12 * r_sum) / det
        gene_bias_offset = (-a12 * sr_sum + a11 * r_sum) / det

        self.shared_weights_ = shared_w
        self.per_gene_residual_offset_ = gene_gain_offset
        self.per_gene_bias_offset_ = gene_bias_offset
        self.calibration_obs_names_ = frozenset(cal_obs)
        self.calibration_patient_ids_ = frozenset(cal_patients)
        self.calibration_sample_ids_ = frozenset(cal_samples)
        self.is_few_shot_aligned_ = True
        return self


def aggregate_subcluster_mixture_rollouts(
    subcluster_rollout_predictions: Mapping[str, np.ndarray],
    mixture_weights: Mapping[str, float],
    *,
    total_cells: int,
    seed: int = 42,
) -> np.ndarray:
    """Reconstruct a `(total_cells, n_genes)` single-cell distribution from Mode B rollouts.

    Allocates integer cell draws across Leiden `baseline_subcluster` groups proportionally to
    `mixture_weights` via :func:`allocate_mixture_rollouts` (guaranteeing rare positive-weight
    persister subclusters receive `>= 1` cell whenever `total_cells >= n_positive_subclusters`),
    then draws from each subcluster's `R` stochastic rollout profiles to preserve bimodal
    persister survivor tails (`SPEC.md` Section 5.2).
    """
    if total_cells < 1:
        raise ValueError(f"total_cells must be >= 1, got {total_cells}.")
    if len(subcluster_rollout_predictions) == 0:
        raise ValueError("subcluster_rollout_predictions must be non-empty.")

    pred_keys = set(subcluster_rollout_predictions.keys())
    weight_keys = set(mixture_weights.keys())
    if pred_keys != weight_keys:
        raise ValueError(
            f"Subcluster key mismatch between rollout predictions ({sorted(pred_keys)}) "
            f"and mixture_weights ({sorted(weight_keys)})."
        )

    ordered_ids = sorted(pred_keys)
    ordered_weights = [float(mixture_weights[cid]) for cid in ordered_ids]
    allocated_counts = allocate_mixture_rollouts(ordered_weights, total_cells)

    n_genes: int | None = None
    cleaned_rollouts: dict[str, np.ndarray] = {}
    for cid in ordered_ids:
        arr = np.asarray(subcluster_rollout_predictions[cid], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(
                f"Rollout prediction matrix for subcluster {cid!r} must be 1D or 2D non-empty, "
                f"got shape {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError(
                f"Rollout prediction matrix for subcluster {cid!r} contains NaN or infinite values."
            )
        if n_genes is None:
            n_genes = int(arr.shape[1])
        elif arr.shape[1] != n_genes:
            raise ValueError(
                f"Inconsistent gene dimension across subclusters: expected {n_genes}, "
                f"got {arr.shape[1]} for {cid!r}."
            )
        cleaned_rollouts[cid] = np.maximum(np.float32(0.0), arr)

    assert n_genes is not None
    rng = np.random.default_rng(seed)
    sampled_blocks: list[np.ndarray] = []

    for cid, count in zip(ordered_ids, allocated_counts, strict=True):
        if count == 0:
            continue
        roll_mat = cleaned_rollouts[cid]
        n_rollouts = roll_mat.shape[0]
        full_reps, rem = divmod(count, n_rollouts)
        if full_reps > 0:
            sampled_blocks.extend([roll_mat] * full_reps)
        if rem > 0:
            chosen = rng.choice(n_rollouts, size=rem, replace=False)
            sampled_blocks.append(roll_mat[chosen])

    reconstructed = np.vstack(sampled_blocks).astype(np.float32, copy=False)
    if reconstructed.shape != (total_cells, n_genes):
        raise AssertionError(
            f"Expected reconstructed shape {(total_cells, n_genes)}, got {reconstructed.shape}."
        )
    return reconstructed
