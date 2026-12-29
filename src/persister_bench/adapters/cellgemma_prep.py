# SPDX-License-Identifier: Apache-2.0
"""CellGemma (google/cellgemma-e4b) prompt formatter and subcluster-mixture builder.

Implements SPEC.md Section 5.2 and AGENTS.md Rule 3 invariants without importing
`transformers` into the core PersisterBench harness environment.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from persister_bench.schema import assert_tier3_malignant_purity, canonicalize_smiles

CELLGEMMA_PREAMBLE: str = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in "
    "'Mean Global prediction:' and you need to predict the residual from "
    "that mean to the true final expression."
)

CELLGEMMA_TOP_K_DEFAULT: int = 1000
CELLGEMMA_TARGET_SUM_DEFAULT: float = 1e4

_PROMPT_PREFIX: str = "<bos><|turn>user\n"
_PROMPT_TURN_END: str = "<turn|>\n<|turn>model\n"
_PROMPT_TARGET_SUFFIX: str = "\nTarget: <turn|>\n<|turn>model\n"

_HGNC_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9-]*$")
_ENSEMBL_PREFIX_RE = re.compile(r"^ENSG\d")
_SYSTEM_LINE_RE = re.compile(r"(?:^|\n|<\|turn>)\s*system\s*(?:\n|$)", re.IGNORECASE)

_FORBIDDEN_THINK_TAGS: tuple[str, ...] = (
    "<|think|>",
    "<|think>",
    "<think|>",
    "<think>",
    "</think>",
    "<|thought|>",
    "<|thought>",
    "<thought|>",
    "<thought>",
    "</thought>",
)

_ALLOWED_PERTURBATION_TYPES: frozenset[str] = frozenset(
    {"small_molecule", "genetic", "clinical_regimen", "combination"}
)


def _is_valid_hgnc_symbol(symbol: str) -> bool:
    """Return True iff `symbol` is a strict uppercase HGNC gene symbol and not an Ensembl ID."""
    if not isinstance(symbol, str) or not symbol:
        return False
    if _ENSEMBL_PREFIX_RE.match(symbol):
        return False
    return symbol == symbol.upper() and bool(_HGNC_SYMBOL_RE.match(symbol))


def _assert_valid_hgnc_symbol(symbol: str, *, context: str) -> None:
    """Raise ValueError if `symbol` is not a valid uppercase HGNC gene symbol."""
    if not _is_valid_hgnc_symbol(symbol):
        raise ValueError(
            f"Invalid gene symbol {symbol!r} in {context}: must be uppercase HGNC "
            "(never lowercase or Ensembl 'ENSG...' ID)."
        )


def _format_concentration_um(concentration_um: float) -> str:
    """Format a positive micromolar concentration cleanly without NaN/inf or negative values."""
    val = float(concentration_um)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"concentration_um must be a finite float strictly > 0.0, got {concentration_um!r}."
        )
    return f"{val:g}"


@dataclass(frozen=True)
class CellGemmaSamplingConfig:
    """Default stochastic rollout configuration for google/cellgemma-e4b (SPEC.md Section 5.2)."""

    do_sample: bool = True
    temperature: float = 0.7
    max_new_tokens: int = 8192
    n_rollouts: int = 16

    def __post_init__(self) -> None:
        if self.temperature < 0.0 or not math.isfinite(self.temperature):
            raise ValueError(f"temperature must be finite and >= 0.0, got {self.temperature!r}.")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens!r}.")
        if self.n_rollouts < 1:
            raise ValueError(f"n_rollouts must be >= 1, got {self.n_rollouts!r}.")


@dataclass(frozen=True)
class MeanDeltaGlobalArtifact:
    """Dataset-wide mean delta vector paired with a specific ExpressionDecoder."""

    decoder_name: str
    gene_deltas: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.decoder_name, str) or not self.decoder_name.strip():
            raise ValueError("MeanDeltaGlobalArtifact.decoder_name must be a non-empty string.")


@dataclass(frozen=True)
class PerturbationSpec:
    """Structured perturbation condition for CellGemma prompt generation."""

    perturbation_type: str
    drug_name: str = ""
    drug_smiles: str = ""
    concentration_um: float | None = None
    target_gene: str = ""
    allow_missing_smiles: bool = False

    @classmethod
    def from_obs(
        cls,
        obs_or_adata: ad.AnnData | pd.DataFrame,
        *,
        allow_missing_smiles: bool = False,
    ) -> PerturbationSpec:
        """Extract a single homogeneous non-control PerturbationSpec from `.obs` or `AnnData`."""
        obs = obs_or_adata.obs if isinstance(obs_or_adata, ad.AnnData) else obs_or_adata
        if len(obs) == 0:
            raise ValueError("Cannot extract PerturbationSpec from empty observations.")

        required_cols = ("perturbation_type", "drug_name", "drug_smiles", "concentration_um")
        for col in required_cols:
            if col not in obs.columns:
                raise KeyError(f"obs is missing required column {col!r}.")

        pert_types = obs["perturbation_type"].astype(str).unique().tolist()
        if len(pert_types) != 1:
            raise ValueError(f"Expected a single homogeneous perturbation_type, got {pert_types}.")
        pert_type = pert_types[0]
        if pert_type == "control":
            raise ValueError("Cannot build a CellGemma perturbation prompt for 'control' cells.")

        drug_names = obs["drug_name"].astype(str).unique().tolist()
        if len(drug_names) != 1:
            raise ValueError(f"Expected a single homogeneous drug_name, got {drug_names}.")
        drug_name = drug_names[0]

        smiles_vals = obs["drug_smiles"].astype(str).unique().tolist()
        if len(smiles_vals) != 1:
            raise ValueError(f"Expected a single homogeneous drug_smiles, got {smiles_vals}.")
        drug_smiles = smiles_vals[0]

        conc_arr = obs["concentration_um"].to_numpy(dtype=np.float64)
        if not np.allclose(conc_arr, conc_arr[0], rtol=0.0, atol=1e-12):
            raise ValueError(
                "Expected a single homogeneous concentration_um across condition cells."
            )
        conc_val = float(conc_arr[0])

        if pert_type == "genetic":
            return cls(
                perturbation_type="genetic",
                drug_name=drug_name,
                target_gene=drug_name,
            )

        return cls(
            perturbation_type=pert_type,
            drug_name=drug_name,
            drug_smiles=drug_smiles,
            concentration_um=conc_val if conc_val > 0.0 or pert_type == "small_molecule" else None,
            allow_missing_smiles=allow_missing_smiles,
        )


@dataclass(frozen=True)
class CellGemmaSubclusterPrompt:
    """Formatted CellGemma prompt and mixture metadata for one group or Leiden subcluster."""

    subcluster_id: str
    n_cells: int
    mixture_weight: float
    n_rollouts: int
    allocated_mixture_rollouts: int
    prompt: str
    source_genes: tuple[str, ...]
    mean_global_genes: tuple[str, ...]


@dataclass(frozen=True)
class CellGemmaPromptBundle:
    """Prompt bundle returned by Mode A (whole-sample) and Mode B (subcluster-mixture) builders."""

    mode: str
    decoder_name: str
    total_control_cells: int
    sampling_config: CellGemmaSamplingConfig
    subcluster_prompts: tuple[CellGemmaSubclusterPrompt, ...]

    @property
    def prompt(self) -> str:
        """Return the single prompt string for Mode A (or 1-subcluster) bundles."""
        if len(self.subcluster_prompts) != 1:
            raise ValueError(
                f"Bundle contains {len(self.subcluster_prompts)} subcluster prompts; "
                "iterate over `.subcluster_prompts`."
            )
        return self.subcluster_prompts[0].prompt

    @property
    def source_genes(self) -> tuple[str, ...]:
        """Return the single `Source:` gene tuple for Mode A (or 1-subcluster) bundles."""
        if len(self.subcluster_prompts) != 1:
            raise ValueError(
                f"Bundle contains {len(self.subcluster_prompts)} subcluster prompts; "
                "access `.source_genes` on each element of `.subcluster_prompts`."
            )
        return self.subcluster_prompts[0].source_genes

    @property
    def mean_global_genes(self) -> tuple[str, ...]:
        """Return the single `Mean Global prediction:` gene tuple for Mode A bundles."""
        if len(self.subcluster_prompts) != 1:
            raise ValueError(
                f"Bundle contains {len(self.subcluster_prompts)} subcluster prompts; "
                "access `.mean_global_genes` on each element of `.subcluster_prompts`."
            )
        return self.subcluster_prompts[0].mean_global_genes


def allocate_mixture_rollouts(weights: Sequence[float], total_rollouts: int) -> tuple[int, ...]:
    """Deterministically allocate integer Monte Carlo rollouts summing to `total_rollouts`.

    Uses largest-remainder rounding with deterministic tie-breaking by subcluster index,
    and guarantees at least 1 rollout per positive-weight subcluster whenever
    `total_rollouts >= n_positive_subclusters`.
    """
    if total_rollouts < 1:
        raise ValueError(f"total_rollouts must be >= 1, got {total_rollouts}.")
    if len(weights) == 0:
        raise ValueError("weights must be non-empty.")

    w = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(w).all() or (w < 0.0).any():
        raise ValueError("Mixture weights must be finite and non-negative.")
    w_sum = float(w.sum())
    if not math.isclose(w_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Mixture weights must sum to 1.0, got {w_sum:.8f}.")

    w_norm = w / w_sum
    pos_indices = [i for i, val in enumerate(w_norm) if val > 0.0]

    if total_rollouts >= len(pos_indices):
        # Guarantee >= 1 rollout per non-empty subcluster if floor rounds down to 0
        exact = w_norm * float(total_rollouts)
        floors = np.floor(exact).astype(int)
        for idx in pos_indices:
            if floors[idx] == 0:
                floors[idx] = 1

        diff = total_rollouts - int(floors.sum())
        remainders = exact - floors.astype(np.float64)
        if diff > 0:
            order = sorted(pos_indices, key=lambda i: (-remainders[i], i))
            for i in order[:diff]:
                floors[i] += 1
        elif diff < 0:
            reducible = [i for i in pos_indices if floors[i] > 1]
            order = sorted(reducible, key=lambda i: (remainders[i], -floors[i], i))
            idx_ptr = 0
            while diff < 0:
                cand = order[idx_ptr % len(order)]
                if floors[cand] > 1:
                    floors[cand] -= 1
                    diff += 1
                idx_ptr += 1
        return tuple(int(x) for x in floors.tolist())

    exact = w_norm * float(total_rollouts)
    floors = np.floor(exact).astype(int)
    remainder_needed = total_rollouts - int(floors.sum())
    remainders = exact - floors.astype(np.float64)
    order = sorted(range(len(w_norm)), key=lambda i: (-remainders[i], i))
    for i in order[:remainder_needed]:
        floors[i] += 1
    return tuple(int(x) for x in floors.tolist())


def compute_pseudobulk_log1p(
    adata: ad.AnnData,
    *,
    target_sum: float = CELLGEMMA_TARGET_SUM_DEFAULT,
    require_in_vocab: bool = False,
    allow_microenvironment_control: bool = False,
) -> pd.Series:
    """Compute pseudobulk library-size normalized `log1p` expression from raw integer `.X` counts.

    Parameters
    ----------
    adata
        Input AnnData slice containing raw integer UMI counts in `.X`.
    target_sum
        Library-size normalization target before `log1p` (default `1e4`).
    require_in_vocab
        If True, additionally require `adata.var["in_cellgemma_vocab"] == True`.
    allow_microenvironment_control
        Forwarded to `assert_tier3_malignant_purity`.

    Returns
    -------
    pd.Series
        `float64` Series of pseudobulk `log1p` expression indexed by uppercase protein-coding
        HGNC gene symbols.
    """
    if adata.n_obs == 0:
        raise ValueError("Cannot compute pseudobulk on an empty AnnData (0 cells).")
    if target_sum <= 0.0 or not math.isfinite(target_sum):
        raise ValueError(f"target_sum must be finite and > 0.0, got {target_sum!r}.")

    assert_tier3_malignant_purity(
        adata, allow_microenvironment_control=allow_microenvironment_control
    )

    if "is_protein_coding" not in adata.var.columns:
        raise KeyError("adata.var is missing required boolean column 'is_protein_coding'.")
    pc_series = adata.var["is_protein_coding"]
    if pc_series.isna().any() or not pd.api.types.is_bool_dtype(pc_series.dtype):
        raise ValueError("adata.var['is_protein_coding'] must be a non-null boolean column.")

    gene_mask = pc_series.to_numpy(dtype=bool)
    if require_in_vocab:
        if "in_cellgemma_vocab" not in adata.var.columns:
            raise KeyError("adata.var is missing required boolean column 'in_cellgemma_vocab'.")
        vocab_series = adata.var["in_cellgemma_vocab"]
        if vocab_series.isna().any() or not pd.api.types.is_bool_dtype(vocab_series.dtype):
            raise ValueError("adata.var['in_cellgemma_vocab'] must be a non-null boolean column.")
        gene_mask = gene_mask & vocab_series.to_numpy(dtype=bool)

    if not bool(gene_mask.any()):
        raise ValueError("No protein-coding genes remain after filtering.")

    retained_symbols = [str(sym) for sym in adata.var_names[gene_mask]]
    if len(set(retained_symbols)) != len(retained_symbols):
        raise ValueError("Retained protein-coding gene symbols in adata.var_names must be unique.")
    for sym in retained_symbols:
        _assert_valid_hgnc_symbol(sym, context="retained protein-coding adata.var_names")

    raw_x = adata.X
    if raw_x is None:
        raise ValueError("adata.X must contain raw UMI counts (got None).")

    sub_x = raw_x[:, gene_mask]
    if sp.issparse(sub_x):
        sub_csr = sub_x.tocsr()
        data = sub_csr.data
        if data.size > 0:
            if not np.isfinite(data).all() or (data < 0).any():
                raise ValueError("adata.X must contain finite, non-negative raw integer counts.")
            if np.issubdtype(data.dtype, np.floating) and not np.array_equal(np.floor(data), data):
                raise ValueError(
                    "adata.X contains non-integer float values; never pseudobulk pre-logged counts."
                )
        raw_gene_sums = np.asarray(sub_csr.sum(axis=0), dtype=np.float64).ravel()
    else:
        arr = np.asarray(sub_x)
        if arr.size > 0:
            if not np.isfinite(arr).all() or (arr < 0).any():
                raise ValueError("adata.X must contain finite, non-negative raw integer counts.")
            if np.issubdtype(arr.dtype, np.floating) and not np.array_equal(np.floor(arr), arr):
                raise ValueError(
                    "adata.X contains non-integer float values; never pseudobulk pre-logged counts."
                )
        raw_gene_sums = np.asarray(arr.sum(axis=0), dtype=np.float64).ravel()

    total_umi = float(raw_gene_sums.sum())
    if total_umi <= 0.0:
        raise ValueError(
            "Pseudobulk group has zero total UMI counts across retained protein-coding genes."
        )

    norm_counts = (raw_gene_sums / total_umi) * float(target_sum)
    log1p_vals = np.log1p(norm_counts)
    return pd.Series(
        log1p_vals,
        index=pd.Index(retained_symbols, name="gene_symbol"),
        dtype=np.float64,
    )


def rank_top_genes(
    expression: pd.Series | Mapping[str, float],
    *,
    top_k: int = CELLGEMMA_TOP_K_DEFAULT,
) -> tuple[str, ...]:
    """Return top `top_k` uppercase HGNC genes with expression strictly `> 0.0`.

    Genes are ordered highest-to-lowest expression with deterministic alphabetical
    tie-breaking so generated prompts are 100% reproducible.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")

    items = expression.items() if isinstance(expression, pd.Series) else expression.items()
    positive_entries: list[tuple[float, str]] = []
    seen: set[str] = set()

    for raw_sym, raw_val in items:
        if not isinstance(raw_sym, str):
            raise ValueError(f"Gene symbol key must be str, got {type(raw_sym).__name__}.")
        _assert_valid_hgnc_symbol(raw_sym, context="rank_top_genes")
        if raw_sym in seen:
            raise ValueError(f"Duplicate gene symbol {raw_sym!r} in expression mapping.")
        seen.add(raw_sym)

        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite expression value {raw_val!r} for gene {raw_sym!r}.")
        if val > 0.0:
            positive_entries.append((val, raw_sym))

    positive_entries.sort(key=lambda pair: (-pair[0], pair[1]))
    return tuple(sym for _, sym in positive_entries[:top_k])


def compute_mean_global_shifted_log1p(
    control_log1p: pd.Series,
    mean_delta_global: Mapping[str, float] | MeanDeltaGlobalArtifact,
    *,
    decoder_name: str = "tahoe",
    mean_delta_decoder_name: str | None = None,
) -> pd.Series:
    """Compute `max(0, control_log1p + mean_delta_global)` while enforcing decoder pairing."""
    if not isinstance(decoder_name, str) or not decoder_name.strip():
        raise ValueError("decoder_name must be a non-empty string.")

    if isinstance(mean_delta_global, MeanDeltaGlobalArtifact):
        artifact_decoder = mean_delta_global.decoder_name
        if mean_delta_decoder_name is not None and mean_delta_decoder_name != artifact_decoder:
            raise ValueError(
                f"Conflicting mean_delta_decoder_name={mean_delta_decoder_name!r} vs "
                f"MeanDeltaGlobalArtifact.decoder_name={artifact_decoder!r}."
            )
        if artifact_decoder != decoder_name:
            raise ValueError(
                f"ExpressionDecoder mismatch: active decoder is {decoder_name!r}, "
                f"but mean_delta_global was built for {artifact_decoder!r}."
            )
        deltas = mean_delta_global.gene_deltas
    else:
        if mean_delta_decoder_name is not None and mean_delta_decoder_name != decoder_name:
            raise ValueError(
                f"ExpressionDecoder mismatch: active decoder is {decoder_name!r}, "
                f"but mean_delta_global was built for {mean_delta_decoder_name!r}."
            )
        deltas = mean_delta_global

    genes = [str(g) for g in control_log1p.index]
    for g in genes:
        _assert_valid_hgnc_symbol(g, context="control_log1p.index")

    ctrl_vals = control_log1p.to_numpy(dtype=np.float64)
    if not np.isfinite(ctrl_vals).all():
        raise ValueError("control_log1p contains NaN or infinite values.")

    delta_vec = np.array([float(deltas.get(g, 0.0)) for g in genes], dtype=np.float64)
    if not np.isfinite(delta_vec).all():
        raise ValueError("mean_delta_global contains NaN or infinite delta values.")

    shifted = np.maximum(0.0, ctrl_vals + delta_vec)
    return pd.Series(shifted, index=control_log1p.index.copy(), dtype=np.float64)


def _format_perturbation_block(
    perturbation: PerturbationSpec,
    *,
    kg_sentences: Mapping[str, str] | None = None,
    require_kg_sentence: bool = False,
) -> str:
    """Format the perturbation metadata lines inside a CellGemma prompt."""
    p_type = perturbation.perturbation_type
    if p_type == "control":
        raise ValueError("Cannot format a CellGemma perturbation prompt for 'control' condition.")
    if p_type not in _ALLOWED_PERTURBATION_TYPES:
        allowed_sorted = sorted(_ALLOWED_PERTURBATION_TYPES)
        raise ValueError(
            f"Unsupported perturbation_type {p_type!r}; expected one of {allowed_sorted}."
        )

    if p_type == "small_molecule":
        drug_name = perturbation.drug_name.strip()
        if not drug_name or drug_name.lower() == "control":
            raise ValueError(
                f"Invalid drug_name {perturbation.drug_name!r} for small_molecule prompt."
            )
        if "\n" in drug_name or "\r" in drug_name:
            raise ValueError("drug_name must not contain newline characters.")

        raw_smiles = perturbation.drug_smiles
        canon_smiles = canonicalize_smiles(raw_smiles)
        if canon_smiles != raw_smiles:
            raise ValueError(
                f"drug_smiles must be canonical RDKit isomeric SMILES: got {raw_smiles!r}, "
                f"expected {canon_smiles!r}."
            )
        if perturbation.concentration_um is None:
            raise ValueError("concentration_um is required (> 0) for small_molecule prompts.")
        conc_str = _format_concentration_um(perturbation.concentration_um)
        return f"Drug name: {drug_name}\nDrug SMILES: {canon_smiles}\nConcentration: {conc_str} uM"

    if p_type == "genetic":
        target_gene = (perturbation.target_gene or perturbation.drug_name).strip()
        _assert_valid_hgnc_symbol(target_gene, context="genetic knockdown target_gene")

        lines = [f"Gene knockdown: {target_gene}"]
        if kg_sentences is not None and target_gene in kg_sentences:
            kg_entry = str(kg_sentences[target_gene]).strip()
            if not kg_entry:
                raise ValueError(f"kg_sentences entry for {target_gene!r} must not be empty.")
            if "\n" in kg_entry or "\r" in kg_entry:
                raise ValueError(f"kg_sentences entry for {target_gene!r} must be a single line.")
            lines.append(kg_entry)
        elif require_kg_sentence:
            raise KeyError(f"Missing required kg_sentences entry for target_gene {target_gene!r}.")
        return "\n".join(lines)

    # clinical_regimen or combination
    drug_name = perturbation.drug_name.strip()
    if not drug_name or drug_name.lower() == "control":
        raise ValueError(f"Invalid drug_name {perturbation.drug_name!r} for {p_type} prompt.")
    if "\n" in drug_name or "\r" in drug_name:
        raise ValueError("drug_name must not contain newline characters.")

    lines = [f"Drug name: {drug_name}"]
    if perturbation.drug_smiles:
        canon_smiles = canonicalize_smiles(perturbation.drug_smiles)
        if canon_smiles != perturbation.drug_smiles:
            raise ValueError(
                f"drug_smiles must be canonical RDKit isomeric SMILES: "
                f"got {perturbation.drug_smiles!r}, expected {canon_smiles!r}."
            )
        lines.append(f"Drug SMILES: {canon_smiles}")
    elif not perturbation.allow_missing_smiles:
        raise ValueError(
            f"{p_type} prompt is missing drug_smiles; pass allow_missing_smiles=True when "
            "formatting multi-agent clinical regimens without a single SMILES."
        )

    if perturbation.concentration_um is not None and perturbation.concentration_um > 0.0:
        conc_str = _format_concentration_um(perturbation.concentration_um)
        lines.append(f"Concentration: {conc_str} uM")
    elif perturbation.concentration_um is not None and perturbation.concentration_um < 0.0:
        raise ValueError(
            f"concentration_um cannot be negative, got {perturbation.concentration_um!r}."
        )

    return "\n".join(lines)


def format_cellgemma_prompt(
    *,
    perturbation: PerturbationSpec,
    source_genes: Sequence[str],
    mean_global_genes: Sequence[str],
    kg_sentences: Mapping[str, str] | None = None,
    require_kg_sentence: bool = False,
) -> str:
    """Assemble and validate an exact Gemma 4 non-conversational CellGemma prompt."""
    if len(source_genes) == 0:
        raise ValueError("source_genes must contain at least 1 expressed protein-coding gene.")
    if len(mean_global_genes) == 0:
        raise ValueError("mean_global_genes must contain at least 1 expressed protein-coding gene.")

    pert_block = _format_perturbation_block(
        perturbation,
        kg_sentences=kg_sentences,
        require_kg_sentence=require_kg_sentence,
    )
    source_str = " ".join(source_genes)
    mean_global_str = " ".join(mean_global_genes)

    inner_prompt = (
        f"{CELLGEMMA_PREAMBLE}\n\n"
        f"{pert_block}\n"
        f"Source: {source_str}\n"
        f"Mean Global prediction: {mean_global_str}\n"
        f"Target: "
    )
    prompt = f"{_PROMPT_PREFIX}{inner_prompt}{_PROMPT_TURN_END}"
    validate_cellgemma_prompt(prompt)
    return prompt


def _validate_gene_sentence_line(raw_gene_line: str, *, section_name: str) -> None:
    """Validate space-separated uppercase HGNC gene tokens on a Source or Mean Global line."""
    if not raw_gene_line or "\n" in raw_gene_line or "\r" in raw_gene_line:
        raise ValueError(f"{section_name} line must be a single non-empty line of gene symbols.")
    if raw_gene_line != raw_gene_line.strip():
        raise ValueError(f"{section_name} line contains unexpected leading or trailing whitespace.")

    tokens = raw_gene_line.split(" ")
    if any(tok == "" for tok in tokens):
        raise ValueError(f"{section_name} line contains consecutive spaces.")
    if len(tokens) == 0 or len(tokens) > CELLGEMMA_TOP_K_DEFAULT:
        raise ValueError(
            f"{section_name} must contain between 1 and {CELLGEMMA_TOP_K_DEFAULT} genes, "
            f"got {len(tokens)}."
        )
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"{section_name} contains duplicate gene symbols.")

    for tok in tokens:
        _assert_valid_hgnc_symbol(tok, context=section_name)


def validate_cellgemma_prompt(prompt: str) -> None:
    """Enforce all `google/cellgemma-e4b` prompt structure, tag, and gene-symbol invariants.

    Raises
    ------
    ValueError
        If any turn delimiter, `<bos>` count, forbidden tag, section ordering, or HGNC symbol
        invariant is violated.
    """
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("CellGemma prompt must be a non-empty string.")

    bos_count = prompt.count("<bos>")
    if bos_count != 1:
        raise ValueError(
            f"CellGemma prompt must contain exactly 1 '<bos>' token, found {bos_count}."
        )

    lower_prompt = prompt.lower()
    if "<|turn>system" in lower_prompt or _SYSTEM_LINE_RE.search(prompt):
        raise ValueError(
            "System prompt tags ('<|turn>system' / 'system\\n') are strictly forbidden."
        )

    for tag in _FORBIDDEN_THINK_TAGS:
        if tag in lower_prompt:
            raise ValueError(
                f"Reasoning/thinking tag {tag!r} is strictly forbidden in CellGemma prompts."
            )

    if not prompt.startswith(_PROMPT_PREFIX):
        raise ValueError(f"CellGemma prompt must start with {_PROMPT_PREFIX!r}.")
    if not prompt.endswith(_PROMPT_TARGET_SUFFIX):
        raise ValueError(f"CellGemma prompt must end with {_PROMPT_TARGET_SUFFIX!r}.")

    if prompt.count("<|turn>user\n") != 1:
        raise ValueError("CellGemma prompt must contain exactly one '<|turn>user\\n' turn header.")
    if prompt.count("<turn|>") != 1:
        raise ValueError("CellGemma prompt must contain exactly one '<turn|>' turn closer.")
    if prompt.count("<|turn>model\n") != 1:
        raise ValueError(
            "CellGemma prompt must contain exactly one '<|turn>model\\n' generation header."
        )

    idx_preamble = prompt.find(CELLGEMMA_PREAMBLE)
    if idx_preamble != len(_PROMPT_PREFIX):
        raise ValueError(
            "CellGemma prompt must begin immediately with the verbatim CELLGEMMA_PREAMBLE "
            "after '<bos><|turn>user\\n'."
        )

    has_drug_header = "\nDrug name: " in prompt
    has_kd_header = "\nGene knockdown: " in prompt
    if has_drug_header == has_kd_header:
        raise ValueError(
            "CellGemma prompt must include exactly one perturbation header "
            "('Drug name: ' or 'Gene knockdown: ')."
        )
    pert_marker = "\nDrug name: " if has_drug_header else "\nGene knockdown: "
    idx_pert = prompt.find(pert_marker)

    if prompt.count("\nSource: ") != 1:
        raise ValueError("CellGemma prompt must contain exactly one '\\nSource: ' section.")
    if prompt.count("\nMean Global prediction: ") != 1:
        raise ValueError(
            "CellGemma prompt must contain exactly one '\\nMean Global prediction: ' section."
        )
    if prompt.count("\nTarget: ") != 1:
        raise ValueError("CellGemma prompt must contain exactly one '\\nTarget: ' section.")

    idx_source = prompt.find("\nSource: ")
    idx_mean = prompt.find("\nMean Global prediction: ")
    idx_target = prompt.find(_PROMPT_TARGET_SUFFIX)

    if not (0 < idx_preamble < idx_pert < idx_source < idx_mean < idx_target):
        raise ValueError(
            "CellGemma prompt violates strict monotonic section order: "
            "preamble -> perturbation -> Source: -> Mean Global prediction: -> Target:."
        )

    # Validate perturbation block between preamble and Source:
    preamble_end = idx_preamble + len(CELLGEMMA_PREAMBLE)
    between_preamble_and_pert = prompt[preamble_end:idx_pert]
    if between_preamble_and_pert not in ("", "\n"):
        raise ValueError("Unexpected text between CELLGEMMA_PREAMBLE and perturbation header.")

    pert_section = prompt[idx_pert + 1 : idx_source]
    pert_lines = pert_section.split("\n")
    if has_drug_header:
        drug_val = pert_lines[0][len("Drug name: ") :].strip()
        if not drug_val or drug_val.lower() == "control":
            raise ValueError("Drug name in perturbation block must be non-empty and not 'control'.")
        for extra_line in pert_lines[1:]:
            if extra_line.startswith("Drug SMILES: "):
                smi = extra_line[len("Drug SMILES: ") :]
                canon = canonicalize_smiles(smi)
                if canon != smi:
                    raise ValueError(
                        f"Non-canonical SMILES in prompt: {smi!r} (expected {canon!r})."
                    )
            elif extra_line.startswith("Concentration: "):
                if not extra_line.endswith(" uM"):
                    raise ValueError(f"Concentration line must end with ' uM': {extra_line!r}.")
                conc_num = extra_line[len("Concentration: ") : -len(" uM")]
                _format_concentration_um(float(conc_num))
            else:
                raise ValueError(f"Unexpected line in chemical perturbation block: {extra_line!r}.")
    else:
        kd_gene = pert_lines[0][len("Gene knockdown: ") :].strip()
        _assert_valid_hgnc_symbol(kd_gene, context="Gene knockdown prompt header")
        if len(pert_lines) > 2:
            raise ValueError("Genetic perturbation block must contain at most 1 KG summary line.")
        if len(pert_lines) == 2 and not pert_lines[1].strip():
            raise ValueError("Genetic perturbation KG summary line must not be blank.")

    source_genes_str = prompt[idx_source + len("\nSource: ") : idx_mean]
    mean_genes_str = prompt[idx_mean + len("\nMean Global prediction: ") : idx_target]

    _validate_gene_sentence_line(source_genes_str, section_name="Source:")
    _validate_gene_sentence_line(mean_genes_str, section_name="Mean Global prediction:")


def _extract_first_sequence_ids(encoded: Any) -> list[int] | None:
    """Extract the first token-ID sequence from a tokenizer output mapping or object."""
    input_ids: Any = None
    if isinstance(encoded, Mapping) and "input_ids" in encoded:
        input_ids = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        input_ids = encoded.input_ids

    if input_ids is None:
        return None

    if hasattr(input_ids, "tolist"):
        seq = input_ids.tolist()
    elif isinstance(input_ids, Sequence) and not isinstance(input_ids, (str, bytes)):
        seq = list(input_ids)
    else:
        return None

    if len(seq) == 0:
        return []
    if isinstance(seq[0], list):
        return [int(tok) for tok in seq[0]]
    if isinstance(seq[0], Sequence) and not isinstance(seq[0], (str, bytes)):
        return [int(tok) for tok in seq[0]]
    return [int(tok) for tok in seq]


def tokenize_cellgemma_prompt(
    prompt: str,
    tokenizer: Callable[..., Any],
    **tokenizer_kwargs: Any,
) -> Any:
    """Validate and tokenize a CellGemma prompt strictly with `add_special_tokens=False`.

    Parameters
    ----------
    prompt
        Formatted CellGemma prompt string starting with `<bos><|turn>user\\n`.
    tokenizer
        Callable tokenizer (e.g., Hugging Face `AutoTokenizer` inside isolated runner or mock).
    **tokenizer_kwargs
        Forwarded to `tokenizer(..., add_special_tokens=False)`. Passing
        `add_special_tokens=True` raises `ValueError`.
    """
    validate_cellgemma_prompt(prompt)

    if "add_special_tokens" in tokenizer_kwargs:
        passed_flag = tokenizer_kwargs.pop("add_special_tokens")
        if passed_flag is not False:
            raise ValueError(
                "add_special_tokens=True is forbidden for CellGemma prompts because '<bos>' is "
                "already present in the turn template; use add_special_tokens=False."
            )

    encoded = tokenizer(prompt, add_special_tokens=False, **tokenizer_kwargs)

    bos_token_id = getattr(tokenizer, "bos_token_id", None)
    if isinstance(bos_token_id, int) and not isinstance(bos_token_id, bool):
        first_seq = _extract_first_sequence_ids(encoded)
        if first_seq is not None and len(first_seq) >= 2:
            if first_seq[0] == bos_token_id and first_seq[1] == bos_token_id:
                raise ValueError(
                    f"Duplicate leading <bos> token detected (input_ids[:2] == "
                    f"[{bos_token_id}, {bos_token_id}]). Ensure tokenizer respects "
                    "add_special_tokens=False."
                )

    return encoded


def _assert_control_cells_only(control_adata: ad.AnnData) -> None:
    """Ensure control pseudobulk inputs do not accidentally include treated cells."""
    if "perturbation_type" not in control_adata.obs.columns:
        raise KeyError("control_adata.obs is missing required column 'perturbation_type'.")
    observed = set(control_adata.obs["perturbation_type"].astype(str).unique().tolist())
    non_ctrl = sorted(observed - {"control"})
    if non_ctrl:
        raise ValueError(
            f"control_adata must contain strictly 'control' cells, "
            f"found perturbation_type={non_ctrl}."
        )


def _resolve_decoder_name(
    mean_delta_global: Mapping[str, float] | MeanDeltaGlobalArtifact,
    *,
    decoder_name: str,
    mean_delta_decoder_name: str | None,
) -> str:
    """Validate and return the active ExpressionDecoder name."""
    if not isinstance(decoder_name, str) or not decoder_name.strip():
        raise ValueError("decoder_name must be a non-empty string.")
    if isinstance(mean_delta_global, MeanDeltaGlobalArtifact):
        if (
            mean_delta_decoder_name is not None
            and mean_delta_decoder_name != mean_delta_global.decoder_name
        ):
            raise ValueError(
                f"Conflicting mean_delta_decoder_name={mean_delta_decoder_name!r} vs "
                f"MeanDeltaGlobalArtifact.decoder_name={mean_delta_global.decoder_name!r}."
            )
        if mean_delta_global.decoder_name != decoder_name:
            raise ValueError(
                f"ExpressionDecoder mismatch: active decoder is {decoder_name!r}, "
                f"but mean_delta_global was built for {mean_delta_global.decoder_name!r}."
            )
    elif mean_delta_decoder_name is not None and mean_delta_decoder_name != decoder_name:
        raise ValueError(
            f"ExpressionDecoder mismatch: active decoder is {decoder_name!r}, "
            f"but mean_delta_global was built for {mean_delta_decoder_name!r}."
        )
    return decoder_name


def _build_single_group_prompt(
    group_adata: ad.AnnData,
    *,
    subcluster_id: str,
    mixture_weight: float,
    n_rollouts: int,
    allocated_mixture_rollouts: int,
    perturbation: PerturbationSpec,
    mean_delta_global: Mapping[str, float] | MeanDeltaGlobalArtifact,
    decoder_name: str,
    mean_delta_decoder_name: str | None,
    kg_sentences: Mapping[str, str] | None,
    require_kg_sentence: bool,
    top_k: int,
    target_sum: float,
    require_in_vocab: bool,
    allow_microenvironment_control: bool,
) -> CellGemmaSubclusterPrompt:
    """Compute pseudobulk, rank Source & Mean Global genes, and build one subcluster prompt."""
    control_log1p = compute_pseudobulk_log1p(
        group_adata,
        target_sum=target_sum,
        require_in_vocab=require_in_vocab,
        allow_microenvironment_control=allow_microenvironment_control,
    )
    source_genes = rank_top_genes(control_log1p, top_k=top_k)

    shifted_log1p = compute_mean_global_shifted_log1p(
        control_log1p,
        mean_delta_global,
        decoder_name=decoder_name,
        mean_delta_decoder_name=mean_delta_decoder_name,
    )
    mean_global_genes = rank_top_genes(shifted_log1p, top_k=top_k)

    prompt = format_cellgemma_prompt(
        perturbation=perturbation,
        source_genes=source_genes,
        mean_global_genes=mean_global_genes,
        kg_sentences=kg_sentences,
        require_kg_sentence=require_kg_sentence,
    )

    return CellGemmaSubclusterPrompt(
        subcluster_id=subcluster_id,
        n_cells=int(group_adata.n_obs),
        mixture_weight=float(mixture_weight),
        n_rollouts=int(n_rollouts),
        allocated_mixture_rollouts=int(allocated_mixture_rollouts),
        prompt=prompt,
        source_genes=source_genes,
        mean_global_genes=mean_global_genes,
    )


def build_pseudobulk_prompt(
    control_adata: ad.AnnData,
    perturbation: PerturbationSpec,
    mean_delta_global: Mapping[str, float] | MeanDeltaGlobalArtifact,
    *,
    decoder_name: str = "tahoe",
    mean_delta_decoder_name: str | None = None,
    kg_sentences: Mapping[str, str] | None = None,
    require_kg_sentence: bool = False,
    top_k: int = CELLGEMMA_TOP_K_DEFAULT,
    target_sum: float = CELLGEMMA_TARGET_SUM_DEFAULT,
    require_in_vocab: bool = False,
    sampling_config: CellGemmaSamplingConfig | None = None,
    strict_control_only: bool = True,
    allow_microenvironment_control: bool = False,
) -> CellGemmaPromptBundle:
    """Mode A (`CellGemma-Pseudobulk-ZeroShot`): build a single whole-sample control prompt."""
    if control_adata.n_obs == 0:
        raise ValueError("control_adata must contain at least 1 cell.")
    assert_tier3_malignant_purity(
        control_adata, allow_microenvironment_control=allow_microenvironment_control
    )
    if strict_control_only:
        _assert_control_cells_only(control_adata)

    resolved_decoder = _resolve_decoder_name(
        mean_delta_global,
        decoder_name=decoder_name,
        mean_delta_decoder_name=mean_delta_decoder_name,
    )
    cfg = sampling_config if sampling_config is not None else CellGemmaSamplingConfig()

    sub_prompt = _build_single_group_prompt(
        control_adata,
        subcluster_id="ALL",
        mixture_weight=1.0,
        n_rollouts=cfg.n_rollouts,
        allocated_mixture_rollouts=cfg.n_rollouts,
        perturbation=perturbation,
        mean_delta_global=mean_delta_global,
        decoder_name=resolved_decoder,
        mean_delta_decoder_name=mean_delta_decoder_name,
        kg_sentences=kg_sentences,
        require_kg_sentence=require_kg_sentence,
        top_k=top_k,
        target_sum=target_sum,
        require_in_vocab=require_in_vocab,
        allow_microenvironment_control=allow_microenvironment_control,
    )

    return CellGemmaPromptBundle(
        mode="pseudobulk",
        decoder_name=resolved_decoder,
        total_control_cells=int(control_adata.n_obs),
        sampling_config=cfg,
        subcluster_prompts=(sub_prompt,),
    )


def build_subcluster_mixture_prompts(
    control_adata: ad.AnnData,
    perturbation: PerturbationSpec,
    mean_delta_global: Mapping[str, float] | MeanDeltaGlobalArtifact,
    *,
    subcluster_col: str = "baseline_subcluster",
    decoder_name: str = "tahoe",
    mean_delta_decoder_name: str | None = None,
    kg_sentences: Mapping[str, str] | None = None,
    require_kg_sentence: bool = False,
    top_k: int = CELLGEMMA_TOP_K_DEFAULT,
    target_sum: float = CELLGEMMA_TARGET_SUM_DEFAULT,
    require_in_vocab: bool = False,
    sampling_config: CellGemmaSamplingConfig | None = None,
    strict_control_only: bool = True,
    allow_microenvironment_control: bool = False,
) -> CellGemmaPromptBundle:
    """Mode B (`CellGemma-Subcluster-Mixture`): build per-subcluster control prompts and weights."""
    if control_adata.n_obs == 0:
        raise ValueError("control_adata must contain at least 1 cell.")
    assert_tier3_malignant_purity(
        control_adata, allow_microenvironment_control=allow_microenvironment_control
    )
    if strict_control_only:
        _assert_control_cells_only(control_adata)

    if subcluster_col not in control_adata.obs.columns:
        raise KeyError(
            f"control_adata.obs is missing required subcluster column {subcluster_col!r}."
        )
    sub_series = control_adata.obs[subcluster_col]
    if sub_series.isna().any():
        raise ValueError(f"control_adata.obs[{subcluster_col!r}] must not contain null values.")

    sub_labels = sub_series.astype(str)
    if any(not val.strip() for val in sub_labels.tolist()):
        raise ValueError(f"control_adata.obs[{subcluster_col!r}] must not contain empty strings.")

    resolved_decoder = _resolve_decoder_name(
        mean_delta_global,
        decoder_name=decoder_name,
        mean_delta_decoder_name=mean_delta_decoder_name,
    )
    cfg = sampling_config if sampling_config is not None else CellGemmaSamplingConfig()

    sorted_clusters = sorted(sub_labels.unique().tolist())
    total_cells = int(control_adata.n_obs)

    cluster_counts = [int((sub_labels == cid).sum()) for cid in sorted_clusters]
    weights = [count / float(total_cells) for count in cluster_counts]
    allocated_rollouts = allocate_mixture_rollouts(weights, cfg.n_rollouts)

    prompts: list[CellGemmaSubclusterPrompt] = []
    for cid, w_c, alloc_r in zip(sorted_clusters, weights, allocated_rollouts, strict=True):
        mask = (sub_labels == cid).to_numpy(dtype=bool)
        sub_adata = control_adata[mask, :]
        prompts.append(
            _build_single_group_prompt(
                sub_adata,
                subcluster_id=cid,
                mixture_weight=w_c,
                n_rollouts=cfg.n_rollouts,
                allocated_mixture_rollouts=alloc_r,
                perturbation=perturbation,
                mean_delta_global=mean_delta_global,
                decoder_name=resolved_decoder,
                mean_delta_decoder_name=mean_delta_decoder_name,
                kg_sentences=kg_sentences,
                require_kg_sentence=require_kg_sentence,
                top_k=top_k,
                target_sum=target_sum,
                require_in_vocab=require_in_vocab,
                allow_microenvironment_control=allow_microenvironment_control,
            )
        )

    return CellGemmaPromptBundle(
        mode="subcluster_mixture",
        decoder_name=resolved_decoder,
        total_control_cells=total_cells,
        sampling_config=cfg,
        subcluster_prompts=tuple(prompts),
    )
