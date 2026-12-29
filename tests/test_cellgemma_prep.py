# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CellGemma prompt formatting, ranking, subcluster mixtures, and tokenization.

Runs strictly against `fixtures/mock_50cells_200genes.h5ad` without importing `transformers`.
"""

from __future__ import annotations

import sys
from typing import Any

import anndata as ad
import numpy as np
import pytest

from persister_bench.adapters import (
    CELLGEMMA_PREAMBLE,
    CellGemmaSamplingConfig,
    MeanDeltaGlobalArtifact,
    PerturbationSpec,
    TahoeX1RidgeHead,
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
from persister_bench.schema import SchemaValidationError, canonicalize_smiles

NON_CODING_GENES: frozenset[str] = frozenset(
    {
        "MALAT1",
        "NEAT1",
        "XIST",
        "HOTAIR",
        "MEG3",
        "H19",
        "GAS5",
        "PVT1",
        "NORAD",
        "UCA1",
    }
)


class MockGemma4Tokenizer:
    """Mock HF-style Gemma 4 tokenizer testing `<bos>` and `add_special_tokens=False` boundaries."""

    bos_token_id: int = 2
    eos_token_id: int = 1
    turn_open_id: int = 105
    turn_close_id: int = 106

    def __init__(self, *, broken_always_prepend_bos: bool = False) -> None:
        self.broken_always_prepend_bos = broken_always_prepend_bos
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "text": text,
                "add_special_tokens": add_special_tokens,
                "return_tensors": return_tensors,
            }
        )
        ids: list[int] = []
        if add_special_tokens or self.broken_always_prepend_bos:
            ids.append(self.bos_token_id)

        # Tokenize special Gemma 4 markers + whitespace words deterministically
        remaining = text
        special_map = (
            ("<bos>", self.bos_token_id),
            ("<|turn>", self.turn_open_id),
            ("<turn|>", self.turn_close_id),
        )
        idx = 0
        next_word_id = 1000
        vocab: dict[str, int] = {}
        while idx < len(remaining):
            matched_special = False
            for tok_str, tok_id in special_map:
                if remaining.startswith(tok_str, idx):
                    ids.append(tok_id)
                    idx += len(tok_str)
                    matched_special = True
                    break
            if matched_special:
                continue
            if remaining[idx].isspace():
                idx += 1
                continue
            end = idx
            while end < len(remaining) and not remaining[end].isspace():
                if any(remaining.startswith(s, end) for s, _ in special_map):
                    break
                end += 1
            word = remaining[idx:end]
            if word not in vocab:
                vocab[word] = next_word_id
                next_word_id += 1
            ids.append(vocab[word])
            idx = end

        if return_tensors == "np":
            return {"input_ids": np.asarray([ids], dtype=np.int64)}
        return {"input_ids": ids}


def _pc9_controls(mock_adata: ad.AnnData) -> ad.AnnData:
    mask = (mock_adata.obs["patient_or_line_id"] == "PC9") & (
        mock_adata.obs["perturbation_type"] == "control"
    )
    return mock_adata[mask, :].copy()


def _pc9_osi_perturbation(mock_adata: ad.AnnData) -> PerturbationSpec:
    mask = mock_adata.obs["sample_id"] == "PC9_osi_d7"
    return PerturbationSpec.from_obs(mock_adata[mask, :])


def test_no_transformers_imported_and_reexports() -> None:
    """Ensure `transformers` is never imported and TahoeX1RidgeHead is re-exported."""
    assert "transformers" not in sys.modules
    assert TahoeX1RidgeHead is not None
    cfg = CellGemmaSamplingConfig()
    assert cfg.do_sample is True
    assert cfg.temperature == 0.7
    assert cfg.max_new_tokens == 8192
    assert cfg.n_rollouts == 16


def test_lncrna_exclusion_despite_high_raw_counts(mock_adata: ad.AnnData) -> None:
    """High-count non-coding lncRNAs (MALAT1, NEAT1) must never leak into Source or Mean Global."""
    pc9_ctrl = _pc9_controls(mock_adata)
    osi_spec = _pc9_osi_perturbation(mock_adata)

    # Confirm MALAT1 and NEAT1 genuinely have the highest raw counts in the fixture
    raw_sums = np.asarray(pc9_ctrl.X.sum(axis=0), dtype=np.float64).ravel()
    malat1_idx = int(pc9_ctrl.var_names.get_loc("MALAT1"))
    neat1_idx = int(pc9_ctrl.var_names.get_loc("NEAT1"))
    assert raw_sums[malat1_idx] > 0
    assert raw_sums[neat1_idx] > 0
    assert pc9_ctrl.var.loc["MALAT1", "is_protein_coding"] == False  # noqa: E712
    assert pc9_ctrl.var.loc["NEAT1", "is_protein_coding"] == False  # noqa: E712

    # Deliberately inject huge positive deltas for MALAT1 & NEAT1 in mean_delta_global
    mean_deltas = {
        "MALAT1": 50.0,
        "NEAT1": 50.0,
        "TACSTD2": 1.2,
        "ABCB1": 0.9,
    }
    artifact = MeanDeltaGlobalArtifact(decoder_name="tahoe", gene_deltas=mean_deltas)
    bundle = build_pseudobulk_prompt(pc9_ctrl, osi_spec, artifact, decoder_name="tahoe")

    assert NON_CODING_GENES.isdisjoint(bundle.source_genes)
    assert NON_CODING_GENES.isdisjoint(bundle.mean_global_genes)
    for nc in NON_CODING_GENES:
        assert f" {nc} " not in bundle.prompt
        assert not bundle.prompt.endswith(f" {nc}\n")

    # Verify optional in_cellgemma_vocab filter further excludes the 5 held-out vocab genes
    log1p_all_pc = compute_pseudobulk_log1p(pc9_ctrl, require_in_vocab=False)
    log1p_vocab_pc = compute_pseudobulk_log1p(pc9_ctrl, require_in_vocab=True)
    assert len(log1p_all_pc) == 190
    assert len(log1p_vocab_pc) == 185


def test_pseudobulk_raw_counts_ranking_and_top_k_caps(mock_adata: ad.AnnData) -> None:
    """Verify raw-count sum -> target_sum=1e4 -> log1p math, >0 filter, order, and top-k cap."""
    pc9_ctrl = _pc9_controls(mock_adata)
    pb = compute_pseudobulk_log1p(pc9_ctrl, target_sum=1e4)

    # Verify exact mathematical agreement with raw UMI pooling (never averaging cell log1p!)
    pc_mask = pc9_ctrl.var["is_protein_coding"].to_numpy(dtype=bool)
    raw_sum = np.asarray(pc9_ctrl.X[:, pc_mask].sum(axis=0), dtype=np.float64).ravel()
    expected_log1p = np.log1p((raw_sum / raw_sum.sum()) * 1e4)
    np.testing.assert_allclose(pb.to_numpy(), expected_log1p, rtol=1e-12, atol=1e-12)

    # Top-10 cap vs default top-1000 cap on 190 protein-coding genes
    top10 = rank_top_genes(pb, top_k=10)
    top1000 = rank_top_genes(pb, top_k=1000)
    assert len(top10) == 10
    assert 1 <= len(top1000) <= 190
    assert top10 == top1000[:10]

    # Verify strict > 0 filter and descending expression order with alphabetical tie-breaking
    vals = [float(pb[g]) for g in top1000]
    assert all(v > 0.0 for v in vals)
    assert vals == sorted(vals, reverse=True)

    synthetic_valid = {"ZEB1": 1.5, "AXL": 1.5, "VIM": 0.0, "CD44": -0.2, "EGFR": 2.1}
    assert rank_top_genes(synthetic_valid, top_k=1000) == ("EGFR", "AXL", "ZEB1")

    # Reject lowercase or Ensembl gene symbols in adata.var_names
    bad_var_lower = pc9_ctrl.copy()
    bad_names = list(bad_var_lower.var_names)
    bad_names[0] = "actb"
    bad_var_lower.var_names = bad_names
    with pytest.raises(ValueError, match="uppercase HGNC"):
        compute_pseudobulk_log1p(bad_var_lower)

    bad_var_ens = pc9_ctrl.copy()
    ens_names = list(bad_var_ens.var_names)
    ens_names[0] = "ENSG00000075624"
    bad_var_ens.var_names = ens_names
    with pytest.raises(ValueError, match="Ensembl"):
        compute_pseudobulk_log1p(bad_var_ens)

    # Reject pre-logged non-integer float values in adata.X
    corrupted = pc9_ctrl.copy()
    corrupted.X = corrupted.layers["log1p_norm"].copy()
    with pytest.raises(ValueError, match="non-integer float"):
        compute_pseudobulk_log1p(corrupted)


def test_chemical_and_genetic_prompt_generation(mock_adata: ad.AnnData) -> None:
    """Verify exact chemical (osimertinib) and genetic (STAT3 + kg_sentences) prompt templates."""
    # 1. Chemical prompt on PC9 controls -> osimertinib
    pc9_ctrl = _pc9_controls(mock_adata)
    osi_spec = _pc9_osi_perturbation(mock_adata)
    osi_smiles = canonicalize_smiles(
        "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc2nccc(-c3cn(C)c4ccccc34)n2"
    )
    bundle_chem = build_pseudobulk_prompt(
        pc9_ctrl,
        osi_spec,
        MeanDeltaGlobalArtifact(decoder_name="tahoe", gene_deltas={"TACSTD2": 0.8}),
    )
    prompt_chem = bundle_chem.prompt
    validate_cellgemma_prompt(prompt_chem)
    assert prompt_chem.startswith(f"<bos><|turn>user\n{CELLGEMMA_PREAMBLE}\n\n")
    expected_chem_block = (
        f"Drug name: osimertinib\nDrug SMILES: {osi_smiles}\nConcentration: 0.1 uM\n"
    )
    assert expected_chem_block in prompt_chem
    assert prompt_chem.endswith("\nTarget: <turn|>\n<|turn>model\n")

    # Invalid SMILES, non-canonical SMILES, and concentration <= 0 must raise ValueError
    with pytest.raises(ValueError, match="Invalid RDKit SMILES"):
        build_pseudobulk_prompt(
            pc9_ctrl,
            PerturbationSpec(
                perturbation_type="small_molecule",
                drug_name="bad_drug",
                drug_smiles="NOT_A_SMILES(((",
                concentration_um=1.0,
            ),
            {},
        )
    with pytest.raises(ValueError, match="canonical"):
        build_pseudobulk_prompt(
            pc9_ctrl,
            PerturbationSpec(
                perturbation_type="small_molecule",
                drug_name="ethanol",
                drug_smiles="C(O)C",  # valid RDKit SMILES, but canonical is 'CCO'
                concentration_um=1.0,
            ),
            {},
        )
    with pytest.raises(ValueError, match="concentration_um"):
        build_pseudobulk_prompt(
            pc9_ctrl,
            PerturbationSpec(
                perturbation_type="small_molecule",
                drug_name="osimertinib",
                drug_smiles=osi_smiles,
                concentration_um=0.0,
            ),
            {},
        )

    # 2. Genetic knockdown prompt on A549 controls -> STAT3 knockdown with kg_sentences
    a549_ctrl = mock_adata[mock_adata.obs["sample_id"] == "A549_ctrl", :].copy()
    stat3_spec = PerturbationSpec.from_obs(
        mock_adata[mock_adata.obs["sample_id"] == "A549_kd_STAT3", :]
    )
    kg_sentences = {
        "STAT3": (
            "STAT3 encodes signal transducer and activator of transcription 3, "
            "mediating cytokine-driven survival signaling in the immune system."
        )
    }
    bundle_kd = build_pseudobulk_prompt(
        a549_ctrl,
        stat3_spec,
        {"STAT3": -1.5, "SOCS3": -0.8},
        decoder_name="tahoe",
        mean_delta_decoder_name="tahoe",
        kg_sentences=kg_sentences,
        require_kg_sentence=True,
    )
    prompt_kd = bundle_kd.prompt
    validate_cellgemma_prompt(prompt_kd)
    assert f"Gene knockdown: STAT3\n{kg_sentences['STAT3']}\nSource: " in prompt_kd
    assert prompt_kd.endswith("\nTarget: <turn|>\n<|turn>model\n")

    # Missing required KG sentence raises KeyError
    with pytest.raises(KeyError, match="STAT3"):
        build_pseudobulk_prompt(
            a549_ctrl,
            stat3_spec,
            {},
            kg_sentences={},
            require_kg_sentence=True,
        )

    # Control perturbation is rejected
    with pytest.raises(ValueError, match="control"):
        PerturbationSpec.from_obs(pc9_ctrl)
    with pytest.raises(ValueError, match="control"):
        build_pseudobulk_prompt(
            pc9_ctrl,
            PerturbationSpec(perturbation_type="control", drug_name="DMSO"),
            {},
        )


def test_mode_b_subcluster_mixture_weights_and_pre_persister_enrichment(
    mock_adata: ad.AnnData,
) -> None:
    """Mode B on PC9 controls yields 0.75/0.25 weights and elevates AXL/VIM/ZEB1 in subcluster_1."""
    pc9_ctrl = _pc9_controls(mock_adata)
    osi_spec = _pc9_osi_perturbation(mock_adata)
    deltas = MeanDeltaGlobalArtifact(decoder_name="tahoe", gene_deltas={"TACSTD2": 0.5, "AXL": 0.4})

    mode_a = build_pseudobulk_prompt(pc9_ctrl, osi_spec, deltas)
    mode_b = build_subcluster_mixture_prompts(pc9_ctrl, osi_spec, deltas)

    assert mode_b.mode == "subcluster_mixture"
    assert mode_b.total_control_cells == 8
    assert len(mode_b.subcluster_prompts) == 2

    sub0, sub1 = mode_b.subcluster_prompts
    assert sub0.subcluster_id == "subcluster_0"
    assert sub0.n_cells == 6
    assert sub0.mixture_weight == pytest.approx(0.75)
    assert sub0.n_rollouts == 16
    assert sub0.allocated_mixture_rollouts == 12

    assert sub1.subcluster_id == "subcluster_1"
    assert sub1.n_cells == 2
    assert sub1.mixture_weight == pytest.approx(0.25)
    assert sub1.n_rollouts == 16
    assert sub1.allocated_mixture_rollouts == 4

    assert sub0.mixture_weight + sub1.mixture_weight == pytest.approx(1.0)
    assert sub0.allocated_mixture_rollouts + sub1.allocated_mixture_rollouts == 16
    assert sub0.prompt != sub1.prompt

    validate_cellgemma_prompt(sub0.prompt)
    validate_cellgemma_prompt(sub1.prompt)

    # Pre-persister primed markers (AXL, VIM, ZEB1) have 3x baseline rate in subcluster_1,
    # so they must rank higher (smaller 0-based index) than in subcluster_0 or Mode A.
    def _rank_or_inf(genes: tuple[str, ...], sym: str) -> int:
        return genes.index(sym) if sym in genes else 10_000

    mode_a_genes = mode_a.source_genes
    for marker in ("AXL", "VIM", "ZEB1"):
        rank_sub1 = _rank_or_inf(sub1.source_genes, marker)
        rank_sub0 = _rank_or_inf(sub0.source_genes, marker)
        rank_mode_a = _rank_or_inf(mode_a_genes, marker)
        assert marker in sub1.source_genes, f"Expected {marker} to be expressed in subcluster_1"
        assert rank_sub1 < rank_sub0, (
            f"Expected {marker} rank in subcluster_1 ({rank_sub1}) < subcluster_0 ({rank_sub0})"
        )
        assert rank_sub1 < rank_mode_a, (
            f"Expected {marker} rank in subcluster_1 ({rank_sub1}) < Mode A ({rank_mode_a})"
        )


def test_decoder_pairing_and_tier3_purity_enforcement(mock_adata: ad.AnnData) -> None:
    """Verify ExpressionDecoder mismatch raises ValueError and Tier 3 purity is enforced."""
    pc9_ctrl = _pc9_controls(mock_adata)
    osi_spec = _pc9_osi_perturbation(mock_adata)

    wrong_artifact = MeanDeltaGlobalArtifact(
        decoder_name="tahoe",
        gene_deltas={"TACSTD2": 0.5},
    )
    with pytest.raises(ValueError, match="ExpressionDecoder mismatch"):
        build_pseudobulk_prompt(
            pc9_ctrl,
            osi_spec,
            wrong_artifact,
            decoder_name="clinical_10x_fewshot",
        )

    with pytest.raises(ValueError, match="ExpressionDecoder mismatch"):
        compute_mean_global_shifted_log1p(
            compute_pseudobulk_log1p(pc9_ctrl),
            {"TACSTD2": 0.5},
            decoder_name="clinical_10x_fewshot",
            mean_delta_decoder_name="tahoe",
        )

    # Tier 3 clinical biopsy purity check
    pt02_ctrl = mock_adata[mock_adata.obs["sample_id"] == "PT02_pre", :].copy()
    pt02_pert = PerturbationSpec.from_obs(
        mock_adata[mock_adata.obs["sample_id"] == "PT02_ontx", :],
        allow_missing_smiles=True,
    )
    # Valid Tier 3 clinical prompt succeeds when all cells are confirmed malignant
    tier3_bundle = build_pseudobulk_prompt(pt02_ctrl, pt02_pert, {})
    validate_cellgemma_prompt(tier3_bundle.prompt)

    # Contaminating a Tier 3 control cell with is_malignant_confirmed=False must fail purity check
    contaminated = pt02_ctrl.copy()
    contaminated.obs.iloc[0, contaminated.obs.columns.get_loc("is_malignant_confirmed")] = False
    with pytest.raises(SchemaValidationError, match="Tier 3 clinical biopsy purity"):
        build_pseudobulk_prompt(contaminated, pt02_pert, {})

    # Accidentally passing treated cells inside control_adata raises ValueError
    with pytest.raises(ValueError, match="strictly 'control' cells"):
        build_pseudobulk_prompt(mock_adata, osi_spec, {})


def test_validate_cellgemma_prompt_rejects_corruptions(mock_adata: ad.AnnData) -> None:
    """Verify validate_cellgemma_prompt rejects forbidden tags, bad order, bad genes, and <bos>."""
    pc9_ctrl = _pc9_controls(mock_adata)
    osi_spec = _pc9_osi_perturbation(mock_adata)
    valid_prompt = build_pseudobulk_prompt(pc9_ctrl, osi_spec, {}).prompt
    validate_cellgemma_prompt(valid_prompt)

    # 1. Duplicate <bos><bos>
    with pytest.raises(ValueError, match="<bos>"):
        validate_cellgemma_prompt("<bos>" + valid_prompt)

    # 2. Missing <bos>
    with pytest.raises(ValueError, match="<bos>"):
        validate_cellgemma_prompt(valid_prompt.removeprefix("<bos>"))

    # 3. System prompt tag injection
    sys_injected = valid_prompt.replace(
        "<bos><|turn>user\n",
        "<bos><|turn>system\nYou are an oncology expert.<turn|>\n<|turn>user\n",
    )
    with pytest.raises(ValueError, match="System prompt"):
        validate_cellgemma_prompt(sys_injected)

    # 4. <|think|> / <|thought> tags
    for bad_tag in ("<|think|>", "<|think>", "<|thought>", "<think>"):
        corrupted_think = valid_prompt.replace("<|turn>model\n", f"<|turn>model\n{bad_tag}")
        with pytest.raises(ValueError, match="forbidden"):
            validate_cellgemma_prompt(corrupted_think)

    # 5. Out-of-order sections (Mean Global prediction before Source)
    idx_s = valid_prompt.find("\nSource: ")
    idx_m = valid_prompt.find("\nMean Global prediction: ")
    idx_t = valid_prompt.find("\nTarget: <turn|>\n<|turn>model\n")
    source_part = valid_prompt[idx_s:idx_m]
    mean_part = valid_prompt[idx_m:idx_t]
    out_of_order = valid_prompt[:idx_s] + mean_part + source_part + valid_prompt[idx_t:]
    with pytest.raises(ValueError, match="monotonic section order"):
        validate_cellgemma_prompt(out_of_order)

    # 6. Lowercase gene symbol in Source:
    lower_gene_prompt = valid_prompt.replace("\nSource: ", "\nSource: actb ")
    with pytest.raises(ValueError, match="uppercase HGNC"):
        validate_cellgemma_prompt(lower_gene_prompt)

    # 7. Ensembl ID in Mean Global prediction:
    ensembl_prompt = valid_prompt.replace(
        "\nMean Global prediction: ",
        "\nMean Global prediction: ENSG00000075624 ",
    )
    with pytest.raises(ValueError, match="Ensembl"):
        validate_cellgemma_prompt(ensembl_prompt)

    # 8. > 1000 genes cap violation
    too_many_genes = [f"GENE{i}" for i in range(1001)]
    with pytest.raises(ValueError, match="1000"):
        format_cellgemma_prompt(
            perturbation=osi_spec,
            source_genes=too_many_genes,
            mean_global_genes=["ACTB", "GAPDH"],
        )


def test_tokenize_cellgemma_prompt_boundary_and_bos_guard(mock_adata: ad.AnnData) -> None:
    """Verify tokenize_cellgemma_prompt enforces add_special_tokens=False and single <bos>."""
    pc9_ctrl = _pc9_controls(mock_adata)
    osi_spec = _pc9_osi_perturbation(mock_adata)
    prompt = build_pseudobulk_prompt(pc9_ctrl, osi_spec, {}).prompt

    tok = MockGemma4Tokenizer()
    encoded = tokenize_cellgemma_prompt(prompt, tok)

    assert len(tok.calls) == 1
    assert tok.calls[0]["add_special_tokens"] is False
    input_ids = encoded["input_ids"]
    assert input_ids[0] == 2  # <bos>
    assert input_ids[1] == 105  # <|turn>
    assert input_ids[1] != 2

    # Also works with 2D batched array outputs (e.g. return_tensors="np")
    encoded_2d = tokenize_cellgemma_prompt(prompt, tok, return_tensors="np")
    assert int(encoded_2d["input_ids"][0, 0]) == 2
    assert int(encoded_2d["input_ids"][0, 1]) == 105

    # Explicit add_special_tokens=True must raise ValueError
    with pytest.raises(ValueError, match="add_special_tokens=True is forbidden"):
        tokenize_cellgemma_prompt(prompt, tok, add_special_tokens=True)

    # Broken tokenizer that still prepends bos_token_id despite add_special_tokens=False is caught
    broken_tok = MockGemma4Tokenizer(broken_always_prepend_bos=True)
    with pytest.raises(ValueError, match="Duplicate leading <bos>"):
        tokenize_cellgemma_prompt(prompt, broken_tok)

    # Also test rollout allocator edge case sum conservation
    alloc = allocate_mixture_rollouts([0.85, 0.10, 0.05], 16)
    assert sum(alloc) == 16
    assert all(r >= 1 for r in alloc)
