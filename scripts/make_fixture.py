"""Generate deterministic 50-cell x 200-gene synthetic test fixture for PersisterBench.

Covers Tier 1-3 `.obs` edge cases, all 4 assay chemistries, all 3 leakage statuses,
all 5 perturbation types, bimodal baseline/persister subclusters, canonical RDKit
isomeric SMILES, and uppercase HGNC symbols (190 protein-coding + 10 non-coding).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from persister_bench.harmonize import compute_log1p_norm_layer
from persister_bench.schema import canonicalize_smiles, validate_anndata

SURFACEOME_25: tuple[str, ...] = (
    "EGFR",
    "ERBB2",
    "ERBB3",
    "MET",
    "TACSTD2",
    "CD274",
    "AXL",
    "IGF1R",
    "FGFR1",
    "MUC1",
    "EPCAM",
    "CD44",
    "CD47",
    "ITGB1",
    "CEACAM5",
    "MSLN",
    "FOLR1",
    "ROR1",
    "PTK7",
    "CD276",
    "NECTIN4",
    "CLDN18",
    "ENG",
    "NT5E",
    "CD70",
)

# 5 surfaceome RTKs also act as bypass receptors (ERBB3, MET, AXL, IGF1R, FGFR1)
OVERLAP_SURFACEOME_BYPASS: frozenset[str] = frozenset({"ERBB3", "MET", "AXL", "IGF1R", "FGFR1"})

EFFLUX_AND_BYPASS_NON_SURFACE_20: tuple[str, ...] = (
    "ABCB1",
    "ABCG2",
    "ABCC1",
    "ABCC2",
    "ABCC3",
    "KRAS",
    "NRAS",
    "BRAF",
    "MAP2K1",
    "MAPK1",
    "PIK3CA",
    "AKT1",
    "MTOR",
    "STAT3",
    "YAP1",
    "TEAD1",
    "BCL2L1",
    "MCL1",
    "AURKA",
    "WNT5A",
)

DTP_MARKERS_15: tuple[str, ...] = (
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
)

HOUSEKEEPING_AND_CORE_130: tuple[str, ...] = (
    "ACTB",
    "GAPDH",
    "B2M",
    "PPIA",
    "RPLP0",
    "RPL13A",
    "RPS18",
    "EEF1A1",
    "TUBA1B",
    "TUBB",
    "HPRT1",
    "TBP",
    "YWHAZ",
    "SDHA",
    "UBC",
    "PGK1",
    "LDHA",
    "ENO1",
    "PKM",
    "ALDOA",
    "TPI1",
    "G6PD",
    "IDH1",
    "MDH2",
    "CS",
    "ATP5F1A",
    "ATP5F1B",
    "COX4I1",
    "NDUFS1",
    "UQCRC1",
    "SOD1",
    "SOD2",
    "CAT",
    "PRDX1",
    "TXN",
    "HSP90AA1",
    "HSP90AB1",
    "HSPA8",
    "HSPA5",
    "HSPD1",
    "TP53",
    "MYC",
    "JUN",
    "FOS",
    "EGR1",
    "ATF3",
    "ATF4",
    "DDIT3",
    "XBP1",
    "HIF1A",
    "RB1",
    "PTEN",
    "APC",
    "SMAD4",
    "STK11",
    "KEAP1",
    "NFE2L2",
    "ARID1A",
    "KMT2D",
    "SETD2",
    "PCNA",
    "MKI67",
    "TOP2A",
    "CDK1",
    "CDK2",
    "CDK4",
    "CDK6",
    "CCNA2",
    "CCNB1",
    "CCND1",
    "CCNE1",
    "E2F1",
    "MCM2",
    "MCM6",
    "BIRC5",
    "PLK1",
    "BUB1",
    "MAD2L1",
    "CENPA",
    "STMN1",
    "BAX",
    "BAK1",
    "BBC3",
    "PMAIP1",
    "BID",
    "CASP3",
    "CASP8",
    "CASP9",
    "PARP1",
    "XIAP",
    "CTNNB1",
    "GSK3B",
    "AXIN1",
    "NOTCH1",
    "HES1",
    "JAG1",
    "SHH",
    "GLI1",
    "SMO",
    "PTCH1",
    "JAK1",
    "JAK2",
    "STAT1",
    "SOCS3",
    "IRF1",
    "NFKB1",
    "RELA",
    "NFKBIA",
    "TNFAIP3",
    "IL6",
    "CXCL8",
    "CCL2",
    "VEGFA",
    "KRT8",
    "KRT18",
    "KRT19",
    "CDH1",
    "CDH2",
    "OCLN",
    "TJP1",
    "MMP2",
    "MMP9",
    "TIMP1",
    "COL1A1",
    "COL3A1",
    "LGALS1",
    "LGALS3",
    "ANXA1",
    "ANXA2",
    "S100A4",
)

NON_CODING_10: tuple[str, ...] = (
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
)

# Canonical RDKit isomeric SMILES for benchmark oncology compounds
RAW_DRUG_SMILES: dict[str, str] = {
    "osimertinib": "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc2nccc(-c3cn(C)c4ccccc34)n2",
    "trametinib": "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
    "erlotinib": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
    "lapatinib": "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
}


def build_mock_anndata(seed: int = 42) -> ad.AnnData:
    """Build deterministic 50-cell x 200-gene canonical AnnData fixture."""
    rng = np.random.default_rng(seed)

    all_genes = list(
        SURFACEOME_25
        + EFFLUX_AND_BYPASS_NON_SURFACE_20
        + DTP_MARKERS_15
        + HOUSEKEEPING_AND_CORE_130
        + NON_CODING_10
    )
    assert len(all_genes) == 200, f"Expected 200 genes, got {len(all_genes)}"
    assert len(set(all_genes)) == 200, "Duplicate gene symbols in fixture specification"

    surfaceome_set = set(SURFACEOME_25)
    efflux_bypass_set = set(EFFLUX_AND_BYPASS_NON_SURFACE_20) | OVERLAP_SURFACEOME_BYPASS
    non_coding_set = set(NON_CODING_10)

    var_rows: list[dict[str, Any]] = []
    for idx, sym in enumerate(all_genes):
        is_pc = sym not in non_coding_set
        # Hold out 5 protein-coding genes from CellGemma vocab to test vocab flag coverage
        in_vocab = is_pc and (idx not in {185, 186, 187, 188, 189})
        var_rows.append(
            {
                "ensembl_id": f"ENSG{10000000000 + idx:011d}",
                "is_protein_coding": is_pc,
                "in_cellgemma_vocab": in_vocab,
                "is_surfaceome": sym in surfaceome_set,
                "is_efflux_or_bypass": sym in efflux_bypass_set,
            }
        )
    var_df = pd.DataFrame(var_rows, index=pd.Index(all_genes, name="gene_symbol"))
    var_df["is_protein_coding"] = var_df["is_protein_coding"].astype(bool)
    var_df["in_cellgemma_vocab"] = var_df["in_cellgemma_vocab"].astype(bool)
    var_df["is_surfaceome"] = var_df["is_surfaceome"].astype(bool)
    var_df["is_efflux_or_bypass"] = var_df["is_efflux_or_bypass"].astype(bool)

    canon_smiles = {name: canonicalize_smiles(smi) for name, smi in RAW_DRUG_SMILES.items()}

    obs_rows: list[dict[str, Any]] = []

    def _add_cells(
        n: int,
        *,
        dataset_id: str,
        tier: str,
        leakage_status: str,
        sample_id: str,
        patient_or_line_id: str,
        assay_chemistry: str,
        is_malignant_confirmed: bool,
        perturbation_type: str,
        drug_name: str,
        drug_smiles: str,
        concentration_um: float,
        duration_hours: float,
        baseline_subcluster: str,
    ) -> None:
        for _ in range(n):
            obs_rows.append(
                {
                    "dataset_id": dataset_id,
                    "tier": tier,
                    "leakage_status": leakage_status,
                    "sample_id": sample_id,
                    "patient_or_line_id": patient_or_line_id,
                    "assay_chemistry": assay_chemistry,
                    "is_malignant_confirmed": is_malignant_confirmed,
                    "perturbation_type": perturbation_type,
                    "drug_name": drug_name,
                    "drug_smiles": drug_smiles,
                    "concentration_um": float(concentration_um),
                    "duration_hours": float(duration_hours),
                    "baseline_subcluster": baseline_subcluster,
                }
            )

    # --- Tier 1: Clonal & Bimodal Persister Time-Course (20 cells) ---
    # 8 untreated control cells (6 sensitive subcluster_0, 2 pre-persister subcluster_1)
    _add_cells(
        6,
        dataset_id="mock_tier1_pc9_dtp",
        tier="tier1_dtp",
        leakage_status="strict_unseen_accession",
        sample_id="PC9_ctrl_d0",
        patient_or_line_id="PC9",
        assay_chemistry="parse_evercode",
        is_malignant_confirmed=True,
        perturbation_type="control",
        drug_name="DMSO",
        drug_smiles="",
        concentration_um=0.0,
        duration_hours=0.0,
        baseline_subcluster="subcluster_0",
    )
    _add_cells(
        2,
        dataset_id="mock_tier1_pc9_dtp",
        tier="tier1_dtp",
        leakage_status="strict_unseen_accession",
        sample_id="PC9_ctrl_d0",
        patient_or_line_id="PC9",
        assay_chemistry="parse_evercode",
        is_malignant_confirmed=True,
        perturbation_type="control",
        drug_name="DMSO",
        drug_smiles="",
        concentration_um=0.0,
        duration_hours=0.0,
        baseline_subcluster="subcluster_1",
    )
    # 12 osimertinib Day-7 cells: 11 stressed/dying bulk (subcluster_0)
    # + 1 surviving DTP (subcluster_1, 8.3% <= 10%)
    _add_cells(
        11,
        dataset_id="mock_tier1_pc9_dtp",
        tier="tier1_dtp",
        leakage_status="strict_unseen_accession",
        sample_id="PC9_osi_d7",
        patient_or_line_id="PC9",
        assay_chemistry="parse_evercode",
        is_malignant_confirmed=True,
        perturbation_type="small_molecule",
        drug_name="osimertinib",
        drug_smiles=canon_smiles["osimertinib"],
        concentration_um=0.1,
        duration_hours=168.0,
        baseline_subcluster="subcluster_0",
    )
    _add_cells(
        1,
        dataset_id="mock_tier1_pc9_dtp",
        tier="tier1_dtp",
        leakage_status="strict_unseen_accession",
        sample_id="PC9_osi_d7",
        patient_or_line_id="PC9",
        assay_chemistry="parse_evercode",
        is_malignant_confirmed=True,
        perturbation_type="small_molecule",
        drug_name="osimertinib",
        drug_smiles=canon_smiles["osimertinib"],
        concentration_um=0.1,
        duration_hours=168.0,
        baseline_subcluster="subcluster_1",
    )

    # --- Tier 2: Stratified Chemical, Dose & Genetic Holdouts (20 cells) ---
    # A549 (train cell line): 4 control, 4 trametinib, 4 erlotinib, 2 STAT3 genetic knockdown
    _add_cells(
        4,
        dataset_id="mock_tier2_screen",
        tier="tier2_tahoe_holdout",
        leakage_status="unseen_drug_cell_combo",
        sample_id="A549_ctrl",
        patient_or_line_id="A549",
        assay_chemistry="parse_evercode",
        is_malignant_confirmed=True,
        perturbation_type="control",
        drug_name="DMSO",
        drug_smiles="",
        concentration_um=0.0,
        duration_hours=24.0,
        baseline_subcluster="subcluster_0",
    )
    _add_cells(
        4,
        dataset_id="mock_tier2_screen",
        tier="tier2_tahoe_holdout",
        leakage_status="unseen_drug_cell_combo",
        sample_id="A549_trametinib",
        patient_or_line_id="A549",
        assay_chemistry="parse_evercode",
        is_malignant_confirmed=True,
        perturbation_type="small_molecule",
        drug_name="trametinib",
        drug_smiles=canon_smiles["trametinib"],
        concentration_um=0.05,
        duration_hours=24.0,
        baseline_subcluster="subcluster_0",
    )
    _add_cells(
        4,
        dataset_id="mock_tier2_screen",
        tier="tier2_tahoe_holdout",
        leakage_status="unseen_drug_cell_combo",
        sample_id="A549_erlotinib",
        patient_or_line_id="A549",
        assay_chemistry="parse_evercode",
        is_malignant_confirmed=True,
        perturbation_type="small_molecule",
        drug_name="erlotinib",
        drug_smiles=canon_smiles["erlotinib"],
        concentration_um=1.0,
        duration_hours=24.0,
        baseline_subcluster="subcluster_0",
    )
    _add_cells(
        2,
        dataset_id="mock_tier2_screen",
        tier="tier2_tahoe_holdout",
        leakage_status="unseen_drug_cell_combo",
        sample_id="A549_kd_STAT3",
        patient_or_line_id="A549",
        assay_chemistry="10x_5p",
        is_malignant_confirmed=False,  # Non-Tier-3 unconfirmed line allowed
        perturbation_type="genetic",
        drug_name="STAT3",
        drug_smiles="",
        concentration_um=0.0,
        duration_hours=72.0,
        baseline_subcluster="subcluster_0",
    )
    # MCF7 (held-out test cell line): 3 control, 3 lapatinib
    _add_cells(
        3,
        dataset_id="mock_tier2_screen",
        tier="tier2_tahoe_holdout",
        leakage_status="unseen_drug_cell_combo",
        sample_id="MCF7_ctrl",
        patient_or_line_id="MCF7",
        assay_chemistry="parse_evercode",
        is_malignant_confirmed=True,
        perturbation_type="control",
        drug_name="DMSO",
        drug_smiles="",
        concentration_um=0.0,
        duration_hours=24.0,
        baseline_subcluster="subcluster_0",
    )
    _add_cells(
        3,
        dataset_id="mock_tier2_screen",
        tier="tier2_tahoe_holdout",
        leakage_status="unseen_drug_cell_combo",
        sample_id="MCF7_lapatinib",
        patient_or_line_id="MCF7",
        assay_chemistry="parse_evercode",
        is_malignant_confirmed=True,
        perturbation_type="small_molecule",
        drug_name="lapatinib",
        drug_smiles=canon_smiles["lapatinib"],
        concentration_um=0.5,
        duration_hours=24.0,
        baseline_subcluster="subcluster_0",
    )

    # --- Tier 3: Paired Clinical Biopsies (10 cells, ALL is_malignant_confirmed=True) ---
    # Patient PT01 (10x_3p_v3, seen_calibration_only): 3 pre control, 3 clinical_regimen
    _add_cells(
        3,
        dataset_id="mock_tier3_nsclc_biopsy",
        tier="tier3_clinical_biopsy",
        leakage_status="seen_calibration_only",
        sample_id="PT01_pre",
        patient_or_line_id="PT01",
        assay_chemistry="10x_3p_v3",
        is_malignant_confirmed=True,
        perturbation_type="control",
        drug_name="untreated_biopsy",
        drug_smiles="",
        concentration_um=0.0,
        duration_hours=0.0,
        baseline_subcluster="subcluster_0",
    )
    _add_cells(
        3,
        dataset_id="mock_tier3_nsclc_biopsy",
        tier="tier3_clinical_biopsy",
        leakage_status="seen_calibration_only",
        sample_id="PT01_ontx",
        patient_or_line_id="PT01",
        assay_chemistry="10x_3p_v3",
        is_malignant_confirmed=True,
        perturbation_type="clinical_regimen",
        drug_name="osimertinib_clinical",
        drug_smiles=canon_smiles["osimertinib"],
        concentration_um=0.0,
        duration_hours=720.0,
        baseline_subcluster="subcluster_0",
    )
    # Patient PT02 (smartseq2, strict_unseen_accession): 2 pre control, 2 combination
    _add_cells(
        2,
        dataset_id="mock_tier3_melanoma_biopsy",
        tier="tier3_clinical_biopsy",
        leakage_status="strict_unseen_accession",
        sample_id="PT02_pre",
        patient_or_line_id="PT02",
        assay_chemistry="smartseq2",
        is_malignant_confirmed=True,
        perturbation_type="control",
        drug_name="untreated_biopsy",
        drug_smiles="",
        concentration_um=0.0,
        duration_hours=0.0,
        baseline_subcluster="subcluster_0",
    )
    _add_cells(
        2,
        dataset_id="mock_tier3_melanoma_biopsy",
        tier="tier3_clinical_biopsy",
        leakage_status="strict_unseen_accession",
        sample_id="PT02_ontx",
        patient_or_line_id="PT02",
        assay_chemistry="smartseq2",
        is_malignant_confirmed=True,
        perturbation_type="combination",
        drug_name="dabrafenib+trametinib",
        drug_smiles="",
        concentration_um=0.0,
        duration_hours=336.0,
        baseline_subcluster="subcluster_1",
    )

    assert len(obs_rows) == 50, f"Expected 50 cells, got {len(obs_rows)}"
    obs_index = pd.Index([f"CELL_{i:03d}" for i in range(50)], name="cell_id")
    obs_df = pd.DataFrame(obs_rows, index=obs_index)
    obs_df["is_malignant_confirmed"] = obs_df["is_malignant_confirmed"].astype(bool)
    obs_df["concentration_um"] = obs_df["concentration_um"].astype(np.float64)
    obs_df["duration_hours"] = obs_df["duration_hours"].astype(np.float64)

    # --- Construct structured raw integer UMI counts (50 x 200) ---
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}
    base_rates = rng.uniform(0.3, 4.0, size=(1, 200))
    # Elevate housekeeping genes
    for hk in HOUSEKEEPING_AND_CORE_130[:20]:
        base_rates[0, gene_to_idx[hk]] = rng.uniform(18.0, 45.0)
    # Elevate lncRNAs (MALAT1, NEAT1) so tests verify non-coding genes are strictly filtered out
    base_rates[0, gene_to_idx["MALAT1"]] = 90.0
    base_rates[0, gene_to_idx["NEAT1"]] = 75.0

    rates = np.repeat(base_rates, repeats=50, axis=0)

    for cell_i, row in enumerate(obs_rows):
        subcluster = row["baseline_subcluster"]
        pert = row["perturbation_type"]
        drug = row["drug_name"]

        # Pre-persister primed subcluster_1 has modest baseline elevation of AXL / VIM / ZEB1
        if subcluster == "subcluster_1":
            for g in ("AXL", "VIM", "ZEB1", "CD44", "KDM5A"):
                rates[cell_i, gene_to_idx[g]] *= 3.0

        if pert != "control":
            # Drug-induced proliferation suppression in sensitive bulk
            for prolif in ("MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1"):
                rates[cell_i, gene_to_idx[prolif]] *= 0.25

            # Shared stress / surfaceome / efflux induction across chemical perturbations
            for surf_up in ("TACSTD2", "ERBB3", "MET", "CD274", "FOLR1", "CD276"):
                rates[cell_i, gene_to_idx[surf_up]] *= 4.0
            for esc_up in ("ABCB1", "ABCG2", "ABCC1", "STAT3", "BCL2L1"):
                rates[cell_i, gene_to_idx[esc_up]] *= 4.5

            # Bimodal DTP survivor spike ONLY in treated subcluster_1 persister cells
            if subcluster == "subcluster_1":
                for dtp_g in DTP_MARKERS_15:
                    rates[cell_i, gene_to_idx[dtp_g]] *= 14.0
                for dtp_surf in ("AXL", "ROR1", "PTK7", "ENG", "NT5E"):
                    rates[cell_i, gene_to_idx[dtp_surf]] *= 10.0

            if drug == "STAT3":
                rates[cell_i, gene_to_idx["STAT3"]] *= 0.1

    counts = rng.poisson(lam=rates).astype(np.int32)
    # Guarantee every cell has non-zero UMI library size and sparse zeros (~35-50% sparsity)
    dropout_mask = rng.random(size=counts.shape) < 0.30
    # Protect housekeeping column 0 (ACTB) from dropout so every cell has positive library size
    dropout_mask[:, 0] = False
    counts[dropout_mask] = 0
    counts[:, 0] = np.maximum(counts[:, 0], 5)

    x_csr = sp.csr_matrix(counts, dtype=np.int32)
    log1p_csr = compute_log1p_norm_layer(x_csr, target_sum=1e4)

    adata = ad.AnnData(X=x_csr, obs=obs_df, var=var_df)
    adata.layers["log1p_norm"] = log1p_csr

    validate_anndata(adata)
    return adata


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_path = repo_root / "fixtures" / "mock_50cells_200genes.h5ad"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata = build_mock_anndata(seed=42)
    adata.write_h5ad(out_path, compression="gzip")
    # Re-read from disk to guarantee HDF5 round-trip schema compliance
    reloaded = ad.read_h5ad(out_path)
    validate_anndata(reloaded)
    print(
        f"Wrote validated fixture to {out_path} "
        f"(shape={reloaded.shape}, nnz={reloaded.X.nnz}, bytes={out_path.stat().st_size})"
    )


if __name__ == "__main__":
    main()
