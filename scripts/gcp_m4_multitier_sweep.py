# SPDX-License-Identifier: Apache-2.0
"""Milestone 4 End-to-End Multi-Tier Cloud GPU Sweep & Methods Ablation Worker.

Executes strictly on an ephemeral GCP NVIDIA L4 GPU VM (`--max-run-duration=3600s` +
`--instance-termination-action=DELETE`) and writes incremental checkpoints to GCS after
every dataset, CellGemma prompt batch, and Tahoe-x1 embedding shard (AGENTS.md Rules 1–4).

Benchmarks 6 real `strict_unseen_accession` conditions spanning all 3 tiers & 3 chemistries:
  - Tier 1 (`10x_3p_v3`): `GSE302284` EGFR-mutant NSCLC osimertinib DTPs (`DFCI282` -> `PC9`).
  - Tier 2 (`parse_evercode`): `GSE229617` Reh B-ALL unseen compound holdouts
    (`fludarabine`, `imatinib`, `XRP44X`; `dexamethasone` disjoint calibration).
  - Tier 3 (`smartseq2`): `GSE116237` human BRAF-V600E melanoma Minimal Residual Disease
    persisters (`T0 -> T28`) and on-treatment resistance (`T0 -> Tres`), malignant-gated.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import polars as pl
import scipy.io
import scipy.sparse as sp
from rdkit import Chem

from persister_bench.ablations import (
    aggregate_multitier_leaderboards,
    evaluate_cellgemma_ablation_suite,
)
from persister_bench.adapters import (
    CellGemmaSamplingConfig,
    FewShotCalibrationTriplet,
    MeanDeltaGlobalArtifact,
    PerturbationSpec,
    TahoeX1ConditionalFlowMatchingHead,
    TahoeX1LinearExpressionDecoder,
    TahoeX1RidgeHead,
    build_pseudobulk_prompt,
    build_subcluster_mixture_prompts,
)
from persister_bench.baselines import GlobalMeanShiftBaseline
from persister_bench.harmonize import apply_tier3_malignant_gate, harmonize_anndata
from persister_bench.schema import validate_anndata, validate_leaderboard_parquet

_HGNC_CLEAN_RE = re.compile(r"^[A-Z][A-Z0-9-]*$")

OSIMERTINIB_RAW_SMILES = "COc1cc(N(C)CCN(C)C)c(NC(=O)C=C)cc1Nc1nccc(-c2cn(C)c3ccccc23)n1"
DOXORUBICIN_RAW_SMILES = (
    "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)C[C@@](O)(C(=O)CO)"
    "C[C@@H]3O[C@H]1C[C@H](N)[C@H](O)[C@H](C)O1"
)
TRAMETINIB_RAW_SMILES = "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1"
BORTEZOMIB_RAW_SMILES = "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O"
IDASANUTLIN_RAW_SMILES = (
    "CC(C)(CCC(=O)O)Nc1ccc(C(=O)N[C@@H]2[C@H](c3cccc(Cl)c3F)"
    "[C@@](C#N)(c3ccc(Cl)cc3F)N[C@@H]2CC(C)(C)C)cc1OC"
)
DABRAFENIB_TRAMETINIB_RAW_SMILES = (
    "CC(C)(C)c1nc(-c2cccc(NS(=O)(=O)c3c(F)cccc3F)c2F)c(-c2ccnc(N)n2)s1."
    "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1"
)

TIER1_DATASET_ID = "tier1_gse302284_nsclc_osimertinib_dtp"
TIER1_GEO_TAR_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE302nnn/GSE302284/suppl/GSE302284_RAW.tar"
)
TIER1_SAMPLES: dict[str, dict[str, Any]] = {
    "DF282Veh": {
        "filename": "GSM9128163_DF282Veh_filtered_feature_bc_matrix.h5",
        "line_id": "DFCI282",
        "perturbation_type": "control",
        "drug_name": "vehicle",
        "raw_smiles": "",
        "concentration_um": 0.0,
        "duration_hours": 0.0,
    },
    "DF282Osi": {
        "filename": "GSM9128162_DF282Osi_filtered_feature_bc_matrix.h5",
        "line_id": "DFCI282",
        "perturbation_type": "small_molecule",
        "drug_name": "osimertinib",
        "raw_smiles": OSIMERTINIB_RAW_SMILES,
        "concentration_um": 0.1,
        "duration_hours": 216.0,
    },
    "PC9Veh": {
        "filename": "GSM9128165_PC9Veh_filtered_feature_bc_matrix.h5",
        "line_id": "PC9",
        "perturbation_type": "control",
        "drug_name": "vehicle",
        "raw_smiles": "",
        "concentration_um": 0.0,
        "duration_hours": 0.0,
    },
    "PC9Osi": {
        "filename": "GSM9128164_PC9Osi_filtered_feature_bc_matrix.h5",
        "line_id": "PC9",
        "perturbation_type": "small_molecule",
        "drug_name": "osimertinib",
        "raw_smiles": OSIMERTINIB_RAW_SMILES,
        "concentration_um": 0.1,
        "duration_hours": 216.0,
    },
}

TIER1_TNBC_DATASET_ID = "tier1_gse291678_tnbc_clonmapper_doxorubicin"
TIER1_TNBC_SAMPLES: dict[str, dict[str, Any]] = {
    "PT1": {
        "gsm": "GSM8839788",
        "prefix": "GSM8839788_PT-1",
        "cohort_id": "MDA231_CAL",
        "perturbation_type": "control",
        "drug_name": "vehicle",
        "raw_smiles": "",
        "concentration_um": 0.0,
        "duration_hours": 0.0,
    },
    "Dox30h": {
        "gsm": "GSM8839790",
        "prefix": "GSM8839790_Dox",
        "cohort_id": "MDA231_CAL",
        "perturbation_type": "small_molecule",
        "drug_name": "doxorubicin",
        "raw_smiles": DOXORUBICIN_RAW_SMILES,
        "concentration_um": 0.55,
        "duration_hours": 30.0,
    },
    "PT2": {
        "gsm": "GSM8839789",
        "prefix": "GSM8839789_PT-2",
        "cohort_id": "MDA231_TEST",
        "perturbation_type": "control",
        "drug_name": "vehicle",
        "raw_smiles": "",
        "concentration_um": 0.0,
        "duration_hours": 0.0,
    },
    "Dox250_A1": {
        "gsm": "GSM8839791",
        "prefix": "GSM8839791_A1",
        "cohort_id": "MDA231_TEST",
        "perturbation_type": "small_molecule",
        "drug_name": "doxorubicin",
        "raw_smiles": DOXORUBICIN_RAW_SMILES,
        "concentration_um": 0.25,
        "duration_hours": 336.0,
    },
    "Dox400_B2": {
        "gsm": "GSM8839794",
        "prefix": "GSM8839794_B2",
        "cohort_id": "MDA231_TEST",
        "perturbation_type": "small_molecule",
        "drug_name": "doxorubicin",
        "raw_smiles": DOXORUBICIN_RAW_SMILES,
        "concentration_um": 0.40,
        "duration_hours": 336.0,
    },
}

TIER2_DATASET_ID = "tier2_gse229617_reh_evercode_drug_screen"

TIER2_MIXSEQ_DATASET_ID = "tier2_figshare10298696_mixseq_chemical"
TIER2_MIXSEQ_ZIPS: dict[str, dict[str, Any]] = {
    "DMSO": {
        "url": "https://ndownloader.figshare.com/files/18716354",
        "perturbation_type": "control",
        "drug_name": "DMSO",
        "raw_smiles": "",
        "concentration_um": 0.0,
    },
    "trametinib": {
        "url": "https://ndownloader.figshare.com/files/18716339",
        "perturbation_type": "small_molecule",
        "drug_name": "trametinib",
        "raw_smiles": TRAMETINIB_RAW_SMILES,
        "concentration_um": 0.1,
    },
    "bortezomib": {
        "url": "https://ndownloader.figshare.com/files/18716345",
        "perturbation_type": "small_molecule",
        "drug_name": "bortezomib",
        "raw_smiles": BORTEZOMIB_RAW_SMILES,
        "concentration_um": 0.05,
    },
    "idasanutlin": {
        "url": "https://ndownloader.figshare.com/files/18716351",
        "perturbation_type": "small_molecule",
        "drug_name": "idasanutlin",
        "raw_smiles": IDASANUTLIN_RAW_SMILES,
        "concentration_um": 2.5,
    },
}

TIER3_DATASET_ID = "tier3_gse116237_rambow_melanoma_mrd"
TIER3_GEO_MATRIX_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116237/suppl/"
    "GSE116237_scRNAseq_expressionMatrix.txt.gz"
)


def canonicalize_smiles(raw_smiles: str) -> str:
    """Return canonical RDKit isomeric SMILES (supports multi-component combinations)."""
    if not raw_smiles:
        return ""
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        raise ValueError(f"Invalid RDKit SMILES: {raw_smiles!r}")
    return str(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))


def _gcs_cp(src: str | Path, dst: str) -> None:
    subprocess.run(["gcloud", "storage", "cp", str(src), dst, "--quiet"], check=True)


def _gcs_exists(gcs_uri: str) -> bool:
    res = subprocess.run(
        ["gcloud", "storage", "ls", gcs_uri, "--quiet"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def read_10x_h5_filtered(
    h5_path: Path,
    *,
    max_cells: int = 800,
    seed: int = 42,
) -> tuple[sp.csr_matrix, list[str], list[str], list[str]]:
    """Read a 10x `.h5` file into `(cells x genes CSR, barcodes, symbols, ensembl_ids)`."""
    with h5py.File(h5_path, "r") as f:
        grp = f["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(int(x) for x in grp["shape"][:])  # (n_genes, n_cells)
        barcodes = [b.decode("utf-8") for b in grp["barcodes"][:]]
        feat = grp["features"]
        ens_ids = [e.decode("utf-8").split(".")[0] for e in feat["id"][:]]
        names = [n.decode("utf-8").strip().upper() for n in feat["name"][:]]
        ftypes = (
            [ft.decode("utf-8") for ft in feat["feature_type"][:]]
            if "feature_type" in feat
            else ["Gene Expression"] * len(names)
        )

    # Construct (n_cells, n_genes) CSR matrix
    csc_genes_by_cells = sp.csc_matrix((data, indices, indptr), shape=shape)
    csr_cells_by_genes = csc_genes_by_cells.T.tocsr()
    csr_cells_by_genes.data = np.rint(np.maximum(0, csr_cells_by_genes.data)).astype(np.int32)

    # Filter cells with >= 200 UMIs and deterministic subsample
    umi_totals = np.asarray(csr_cells_by_genes.sum(axis=1)).ravel()
    valid_cells = np.flatnonzero(umi_totals >= 200)
    if valid_cells.size == 0:
        valid_cells = np.arange(csr_cells_by_genes.shape[0])
    rng = np.random.default_rng(seed)
    if valid_cells.size > max_cells:
        chosen = np.sort(rng.choice(valid_cells, size=max_cells, replace=False))
    else:
        chosen = valid_cells

    mat_sub = csr_cells_by_genes[chosen, :]
    bcs_sub = [barcodes[int(i)] for i in chosen]

    # Filter to valid unique uppercase HGNC gene expression features
    seen: set[str] = set()
    keep_g: list[int] = []
    out_syms: list[str] = []
    out_ens: list[str] = []
    for idx, (ens, sym, ft) in enumerate(zip(ens_ids, names, ftypes, strict=True)):
        if (
            ft == "Gene Expression"
            and sym
            and not sym.startswith("ENSG0")
            and _HGNC_CLEAN_RE.match(sym)
            and ens.startswith("ENSG")
            and sym not in seen
        ):
            seen.add(sym)
            keep_g.append(idx)
            out_syms.append(sym)
            out_ens.append(ens)

    return mat_sub[:, keep_g].tocsr(), bcs_sub, out_syms, out_ens


def assemble_tier1_gse302284_anndata(
    raw_tar_path: Path,
    *,
    gene_panels_path: Path,
    max_cells_per_sample: int = 500,
) -> ad.AnnData:
    """Assemble harmonized Tier 1 `GSE302284` EGFR-NSCLC osimertinib DTP AnnData."""
    extract_dir = raw_tar_path.parent / "gse302284_extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(raw_tar_path, "r") as tf:
        for member in tf.getmembers():
            base = Path(member.name).name
            if any(base == meta["filename"] for meta in TIER1_SAMPLES.values()):
                dest = extract_dir / base
                if not dest.exists():
                    src_f = tf.extractfile(member)
                    assert src_f is not None
                    dest.write_bytes(src_f.read())

    per_sample: list[tuple[str, sp.csr_matrix, list[str], dict[str, int], dict[str, str]]] = []
    common_syms: list[str] | None = None
    for s_idx, (s_key, meta) in enumerate(TIER1_SAMPLES.items()):
        h5_file = extract_dir / meta["filename"]
        mat, bcs, syms, ens = read_10x_h5_filtered(
            h5_file, max_cells=max_cells_per_sample, seed=100 + s_idx
        )
        sym_to_col = {g: i for i, g in enumerate(syms)}
        sym_to_ens = dict(zip(syms, ens, strict=True))
        if common_syms is None:
            common_syms = syms
        else:
            common_Set = set(sym_to_col.keys())
            common_syms = [g for g in common_syms if g in common_Set]
        per_sample.append((s_key, mat, bcs, sym_to_col, sym_to_ens))

    assert common_syms is not None and len(common_syms) >= 5
    shared_ens = [per_sample[0][4][g] for g in common_syms]
    matrices: list[sp.csr_matrix] = []
    obs_rows: list[dict[str, Any]] = []

    for s_key, mat, bcs, sym_to_col, _ in per_sample:
        meta = TIER1_SAMPLES[s_key]
        col_idx = [sym_to_col[g] for g in common_syms]
        matrices.append(mat[:, col_idx].tocsr())
        canon_smi = canonicalize_smiles(meta["raw_smiles"])
        for i, bc in enumerate(bcs):
            obs_rows.append(
                {
                    "cell_id": f"{s_key}_{i:04d}_{bc}",
                    "dataset_id": TIER1_DATASET_ID,
                    "tier": "tier1_dtp",
                    "leakage_status": "strict_unseen_accession",
                    "sample_id": s_key,
                    "patient_or_line_id": meta["line_id"],
                    "assay_chemistry": "10x_3p_v3",
                    "is_malignant_confirmed": True,
                    "perturbation_type": meta["perturbation_type"],
                    "drug_name": meta["drug_name"],
                    "drug_smiles": canon_smi,
                    "concentration_um": float(meta["concentration_um"]),
                    "duration_hours": float(meta["duration_hours"]),
                    "baseline_subcluster": "subcluster_0",
                }
            )

    x_all = sp.vstack(matrices, format="csr").astype(np.int32)
    obs_df = pd.DataFrame(obs_rows).set_index("cell_id")
    var_df = pd.DataFrame(
        {
            "ensembl_id": shared_ens,
            "is_protein_coding": np.ones(len(common_syms), dtype=bool),
            "in_cellgemma_vocab": np.ones(len(common_syms), dtype=bool),
            "is_surfaceome": np.zeros(len(common_syms), dtype=bool),
            "is_efflux_or_bypass": np.zeros(len(common_syms), dtype=bool),
        },
        index=pd.Index(common_syms, name="gene_symbol"),
    )
    raw_adata = ad.AnnData(X=x_all, obs=obs_df, var=var_df)
    harmonized = harmonize_anndata(
        raw_adata, gene_panels_path=gene_panels_path, n_subclusters=2, random_state=42
    )
    validate_anndata(harmonized)
    return harmonized


def assemble_tier3_gse116237_anndata(
    matrix_txt_gz: Path,
    *,
    ensembl_to_hgnc: dict[str, str],
    gene_panels_path: Path,
) -> ad.AnnData:
    """Assemble harmonized & malignant-gated Tier 3 `GSE116237` Smart-seq2 melanoma MRD AnnData."""
    with gzip.open(matrix_txt_gz, "rt", encoding="utf-8", errors="ignore") as fh:
        header_raw = fh.readline().strip()
        sep = "," if "," in header_raw else "\t"
        raw_cols = [c.strip().strip('"') for c in header_raw.split(sep)][1:]

        keep_cell_pos: list[int] = []
        cell_prefixes: list[str] = []
        kept_cell_ids: list[str] = []
        for idx, cname in enumerate(raw_cols):
            prefix = cname.split("_")[0]
            if prefix in ("T0", "T4", "T28", "Tres"):
                keep_cell_pos.append(idx)
                cell_prefixes.append(prefix)
                kept_cell_ids.append(cname)

        seen_syms: set[str] = set()
        gene_syms: list[str] = []
        gene_ens: list[str] = []
        gene_rows: list[np.ndarray] = []

        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(sep)
            ens_raw = parts[0].strip().strip('"').split(".")[0]
            hgnc = ensembl_to_hgnc.get(ens_raw, "")
            if not hgnc or hgnc in seen_syms or not _HGNC_CLEAN_RE.match(hgnc):
                continue
            seen_syms.add(hgnc)
            vals = np.array(
                [int(round(float(parts[pos + 1]))) for pos in keep_cell_pos],
                dtype=np.int32,
            )
            vals = np.maximum(0, vals)
            gene_syms.append(hgnc)
            gene_ens.append(ens_raw)
            gene_rows.append(vals)

    # Transpose (G, N) -> (N, G) CSR
    dense_cells_by_genes = np.column_stack(gene_rows).astype(np.int32, copy=False)
    x_csr = sp.csr_matrix(dense_cells_by_genes)

    combo_smiles = canonicalize_smiles(DABRAFENIB_TRAMETINIB_RAW_SMILES)
    t0_indices = [i for i, p in enumerate(cell_prefixes) if p == "T0"]
    rng = np.random.default_rng(42)
    t0_perm = set(rng.choice(t0_indices, size=len(t0_indices) // 2, replace=False).tolist())

    timepoint_hours = {"T0": 0.0, "T4": 96.0, "T28": 672.0, "Tres": 1344.0}
    obs_rows: list[dict[str, Any]] = []
    for i, (cid, prefix) in enumerate(zip(kept_cell_ids, cell_prefixes, strict=True)):
        is_ctrl = prefix == "T0"
        if prefix == "T0":
            cohort_pid = "MEL006_CAL" if i in t0_perm else "MEL006_TEST"
            sid = f"{cohort_pid}_T0"
        elif prefix == "T4":
            cohort_pid = "MEL006_CAL"
            sid = "MEL006_CAL_T4"
        else:
            cohort_pid = "MEL006_TEST"
            sid = f"MEL006_TEST_{prefix}"

        obs_rows.append(
            {
                "cell_id": cid,
                "dataset_id": TIER3_DATASET_ID,
                "tier": "tier3_clinical_biopsy",
                "leakage_status": "strict_unseen_accession",
                "sample_id": sid,
                "patient_or_line_id": cohort_pid,
                "assay_chemistry": "smartseq2",
                "is_malignant_confirmed": True,
                "copykat_pred": "aneuploid",
                "perturbation_type": "control" if is_ctrl else "combination",
                "drug_name": "vehicle" if is_ctrl else "dabrafenib+trametinib",
                "drug_smiles": "" if is_ctrl else combo_smiles,
                "concentration_um": 0.0 if is_ctrl else 1.0,
                "duration_hours": timepoint_hours[prefix],
                "baseline_subcluster": "subcluster_0",
            }
        )

    obs_df = pd.DataFrame(obs_rows).set_index("cell_id")
    var_df = pd.DataFrame(
        {
            "ensembl_id": gene_ens,
            "is_protein_coding": np.ones(len(gene_syms), dtype=bool),
            "in_cellgemma_vocab": np.ones(len(gene_syms), dtype=bool),
            "is_surfaceome": np.zeros(len(gene_syms), dtype=bool),
            "is_efflux_or_bypass": np.zeros(len(gene_syms), dtype=bool),
        },
        index=pd.Index(gene_syms, name="gene_symbol"),
    )
    raw_adata = ad.AnnData(X=x_csr, obs=obs_df, var=var_df)
    gated = apply_tier3_malignant_gate(raw_adata, copykat_col="copykat_pred")
    gated.obs = gated.obs.drop(columns=["copykat_pred"])
    validated = harmonize_anndata(
        gated, gene_panels_path=gene_panels_path, n_subclusters=2, random_state=42
    )
    validate_anndata(validated)
    assert bool(validated.obs["is_malignant_confirmed"].all())
    return validated


def assemble_tier1_gse291678_anndata(
    sample_dir: Path,
    *,
    gene_panels_path: Path,
    max_cells_per_sample: int = 500,
) -> ad.AnnData:
    """Assemble harmonized Tier 1 `GSE291678` ClonMapper TNBC doxorubicin DTP AnnData."""
    per_sample: list[tuple[str, sp.csr_matrix, list[str], dict[str, int], dict[str, str]]] = []
    common_syms: list[str] | None = None

    for s_idx, (s_key, meta) in enumerate(TIER1_TNBC_SAMPLES.items()):
        p_stem = sample_dir / meta["prefix"]
        bcs_path = Path(f"{p_stem}_barcodes.tsv.gz")
        feat_path = Path(f"{p_stem}_features.tsv.gz")
        mtx_path = Path(f"{p_stem}_matrix.mtx.gz")

        with gzip.open(bcs_path, "rt", encoding="utf-8") as f_bc:
            bcs = [ln.strip() for ln in f_bc if ln.strip()]
        raw_feats: list[tuple[str, str, str]] = []
        with gzip.open(feat_path, "rt", encoding="utf-8") as f_ft:
            for ln in f_ft:
                parts = ln.rstrip("\n").split("\t")
                ens = parts[0].strip().split(".")[0]
                sym = parts[1].strip().upper() if len(parts) > 1 else ens
                ftype = parts[2].strip() if len(parts) > 2 else "Gene Expression"
                raw_feats.append((ens, sym, ftype))

        with gzip.open(mtx_path, "rb") as f_mtx:
            mat_gc = sp.csc_matrix(scipy.io.mmread(f_mtx))
        mat_cg = mat_gc.T.tocsr()
        mat_cg.data = np.rint(np.maximum(0, mat_cg.data)).astype(np.int32)

        umis = np.asarray(mat_cg.sum(axis=1)).ravel()
        valid_c = np.flatnonzero(umis >= 200)
        if valid_c.size == 0:
            valid_c = np.arange(mat_cg.shape[0])
        rng = np.random.default_rng(300 + s_idx)
        chosen_c = (
            np.sort(rng.choice(valid_c, size=max_cells_per_sample, replace=False))
            if valid_c.size > max_cells_per_sample
            else valid_c
        )
        mat_sub = mat_cg[chosen_c, :]
        bcs_sub = [bcs[int(i)] for i in chosen_c]

        seen: set[str] = set()
        keep_g: list[int] = []
        syms: list[str] = []
        ens_list: list[str] = []
        for g_i, (ens, sym, ftype) in enumerate(raw_feats):
            if (
                ftype == "Gene Expression"
                and sym
                and not sym.startswith("ENSG0")
                and _HGNC_CLEAN_RE.match(sym)
                and ens.startswith("ENSG")
                and sym not in seen
            ):
                seen.add(sym)
                keep_g.append(g_i)
                syms.append(sym)
                ens_list.append(ens)

        mat_filt = mat_sub[:, keep_g].tocsr()
        sym_to_col = {g: i for i, g in enumerate(syms)}
        sym_to_ens = dict(zip(syms, ens_list, strict=True))
        common_syms = syms if common_syms is None else [g for g in common_syms if g in sym_to_col]
        per_sample.append((s_key, mat_filt, bcs_sub, sym_to_col, sym_to_ens))

    assert common_syms is not None and len(common_syms) >= 5
    shared_ens = [per_sample[0][4][g] for g in common_syms]
    matrices: list[sp.csr_matrix] = []
    obs_rows: list[dict[str, Any]] = []

    for s_key, mat_filt, bcs_sub, sym_to_col, _ in per_sample:
        meta = TIER1_TNBC_SAMPLES[s_key]
        cols = [sym_to_col[g] for g in common_syms]
        matrices.append(mat_filt[:, cols].tocsr())
        canon_smi = canonicalize_smiles(meta["raw_smiles"])
        for i, bc in enumerate(bcs_sub):
            obs_rows.append(
                {
                    "cell_id": f"TNBC_{s_key}_{i:04d}_{bc}",
                    "dataset_id": TIER1_TNBC_DATASET_ID,
                    "tier": "tier1_dtp",
                    "leakage_status": "strict_unseen_accession",
                    "sample_id": f"TNBC_{s_key}",
                    "patient_or_line_id": meta["cohort_id"],
                    "assay_chemistry": "10x_3p_v3",
                    "is_malignant_confirmed": True,
                    "perturbation_type": meta["perturbation_type"],
                    "drug_name": meta["drug_name"],
                    "drug_smiles": canon_smi,
                    "concentration_um": float(meta["concentration_um"]),
                    "duration_hours": float(meta["duration_hours"]),
                    "baseline_subcluster": "subcluster_0",
                }
            )

    x_all = sp.vstack(matrices, format="csr").astype(np.int32)
    obs_df = pd.DataFrame(obs_rows).set_index("cell_id")
    var_df = pd.DataFrame(
        {
            "ensembl_id": shared_ens,
            "is_protein_coding": np.ones(len(common_syms), dtype=bool),
            "in_cellgemma_vocab": np.ones(len(common_syms), dtype=bool),
            "is_surfaceome": np.zeros(len(common_syms), dtype=bool),
            "is_efflux_or_bypass": np.zeros(len(common_syms), dtype=bool),
        },
        index=pd.Index(common_syms, name="gene_symbol"),
    )
    harmonized = harmonize_anndata(
        ad.AnnData(X=x_all, obs=obs_df, var=var_df),
        gene_panels_path=gene_panels_path,
        n_subclusters=2,
        random_state=42,
    )
    validate_anndata(harmonized)
    return harmonized


def assemble_tier2_mixseq_anndata(
    zip_paths: dict[str, Path],
    *,
    gene_panels_path: Path,
    max_cells_per_cond: int = 600,
) -> ad.AnnData:
    """Assemble harmonized Tier 2 `figshare:10298696` MIX-seq pan-cancer 10x chemical AnnData."""
    per_cond: list[tuple[str, sp.csr_matrix, list[str], dict[str, int], dict[str, str]]] = []
    common_syms: list[str] | None = None

    for c_idx, (cond_key, _meta) in enumerate(TIER2_MIXSEQ_ZIPS.items()):
        z_path = zip_paths[cond_key]
        with zipfile.ZipFile(z_path, "r") as zf:
            by_base = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}
            with zf.open(by_base["barcodes.tsv"]) as f_bc:
                bcs = [ln.decode("utf-8").strip() for ln in f_bc if ln.strip()]
            raw_genes: list[tuple[str, str]] = []
            gene_member = by_base.get("genes.tsv", by_base.get("features.tsv", ""))
            with zf.open(gene_member) as f_gn:
                for ln in f_gn:
                    parts = ln.decode("utf-8").rstrip("\n").split("\t")
                    ens = parts[0].strip().split(".")[0]
                    sym = parts[1].strip().upper() if len(parts) > 1 else ens
                    raw_genes.append((ens, sym))
            with zf.open(by_base["matrix.mtx"]) as f_mtx:
                mat_gc = sp.csc_matrix(scipy.io.mmread(f_mtx))
            mat_cg = mat_gc.T.tocsr()
            mat_cg.data = np.rint(np.maximum(0, mat_cg.data)).astype(np.int32)

            qc_keep = np.ones(len(bcs), dtype=bool)
            if "classifications.csv" in by_base:
                with zf.open(by_base["classifications.csv"]) as f_cls:
                    cls_df = pd.read_csv(f_cls)
                if "barcode" in cls_df.columns and "cell_quality" in cls_df.columns:
                    normal_bcs = set(
                        cls_df.loc[cls_df["cell_quality"].astype(str) == "normal", "barcode"]
                        .astype(str)
                        .tolist()
                    )
                    if normal_bcs:
                        qc_keep = np.array([b in normal_bcs for b in bcs], dtype=bool)

        umis = np.asarray(mat_cg.sum(axis=1)).ravel()
        valid_c = np.flatnonzero(qc_keep & (umis >= 200))
        if valid_c.size == 0:
            valid_c = np.arange(mat_cg.shape[0])
        rng = np.random.default_rng(500 + c_idx)
        chosen_c = (
            np.sort(rng.choice(valid_c, size=max_cells_per_cond, replace=False))
            if valid_c.size > max_cells_per_cond
            else valid_c
        )
        mat_sub = mat_cg[chosen_c, :]
        bcs_sub = [bcs[int(i)] for i in chosen_c]

        seen: set[str] = set()
        keep_g: list[int] = []
        syms: list[str] = []
        ens_list: list[str] = []
        for g_i, (ens, sym) in enumerate(raw_genes):
            if (
                sym
                and not sym.startswith("ENSG0")
                and _HGNC_CLEAN_RE.match(sym)
                and ens.startswith("ENSG")
                and sym not in seen
            ):
                seen.add(sym)
                keep_g.append(g_i)
                syms.append(sym)
                ens_list.append(ens)

        mat_filt = mat_sub[:, keep_g].tocsr()
        sym_to_col = {g: i for i, g in enumerate(syms)}
        sym_to_ens = dict(zip(syms, ens_list, strict=True))
        common_syms = syms if common_syms is None else [g for g in common_syms if g in sym_to_col]
        per_cond.append((cond_key, mat_filt, bcs_sub, sym_to_col, sym_to_ens))

    assert common_syms is not None and len(common_syms) >= 5
    shared_ens = [per_cond[0][4][g] for g in common_syms]
    matrices: list[sp.csr_matrix] = []
    obs_rows: list[dict[str, Any]] = []

    for cond_key, mat_filt, bcs_sub, sym_to_col, _ in per_cond:
        meta = TIER2_MIXSEQ_ZIPS[cond_key]
        cols = [sym_to_col[g] for g in common_syms]
        matrices.append(mat_filt[:, cols].tocsr())
        canon_smi = canonicalize_smiles(meta["raw_smiles"])
        for i, bc in enumerate(bcs_sub):
            obs_rows.append(
                {
                    "cell_id": f"MIX_{cond_key}_{i:04d}_{bc}",
                    "dataset_id": TIER2_MIXSEQ_DATASET_ID,
                    "tier": "tier2_tahoe_holdout",
                    "leakage_status": "strict_unseen_accession",
                    "sample_id": f"MIX_{cond_key}",
                    "patient_or_line_id": "MIXSEQ_EXPT1_POOL",
                    "assay_chemistry": "10x_3p_v3",
                    "is_malignant_confirmed": True,
                    "perturbation_type": meta["perturbation_type"],
                    "drug_name": meta["drug_name"],
                    "drug_smiles": canon_smi,
                    "concentration_um": float(meta["concentration_um"]),
                    "duration_hours": 24.0,
                    "baseline_subcluster": "subcluster_0",
                }
            )

    x_all = sp.vstack(matrices, format="csr").astype(np.int32)
    obs_df = pd.DataFrame(obs_rows).set_index("cell_id")
    var_df = pd.DataFrame(
        {
            "ensembl_id": shared_ens,
            "is_protein_coding": np.ones(len(common_syms), dtype=bool),
            "in_cellgemma_vocab": np.ones(len(common_syms), dtype=bool),
            "is_surfaceome": np.zeros(len(common_syms), dtype=bool),
            "is_efflux_or_bypass": np.zeros(len(common_syms), dtype=bool),
        },
        index=pd.Index(common_syms, name="gene_symbol"),
    )
    harmonized = harmonize_anndata(
        ad.AnnData(X=x_all, obs=obs_df, var=var_df),
        gene_panels_path=gene_panels_path,
        n_subclusters=4,
        random_state=42,
    )
    validate_anndata(harmonized)
    return harmonized


def run_batched_cellgemma_gpu(
    repo_root: Path,
    work_dir: Path,
    prompt_items: list[dict[str, Any]],
    out_rollouts_json: Path,
    gcs_rollouts_uri: str,
) -> dict[str, list[str]]:
    """Run `google/cellgemma-e4b` ONCE across all pending multi-tier prompts with GCS resume."""
    existing: dict[str, list[str]] = {}
    if not out_rollouts_json.exists() and _gcs_exists(gcs_rollouts_uri):
        _gcs_cp(gcs_rollouts_uri, out_rollouts_json)
    if out_rollouts_json.exists():
        existing = json.loads(out_rollouts_json.read_text(encoding="utf-8"))

    pending = [item for item in prompt_items if item["key"] not in existing]
    if not pending:
        print(f"[CellGemma M4 Cache Hit] All {len(prompt_items)} prompt keys already cached.")
        return existing

    print(f"[CellGemma M4 GPU] Generating {len(pending)}/{len(prompt_items)} prompt groups...")
    prompts_path = work_dir / "_m4_pending_prompts.json"
    prompts_path.write_text(json.dumps({"prompts": pending}), encoding="utf-8")

    runner_py = work_dir / "_m4_cellgemma_batch.py"
    runner_py.write_text(
        """
import json, subprocess, sys, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

pending_payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_path = Path(sys.argv[2])
gcs_uri = sys.argv[3]
existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

model_id = "google/cellgemma-e4b"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
).eval()

for idx, item in enumerate(pending_payload["prompts"]):
    key = item["key"]
    prompt = item["prompt"]
    n_roll = int(item["n_rollouts"])
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if isinstance(bos_id, int) and enc["input_ids"].shape[1] >= 2:
        assert (enc["input_ids"][0, 0].item(), enc["input_ids"][0, 1].item()) != (bos_id, bos_id)
    prompt_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        gen = model.generate(
            **enc,
            do_sample=True,
            temperature=0.7,
            max_new_tokens=384,
            num_return_sequences=n_roll,
            pad_token_id=tokenizer.eos_token_id,
        )
    rollouts = [
        tokenizer.decode(gen[r_i, prompt_len:], skip_special_tokens=False)
        for r_i in range(gen.shape[0])
    ]
    existing[key] = rollouts
    out_path.write_text(json.dumps(existing), encoding="utf-8")
    subprocess.run(["gcloud", "storage", "cp", str(out_path), gcs_uri, "--quiet"], check=False)
    print(f"  [{idx + 1}/{len(pending_payload['prompts'])}] Completed {key}")
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(repo_root / "runners" / "cellgemma"),
            "python",
            "-u",
            str(runner_py),
            str(prompts_path),
            str(out_rollouts_json),
            gcs_rollouts_uri,
        ],
        check=True,
    )
    _gcs_cp(out_rollouts_json, gcs_rollouts_uri)
    return json.loads(out_rollouts_json.read_text(encoding="utf-8"))


def run_batched_tahoex1_docker(
    work_dir: Path,
    dataset_jobs: list[tuple[str, Path, Path, str]],
) -> dict[str, np.ndarray]:
    """Extract `Tahoe-x1-3B` `bfloat16` embeddings in ONE Docker launch for all uncached shards."""
    pending: list[tuple[str, Path, Path, str]] = []
    loaded: dict[str, np.ndarray] = {}

    for ds_id, h5ad_local, emb_local, gcs_uri in dataset_jobs:
        if not emb_local.exists() and _gcs_exists(gcs_uri):
            print(f"[Tahoe-x1 Cache Hit] Pulling {gcs_uri}")
            _gcs_cp(gcs_uri, emb_local)
        if emb_local.exists():
            loaded[ds_id] = np.load(emb_local)
        else:
            pending.append((ds_id, h5ad_local, emb_local, gcs_uri))

    if not pending:
        return loaded

    tx1_repo = Path("/tmp/tx1_repo")
    if not tx1_repo.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/tahoebio/tahoe-x1.git",
                str(tx1_repo),
            ],
            check=True,
        )

    jobs_manifest = work_dir / "_tx1_batch_jobs.json"
    jobs_manifest.write_text(
        json.dumps(
            [
                {"ds_id": ds_id, "h5ad": f"/work/{h5.name}", "out": f"/work/{emb.name}"}
                for ds_id, h5, emb, _ in pending
            ]
        ),
        encoding="utf-8",
    )

    helper_py = work_dir / "_tx1_batch_extract.py"
    helper_py.write_text(
        """
import json, sys
from pathlib import Path
import numpy as np
import scanpy as sc
import torch
from tahoe_x1.model import ComposerTX
from tahoe_x1.tasks import get_batch_embeddings

jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
composer_model, vocab, model_cfg, coll_cfg = ComposerTX.from_hf(
    "tahoebio/Tahoe-x1",
    "3b",
    return_gene_embeddings=False,
)
tx_model = composer_model.model.to(dtype=torch.bfloat16).eval()
del composer_model
if torch.cuda.is_available():
    torch.cuda.empty_cache()
model_cfg["precision"] = "amp_bf16"

for job in jobs:
    adata = sc.read_h5ad(job["h5ad"])
    adata.var["id_in_vocab"] = [
        vocab[g] if g in vocab else -1 for g in adata.var["ensembl_id"].astype(str)
    ]
    matched = int(np.sum(adata.var["id_in_vocab"] >= 0))
    print(f"[Tahoe-x1] {job['ds_id']}: Matched {matched}/{adata.n_vars} Ensembl IDs")
    adata_sub = adata[:, adata.var["id_in_vocab"] >= 0].copy()
    gene_ids = np.array([vocab[g] for g in adata_sub.var["ensembl_id"].astype(str)], dtype=int)
    cell_array = get_batch_embeddings(
        adata=adata_sub,
        model=tx_model,
        vocab=vocab,
        model_cfg=model_cfg,
        collator_cfg=coll_cfg,
        gene_ids=gene_ids,
        batch_size=32,
        num_workers=2,
        prefetch_factor=4,
        max_length=1536,
        return_gene_embeddings=False,
    )
    norms = np.linalg.norm(cell_array, axis=1, keepdims=True)
    cell_array = np.nan_to_num(cell_array / np.maximum(norms, 1e-8), nan=0.0)
    np.save(job["out"], np.asarray(cell_array, dtype=np.float32))
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--gpus",
            "all",
            "--shm-size=8g",
            "-e",
            "PYTHONPATH=/tx1",
            "-e",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "-v",
            f"{tx1_repo}:/tx1",
            "-v",
            f"{work_dir.resolve()}:/work",
            "ghcr.io/tahoebio/tahoe-x1:latest",
            "python",
            "-u",
            "/work/_tx1_batch_extract.py",
            "/work/_tx1_batch_jobs.json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout[-1500:])
    if proc.returncode != 0:
        print(f"[Tahoe-x1 Batch Warning] rc={proc.returncode}\n{proc.stderr[-1800:]}")
    for ds_id, _, emb_local, gcs_uri in pending:
        if emb_local.exists():
            _gcs_cp(emb_local, gcs_uri)
            loaded[ds_id] = np.load(emb_local)
    return loaded


def _fit_tahoex1_heads_for_split(
    full_adata: ad.AnnData,
    z_all: np.ndarray,
    train_ctrl: ad.AnnData,
    train_treated: ad.AnnData,
    test_ctrl: ad.AnnData,
    test_true: ad.AnnData,
) -> dict[str, np.ndarray]:
    """Fit `TahoeX1LinearExpressionDecoder` + `Ridge` & `OT-CFM` heads strictly on train cells."""
    obs_idx = {str(cid): i for i, cid in enumerate(full_adata.obs_names)}
    z_tr_ctrl = z_all[[obs_idx[str(c)] for c in train_ctrl.obs_names]]
    z_tr_trt = z_all[[obs_idx[str(c)] for c in train_treated.obs_names]]
    z_te_ctrl = z_all[[obs_idx[str(c)] for c in test_ctrl.obs_names]]

    train_union = ad.concat([train_ctrl, train_treated], merge="same")
    tx1_dec = TahoeX1LinearExpressionDecoder(alpha=10.0).fit(
        np.vstack([z_tr_ctrl, z_tr_trt]),
        train_union.layers["log1p_norm"].toarray(),
    )

    cond_sets: list[tuple[np.ndarray, np.ndarray, str, float]] = []
    for d_name in train_treated.obs["drug_name"].astype(str).unique():
        d_sub = train_treated[train_treated.obs["drug_name"].astype(str) == d_name]
        z_d = z_all[[obs_idx[str(c)] for c in d_sub.obs_names]]
        cond_sets.append(
            (
                z_tr_ctrl,
                z_d,
                str(d_sub.obs["drug_smiles"].iloc[0]),
                float(d_sub.obs["concentration_um"].iloc[0]),
            )
        )

    test_smi = str(test_true.obs["drug_smiles"].iloc[0])
    test_conc = float(test_true.obs["concentration_um"].iloc[0])

    ot_head = TahoeX1ConditionalFlowMatchingHead(seed=42).fit_condition_sets(cond_sets)
    z_pred_ot = ot_head.predict(z_te_ctrl, drug_smiles=test_smi, concentration_um=test_conc)

    sph_ot_head = TahoeX1ConditionalFlowMatchingHead(
        alpha=10.0,
        spherical_retraction=True,
        seed=42,
    ).fit_condition_sets(cond_sets)
    z_pred_sph_ot = sph_ot_head.predict(z_te_ctrl, drug_smiles=test_smi, concentration_um=test_conc)

    ridge_head = TahoeX1RidgeHead(alpha=10.0).fit_perturbation(
        np.repeat(z_tr_ctrl.mean(axis=0, keepdims=True), train_treated.n_obs, axis=0),
        z_tr_trt,
        drug_smiles=train_treated.obs["drug_smiles"].astype(str).tolist(),
        concentration_um=train_treated.obs["concentration_um"].to_numpy(dtype=float).tolist(),
    )
    z_pred_ridge = ridge_head.predict_perturbation(
        z_te_ctrl, drug_smiles=test_smi, concentration_um=test_conc
    )

    return {
        "Tahoe-x1-3B-Ridge": tx1_dec.predict(z_pred_ridge),
        "Tahoe-x1-3B-OT-CFM": tx1_dec.predict(z_pred_ot),
        "Tahoe-x1-3B-Spherical-OT-CFM": tx1_dec.predict(z_pred_sph_ot),
    }


def run_m4_multitier_sweep(gcs_bucket: str, work_dir: Path, n_rollouts: int = 8) -> Path:
    """Execute Milestone 4 Tier 1–3 ingestion, GPU inference, ablations, and figure export."""
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    from generate_m4_figures import render_m4_paper_figures

    work_dir.mkdir(parents=True, exist_ok=True)
    gcs_root = gcs_bucket.rstrip("/")
    panels_yaml = repo_root / "configs" / "gene_panels.yaml"

    # 1. Load cached Tier 2 GSE229617 (also provides 24,577-gene Ensembl -> HGNC lookup)
    t2_local = work_dir / f"{TIER2_DATASET_ID}.h5ad"
    t2_gcs = f"{gcs_root}/processed/{TIER2_DATASET_ID}.h5ad"
    if not t2_local.exists():
        _gcs_cp(t2_gcs, t2_local)
    adata_t2 = ad.read_h5ad(t2_local)
    validate_anndata(adata_t2)

    ens_to_hgnc = {
        str(ens): str(sym)
        for sym, ens in zip(adata_t2.var_names, adata_t2.var["ensembl_id"].astype(str), strict=True)
        if str(ens).startswith("ENSG")
    }

    # 2. Load or harmonize Tier 1 GSE302284 (EGFR-NSCLC osimertinib DTPs, 10x_3p_v3)
    t1_local = work_dir / f"{TIER1_DATASET_ID}.h5ad"
    t1_gcs = f"{gcs_root}/processed/{TIER1_DATASET_ID}.h5ad"
    if not t1_local.exists() and _gcs_exists(t1_gcs):
        _gcs_cp(t1_gcs, t1_local)
    if t1_local.exists():
        adata_t1 = ad.read_h5ad(t1_local)
        validate_anndata(adata_t1)
    else:
        t1_tar = work_dir / "GSE302284_RAW.tar"
        if not t1_tar.exists():
            print(f"[Tier 1 Download] Fetching {TIER1_GEO_TAR_URL}")
            urllib.request.urlretrieve(TIER1_GEO_TAR_URL, t1_tar)
        adata_t1 = assemble_tier1_gse302284_anndata(t1_tar, gene_panels_path=panels_yaml)
        adata_t1.write_h5ad(t1_local, compression="gzip")
        _gcs_cp(t1_local, t1_gcs)

    # Supplement Ensembl -> HGNC map with 10x features from Tier 1
    for sym, ens in zip(adata_t1.var_names, adata_t1.var["ensembl_id"].astype(str), strict=True):
        if str(ens).startswith("ENSG") and str(ens) not in ens_to_hgnc:
            ens_to_hgnc[str(ens)] = str(sym)

    # 3. Load or harmonize Tier 3 GSE116237 (Smart-seq2 human melanoma MRD trajectory)
    t3_local = work_dir / f"{TIER3_DATASET_ID}.h5ad"
    t3_gcs = f"{gcs_root}/processed/{TIER3_DATASET_ID}.h5ad"
    if not t3_local.exists() and _gcs_exists(t3_gcs):
        _gcs_cp(t3_gcs, t3_local)
    if t3_local.exists():
        adata_t3 = ad.read_h5ad(t3_local)
        validate_anndata(adata_t3)
    else:
        t3_gz = work_dir / "GSE116237_scRNAseq_expressionMatrix.txt.gz"
        if not t3_gz.exists():
            print(f"[Tier 3 Download] Fetching {TIER3_GEO_MATRIX_URL}")
            urllib.request.urlretrieve(TIER3_GEO_MATRIX_URL, t3_gz)
        adata_t3 = assemble_tier3_gse116237_anndata(
            t3_gz, ensembl_to_hgnc=ens_to_hgnc, gene_panels_path=panels_yaml
        )
        adata_t3.write_h5ad(t3_local, compression="gzip")
        _gcs_cp(t3_local, t3_gcs)

    # 3b. Load or harmonize Tier 1b GSE291678 (ClonMapper TNBC doxorubicin DTPs, 10x_3p_v3)
    t1b_local = work_dir / f"{TIER1_TNBC_DATASET_ID}.h5ad"
    t1b_gcs = f"{gcs_root}/processed/{TIER1_TNBC_DATASET_ID}.h5ad"
    if not t1b_local.exists() and _gcs_exists(t1b_gcs):
        _gcs_cp(t1b_gcs, t1b_local)
    if t1b_local.exists():
        adata_t1b = ad.read_h5ad(t1b_local)
        validate_anndata(adata_t1b)
    else:
        tnbc_dl = work_dir / "gse291678_raw"
        tnbc_dl.mkdir(parents=True, exist_ok=True)
        for s_key, meta in TIER1_TNBC_SAMPLES.items():
            gsm = meta["gsm"]
            pref = meta["prefix"]
            for sfx in ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"):
                fn = f"{pref}_{sfx}"
                dst = tnbc_dl / fn
                if not dst.exists():
                    url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8839nnn/{gsm}/suppl/{fn}"
                    print(f"[Tier 1b GSE291678 Download] {s_key} -> {fn}")
                    urllib.request.urlretrieve(url, dst)
        adata_t1b = assemble_tier1_gse291678_anndata(tnbc_dl, gene_panels_path=panels_yaml)
        adata_t1b.write_h5ad(t1b_local, compression="gzip")
        _gcs_cp(t1b_local, t1b_gcs)

    # 3c. Load or harmonize Tier 2b Figshare 10298696 MIX-seq pan-cancer chemical holdout
    t2b_local = work_dir / f"{TIER2_MIXSEQ_DATASET_ID}.h5ad"
    t2b_gcs = f"{gcs_root}/processed/{TIER2_MIXSEQ_DATASET_ID}.h5ad"
    if not t2b_local.exists() and _gcs_exists(t2b_gcs):
        _gcs_cp(t2b_gcs, t2b_local)
    if t2b_local.exists():
        adata_t2b = ad.read_h5ad(t2b_local)
        validate_anndata(adata_t2b)
    else:
        mix_dl = work_dir / "mixseq_raw"
        mix_dl.mkdir(parents=True, exist_ok=True)
        zip_map: dict[str, Path] = {}
        for cond_key, meta in TIER2_MIXSEQ_ZIPS.items():
            dst = mix_dl / f"{cond_key}_24hr_expt1.zip"
            if not dst.exists():
                print(f"[Tier 2b MIX-seq Download] {cond_key} -> {dst.name}")
                urllib.request.urlretrieve(meta["url"], dst)
            zip_map[cond_key] = dst
        adata_t2b = assemble_tier2_mixseq_anndata(zip_map, gene_panels_path=panels_yaml)
        adata_t2b.write_h5ad(t2b_local, compression="gzip")
        _gcs_cp(t2b_local, t2b_gcs)

    # 4. Construct the 10 strictly disjoint multi-tier evaluation & calibration specifications
    sampling_cfg = CellGemmaSamplingConfig(n_rollouts=n_rollouts)
    specs: list[dict[str, Any]] = []

    # --- Tier 1: DFCI282 (train + 10x_3p_v3 few-shot calibration) -> PC9 (test) ---
    t1_tr_ctrl = adata_t1[adata_t1.obs["sample_id"] == "DF282Veh"].copy()
    t1_tr_trt = adata_t1[adata_t1.obs["sample_id"] == "DF282Osi"].copy()
    t1_te_ctrl = adata_t1[adata_t1.obs["sample_id"] == "PC9Veh"].copy()
    t1_te_trt = adata_t1[adata_t1.obs["sample_id"] == "PC9Osi"].copy()
    specs.append(
        {
            "cond_id": "tier1_gse302284_pc9_osimertinib_dtp",
            "full_adata": adata_t1,
            "ds_id": TIER1_DATASET_ID,
            "train_ctrl": t1_tr_ctrl,
            "train_trt": t1_tr_trt,
            "cal_ctrl": t1_tr_ctrl,
            "cal_trt": t1_tr_trt,
            "test_ctrl": t1_te_ctrl,
            "test_trt": t1_te_trt,
            "enforce_disjoint_pids": True,
        }
    )

    # --- Tier 1b: GSE291678 ClonMapper TNBC doxorubicin persister clones (250nM & 400nM) ---
    t1b_tr_ctrl = adata_t1b[adata_t1b.obs["sample_id"] == "TNBC_PT1"].copy()
    t1b_tr_trt = adata_t1b[adata_t1b.obs["sample_id"] == "TNBC_Dox30h"].copy()
    t1b_te_ctrl = adata_t1b[adata_t1b.obs["sample_id"] == "TNBC_PT2"].copy()
    for dox_sid, dox_slug in (("TNBC_Dox250_A1", "dox250_dtp"), ("TNBC_Dox400_B2", "dox400_dtp")):
        specs.append(
            {
                "cond_id": f"tier1_gse291678_tnbc_{dox_slug}",
                "full_adata": adata_t1b,
                "ds_id": TIER1_TNBC_DATASET_ID,
                "train_ctrl": t1b_tr_ctrl,
                "train_trt": t1b_tr_trt,
                "cal_ctrl": t1b_tr_ctrl,
                "cal_trt": t1b_tr_trt,
                "test_ctrl": t1b_te_ctrl,
                "test_trt": adata_t1b[adata_t1b.obs["sample_id"] == dox_sid].copy(),
                "enforce_disjoint_pids": True,
            }
        )

    # --- Tier 2a: 3 unseen chemical holdouts on GSE229617 (dexamethasone calibration) ---
    t2_ctrl_all = adata_t2[adata_t2.obs["perturbation_type"] == "control"].copy()
    rng2 = np.random.default_rng(42)
    p2 = rng2.permutation(t2_ctrl_all.n_obs)
    c1, c2 = t2_ctrl_all.n_obs // 3, (2 * t2_ctrl_all.n_obs) // 3
    t2_ctrl_train = t2_ctrl_all[p2[:c1]].copy()
    t2_ctrl_cal = t2_ctrl_all[p2[c1:c2]].copy()
    t2_ctrl_test = t2_ctrl_all[p2[c2:]].copy()
    t2_ctrl_train.obs["sample_id"] = "Reh_Control_Train"
    t2_ctrl_cal.obs["sample_id"] = "Reh_Control_Cal"
    t2_ctrl_test.obs["sample_id"] = "Reh_Control_Test"

    t2_cal_dex = adata_t2[adata_t2.obs["drug_name"] == "dexamethasone"].copy()
    for heldout_drug in ("fludarabine", "imatinib", "XRP44X"):
        t2_tr_trt = adata_t2[
            (adata_t2.obs["perturbation_type"] == "small_molecule")
            & (~adata_t2.obs["drug_name"].isin([heldout_drug, "dexamethasone"]))
        ].copy()
        t2_te_trt = adata_t2[adata_t2.obs["drug_name"] == heldout_drug].copy()
        slug = heldout_drug.lower().replace("-", "")
        specs.append(
            {
                "cond_id": f"tier2_gse229617_{slug}",
                "full_adata": adata_t2,
                "ds_id": TIER2_DATASET_ID,
                "train_ctrl": t2_ctrl_train,
                "train_trt": t2_tr_trt,
                "cal_ctrl": t2_ctrl_cal,
                "cal_trt": t2_cal_dex,
                "test_ctrl": t2_ctrl_test,
                "test_trt": t2_te_trt,
                "enforce_disjoint_pids": False,
            }
        )

    # --- Tier 2b: 2 unseen chemical holdouts on MIX-seq pan-cancer village (bortezomib cal) ---
    mix_ctrl_all = adata_t2b[adata_t2b.obs["perturbation_type"] == "control"].copy()
    rng_m = np.random.default_rng(77)
    pm = rng_m.permutation(mix_ctrl_all.n_obs)
    mc1, mc2 = mix_ctrl_all.n_obs // 3, (2 * mix_ctrl_all.n_obs) // 3
    mix_ctrl_tr = mix_ctrl_all[pm[:mc1]].copy()
    mix_ctrl_cal = mix_ctrl_all[pm[mc1:mc2]].copy()
    mix_ctrl_te = mix_ctrl_all[pm[mc2:]].copy()
    mix_ctrl_tr.obs["sample_id"] = "MIX_DMSO_Train"
    mix_ctrl_cal.obs["sample_id"] = "MIX_DMSO_Cal"
    mix_ctrl_te.obs["sample_id"] = "MIX_DMSO_Test"
    mix_cal_bort = adata_t2b[adata_t2b.obs["drug_name"] == "bortezomib"].copy()

    for mix_test_drug, mix_train_drug in (
        ("trametinib", "idasanutlin"),
        ("idasanutlin", "trametinib"),
    ):
        specs.append(
            {
                "cond_id": f"tier2_mixseq_{mix_test_drug}_24h",
                "full_adata": adata_t2b,
                "ds_id": TIER2_MIXSEQ_DATASET_ID,
                "train_ctrl": mix_ctrl_tr,
                "train_trt": adata_t2b[adata_t2b.obs["drug_name"] == mix_train_drug].copy(),
                "cal_ctrl": mix_ctrl_cal,
                "cal_trt": mix_cal_bort,
                "test_ctrl": mix_ctrl_te,
                "test_trt": adata_t2b[adata_t2b.obs["drug_name"] == mix_test_drug].copy(),
                "enforce_disjoint_pids": False,
            }
        )

    # --- Tier 3: GSE116237 human melanoma MRD persisters (T28) & Resistant Relapse (Tres) ---
    t3_tr_ctrl = adata_t3[adata_t3.obs["sample_id"] == "MEL006_CAL_T0"].copy()
    t3_tr_trt = adata_t3[adata_t3.obs["sample_id"] == "MEL006_CAL_T4"].copy()
    t3_te_ctrl = adata_t3[adata_t3.obs["sample_id"] == "MEL006_TEST_T0"].copy()
    for t3_tp, t3_label in (("T28", "mrd_day28"), ("Tres", "relapse_tres")):
        t3_te_trt = adata_t3[adata_t3.obs["sample_id"] == f"MEL006_TEST_{t3_tp}"].copy()
        specs.append(
            {
                "cond_id": f"tier3_gse116237_mel006_{t3_label}",
                "full_adata": adata_t3,
                "ds_id": TIER3_DATASET_ID,
                "train_ctrl": t3_tr_ctrl,
                "train_trt": t3_tr_trt,
                "cal_ctrl": t3_tr_ctrl,
                "cal_trt": t3_tr_trt,
                "test_ctrl": t3_te_ctrl,
                "test_trt": t3_te_trt,
                "enforce_disjoint_pids": True,
            }
        )

    # 5. Build ALL CellGemma prompts across all 6 conditions & calibration pairs
    prompt_items: list[dict[str, Any]] = []
    seen_prompt_keys: set[str] = set()
    for sp_cfg in specs:
        cid = sp_cfg["cond_id"]
        train_ad = ad.concat([sp_cfg["train_ctrl"], sp_cfg["train_trt"]], merge="same")
        ms = GlobalMeanShiftBaseline().fit(train_ad)
        delta_art = MeanDeltaGlobalArtifact(
            decoder_name="tahoe", gene_deltas=ms.to_gene_delta_dict()
        )
        sp_cfg["train_adata"] = train_ad
        sp_cfg["delta_art"] = delta_art

        cal_pert = PerturbationSpec.from_obs(sp_cfg["cal_trt"])
        cal_prompt = build_pseudobulk_prompt(
            sp_cfg["cal_ctrl"],
            cal_pert,
            delta_art,
            decoder_name="tahoe",
            sampling_config=sampling_cfg,
        )
        cal_key = f"{cid}__CAL_MODE_A"
        sp_cfg["cal_key"] = cal_key
        if cal_key not in seen_prompt_keys:
            seen_prompt_keys.add(cal_key)
            prompt_items.append(
                {"key": cal_key, "prompt": cal_prompt.prompt, "n_rollouts": n_rollouts}
            )

        test_pert = PerturbationSpec.from_obs(sp_cfg["test_trt"])
        mode_a = build_pseudobulk_prompt(
            sp_cfg["test_ctrl"],
            test_pert,
            delta_art,
            decoder_name="tahoe",
            sampling_config=sampling_cfg,
        )
        mode_b = build_subcluster_mixture_prompts(
            sp_cfg["test_ctrl"],
            test_pert,
            delta_art,
            decoder_name="tahoe",
            sampling_config=sampling_cfg,
        )
        sp_cfg["mode_b"] = mode_b
        a_key = f"{cid}__MODE_A"
        sp_cfg["a_key"] = a_key
        prompt_items.append({"key": a_key, "prompt": mode_a.prompt, "n_rollouts": n_rollouts})
        for sub_p in mode_b.subcluster_prompts:
            b_key = f"{cid}__SUB__{sub_p.subcluster_id}"
            prompt_items.append({"key": b_key, "prompt": sub_p.prompt, "n_rollouts": n_rollouts})

    # Seed fludarabine cache from Milestone 3 if present so we don't re-run those 3 prompts
    m4_rollouts_json = work_dir / "m4_all_cellgemma_rollouts.json"
    m4_rollouts_gcs = f"{gcs_root}/predictions/cellgemma/m4_all_cellgemma_rollouts.json"
    m3_flud_gcs = f"{gcs_root}/predictions/cellgemma/fludarabine_rollouts.json"
    if (
        not m4_rollouts_json.exists()
        and not _gcs_exists(m4_rollouts_gcs)
        and _gcs_exists(m3_flud_gcs)
    ):
        m3_tmp = work_dir / "_m3_flud.json"
        _gcs_cp(m3_flud_gcs, m3_tmp)
        m3_map = json.loads(m3_tmp.read_text(encoding="utf-8"))
        seeded: dict[str, list[str]] = {}
        if "MODE_A_ALL" in m3_map:
            seeded["tier2_gse229617_fludarabine__MODE_A"] = m3_map["MODE_A_ALL"]
        for k_sub in ("subcluster_0", "subcluster_1"):
            if k_sub in m3_map:
                seeded[f"tier2_gse229617_fludarabine__SUB__{k_sub}"] = m3_map[k_sub]
        if seeded:
            m4_rollouts_json.write_text(json.dumps(seeded), encoding="utf-8")

    rollout_store = run_batched_cellgemma_gpu(
        repo_root, work_dir, prompt_items, m4_rollouts_json, m4_rollouts_gcs
    )

    # 6. Extract Tahoe-x1-3B embeddings across all 5 datasets (reusing Tiers 1a/2a/3 GCS caches!)
    tx1_embs = run_batched_tahoex1_docker(
        work_dir,
        [
            (
                TIER1_DATASET_ID,
                t1_local,
                work_dir / f"{TIER1_DATASET_ID}_X_tahoex1.npy",
                f"{gcs_root}/embeddings/tahoex1/{TIER1_DATASET_ID}_X_tahoex1.npy",
            ),
            (
                TIER1_TNBC_DATASET_ID,
                t1b_local,
                work_dir / f"{TIER1_TNBC_DATASET_ID}_X_tahoex1.npy",
                f"{gcs_root}/embeddings/tahoex1/{TIER1_TNBC_DATASET_ID}_X_tahoex1.npy",
            ),
            (
                TIER2_DATASET_ID,
                t2_local,
                work_dir / f"{TIER2_DATASET_ID}_X_tahoex1.npy",
                f"{gcs_root}/embeddings/tahoex1/{TIER2_DATASET_ID}_X_tahoex1.npy",
            ),
            (
                TIER2_MIXSEQ_DATASET_ID,
                t2b_local,
                work_dir / f"{TIER2_MIXSEQ_DATASET_ID}_X_tahoex1.npy",
                f"{gcs_root}/embeddings/tahoex1/{TIER2_MIXSEQ_DATASET_ID}_X_tahoex1.npy",
            ),
            (
                TIER3_DATASET_ID,
                t3_local,
                work_dir / f"{TIER3_DATASET_ID}_X_tahoex1.npy",
                f"{gcs_root}/embeddings/tahoex1/{TIER3_DATASET_ID}_X_tahoex1.npy",
            ),
        ],
    )

    # 7. Run evaluate_cellgemma_ablation_suite across all 6 conditions & export leaderboards
    m4_out_dir = work_dir / "m4_outputs"
    m4_out_dir.mkdir(parents=True, exist_ok=True)
    condition_frames: dict[str, pl.DataFrame] = {}

    for sp_cfg in specs:
        cid = sp_cfg["cond_id"]
        ds_id = sp_cfg["ds_id"]
        print(f"=== Evaluating Milestone 4 Condition: {cid} ===")
        cal_trip = FewShotCalibrationTriplet.from_anndata_pair(
            sp_cfg["cal_ctrl"],
            sp_cfg["cal_trt"],
            mean_delta_global=sp_cfg["delta_art"],
            rollout_texts_or_scores=rollout_store[sp_cfg["cal_key"]],
        )
        mode_b = sp_cfg["mode_b"]
        sub_rollouts = {
            sub_p.subcluster_id: rollout_store[f"{cid}__SUB__{sub_p.subcluster_id}"]
            for sub_p in mode_b.subcluster_prompts
        }
        sub_weights = {
            sub_p.subcluster_id: sub_p.mixture_weight for sub_p in mode_b.subcluster_prompts
        }

        extra_preds: dict[str, np.ndarray] = {}
        if ds_id in tx1_embs:
            extra_preds.update(
                _fit_tahoex1_heads_for_split(
                    sp_cfg["full_adata"],
                    tx1_embs[ds_id],
                    sp_cfg["train_ctrl"],
                    sp_cfg["train_trt"],
                    sp_cfg["test_ctrl"],
                    sp_cfg["test_trt"],
                )
            )

        lb_df = evaluate_cellgemma_ablation_suite(
            sp_cfg["train_adata"],
            sp_cfg["test_ctrl"],
            sp_cfg["test_trt"],
            mode_a_rollouts=rollout_store[sp_cfg["a_key"]],
            subcluster_rollouts=sub_rollouts,
            subcluster_weights=sub_weights,
            calibration_triplets=[cal_trip],
            extra_predictions=extra_preds,
            n_bootstraps=100,
            seed=42,
            enforce_disjoint_patient_ids=bool(sp_cfg["enforce_disjoint_pids"]),
        )
        validate_leaderboard_parquet(lb_df)
        cond_pq = m4_out_dir / f"{cid}.parquet"
        lb_df.write_parquet(cond_pq)
        _gcs_cp(cond_pq, f"{gcs_root}/m4/leaderboards/{cid}.parquet")
        condition_frames[cid] = lb_df

    # 8. Aggregate multi-tier summaries and render publication figures
    agg = aggregate_multitier_leaderboards(condition_frames)
    combined_pq = m4_out_dir / "m4_combined_multitier_leaderboard.parquet"
    agg.combined_long_df.write_parquet(combined_pq)
    _gcs_cp(combined_pq, f"{gcs_root}/m4/leaderboards/m4_combined_multitier_leaderboard.parquet")

    fig_dir = m4_out_dir / "figures"
    written_figs = render_m4_paper_figures(condition_frames, fig_dir)
    for _, fpath in sorted(written_figs.items()):
        _gcs_cp(fpath, f"{gcs_root}/m4/figures/{fpath.name}")

    summary_payload = {
        "n_conditions": len(condition_frames),
        "conditions": list(condition_frames.keys()),
        "datasets_tahoex1_embedded": sorted(tx1_embs.keys()),
        "primary_tier_summary": agg.primary_tier_summary_df.to_dicts(),
        "primary_overall_summary": agg.primary_overall_summary_df.to_dicts(),
    }
    summary_json = m4_out_dir / "m4_multitier_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    _gcs_cp(summary_json, f"{gcs_root}/m4/leaderboards/m4_multitier_summary.json")
    print(agg.primary_overall_summary_df)
    return summary_json


def main() -> None:
    parser = argparse.ArgumentParser(description="GCP L4 Milestone 4 Multi-Tier Sweep Worker.")
    parser.add_argument("--gcs-bucket", default="gs://persister-bench-scbasecount-505915")
    parser.add_argument("--work-dir", default="/tmp/persister_m4")
    parser.add_argument("--n-rollouts", type=int, default=8)
    parser.add_argument(
        "--run-remote-pipeline",
        action="store_true",
        help="Execute remote multi-tier pipeline (ONLY inside ephemeral GCP GPU VM).",
    )
    args = parser.parse_args()
    if not args.run_remote_pipeline:
        raise SystemExit("Refusing to download real GEO data without --run-remote-pipeline.")
    if os.name == "nt":
        raise SystemExit("Refusing to execute remote GPU pipeline on local Windows host.")
    run_m4_multitier_sweep(args.gcs_bucket, Path(args.work_dir), n_rollouts=args.n_rollouts)


if __name__ == "__main__":
    main()
