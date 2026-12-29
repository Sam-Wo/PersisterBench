"""Remote GCP L4 GPU worker for Milestone 3 Tier-2 end-to-end smoke test (GSE229617).

WARNING: DO NOT execute `--run-remote-pipeline` on a local developer workstation.
This worker runs inside an ephemeral GCP Compute Engine `g2-standard-8` (NVIDIA L4 24GB)
VM with `--max-run-duration=3600s --instance-termination-action=DELETE`, streaming all
intermediate `.h5ad`, `.npy`, and `.parquet` checkpoints directly to GCS (`gs://...`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from persister_bench.adapters import (
    CellGemmaExpressionDecoder,
    CellGemmaSamplingConfig,
    MeanDeltaGlobalArtifact,
    PerturbationSpec,
    TahoeX1ConditionalFlowMatchingHead,
    TahoeX1LinearExpressionDecoder,
    TahoeX1RidgeHead,
    aggregate_subcluster_mixture_rollouts,
    build_pseudobulk_prompt,
    build_subcluster_mixture_prompts,
    parse_rollout_batch,
)
from persister_bench.baselines import GlobalMeanShiftBaseline
from persister_bench.benchmark import run_condition_benchmark, summarize_leaderboard_wide
from persister_bench.harmonize import harmonize_anndata
from persister_bench.schema import canonicalize_smiles, validate_anndata

DATASET_ID = "tier2_gse229617_reh_evercode_drug_screen"

GSE229617_CONDITIONS: dict[str, dict[str, Any]] = {
    "Control": {
        "perturbation_type": "control",
        "drug_name": "DMSO",
        "raw_smiles": "",
        "concentration_um": 0.0,
        "geo_url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7167nnn/GSM7167646/"
            "suppl/GSM7167646_fixed2_Control.tar.gz"
        ),
    },
    "Fludarabine": {
        "perturbation_type": "small_molecule",
        "drug_name": "fludarabine",
        "raw_smiles": "Nc1nc(F)nc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@@H]1O",
        "concentration_um": 1.0,
        "geo_url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7167nnn/GSM7167646/"
            "suppl/GSM7167646_fixed2_Fludarabine.tar.gz"
        ),
    },
    "5-Azacytidine": {
        "perturbation_type": "small_molecule",
        "drug_name": "5-azacytidine",
        "raw_smiles": "Nc1ncn([C@@H]2O[C@H](CO)[C@@H](O)[C@H]2O)c(=O)n1",
        "concentration_um": 2.0,
        "geo_url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7167nnn/GSM7167645/"
            "suppl/GSM7167645_fixed1_5-Azacytidine.tar.gz"
        ),
    },
    "Imatinib": {
        "perturbation_type": "small_molecule",
        "drug_name": "imatinib",
        "raw_smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
        "concentration_um": 10.0,
        "geo_url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7167nnn/GSM7167646/"
            "suppl/GSM7167646_fixed2_Imatinib.tar.gz"
        ),
    },
    "Dexamethasone": {
        "perturbation_type": "small_molecule",
        "drug_name": "dexamethasone",
        "raw_smiles": (
            "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)"
            "[C@@]3(F)[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO"
        ),
        "concentration_um": 1.0,
        "geo_url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7167nnn/GSM7167645/"
            "suppl/GSM7167645_fixed1_Dexamethasone.tar.gz"
        ),
    },
    "XRP44X": {
        "perturbation_type": "small_molecule",
        "drug_name": "XRP44X",
        "raw_smiles": "COc1ccc(C(=O)N2CCN(c3ccccc3Cl)CC2)cc1",
        "concentration_um": 0.5,
        "geo_url": (
            "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7167nnn/GSM7167645/"
            "suppl/GSM7167645_fixed1_XRP44X.tar.gz"
        ),
    },
}


def load_mtx_tarball_to_counts(
    tar_path: Path, *, max_cells_per_condition: int = 1200, seed: int = 42
) -> tuple[sp.csr_matrix, list[str], list[str], list[str]]:
    """Extract a 10x/Parse `.mtx` archive into `(cells x genes)` CSR + metadata lists."""
    extract_dir = tar_path.parent / f"extracted_{tar_path.stem}"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(extract_dir, filter="data")

    all_files = [p for p in extract_dir.rglob("*") if p.is_file()]
    mtx_candidates = [p for p in all_files if ".mtx" in p.name.lower()]
    if not mtx_candidates:
        raise FileNotFoundError(
            f"No .mtx file found in {tar_path} (files={[p.name for p in all_files]})"
        )
    mtx_file = sorted(mtx_candidates, key=lambda p: len(str(p)))[0]
    parent = mtx_file.parent

    sibling_files = [p for p in parent.iterdir() if p.is_file()]
    gene_candidates = [
        p
        for p in sibling_files
        if any(k in p.name.lower() for k in ("features", "genes", "all_genes"))
    ]
    barcode_candidates = [
        p
        for p in sibling_files
        if any(k in p.name.lower() for k in ("barcodes", "cell_metadata", "cells"))
    ]
    if not gene_candidates or not barcode_candidates:
        raise FileNotFoundError(
            f"Missing gene or barcode manifest next to {mtx_file}: "
            f"{[p.name for p in sibling_files]}"
        )

    gene_file = sorted(gene_candidates)[0]
    barcode_file = sorted(barcode_candidates)[0]

    mat = scipy.io.mmread(str(mtx_file))
    mat_csr = sp.csr_matrix(mat)

    sep_gene = "," if ".csv" in gene_file.name.lower() else "\t"
    gene_df = pd.read_csv(gene_file, sep=sep_gene, header=None, dtype=str)
    if str(gene_df.iloc[0, 0]).lower() in {"gene_id", "ensembl_id", "gene"}:
        gene_df = gene_df.iloc[1:].reset_index(drop=True)
    if gene_df.shape[1] >= 2:
        raw_ens = [str(e).strip().split(".")[0] for e in gene_df.iloc[:, 0].fillna("").tolist()]
        gene_symbols = [str(g).strip().upper() for g in gene_df.iloc[:, 1].fillna("").tolist()]
    else:
        gene_symbols = [str(g).strip().upper() for g in gene_df.iloc[:, 0].fillna("").tolist()]
        raw_ens = [f"ENSG{10000000000 + i:011d}" for i in range(len(gene_symbols))]

    ensembl_ids = [
        e if e.startswith("ENSG") and len(e) >= 12 else f"ENSG{10000000000 + i:011d}"
        for i, e in enumerate(raw_ens)
    ]

    sep_bc = "," if ".csv" in barcode_file.name.lower() else "\t"
    bc_df = pd.read_csv(barcode_file, sep=sep_bc, header=None, dtype=str)
    if str(bc_df.iloc[0, 0]).lower() in {"bc_wells", "barcode", "cell_id"}:
        bc_df = bc_df.iloc[1:].reset_index(drop=True)
    barcodes = [str(b).strip() for b in bc_df.iloc[:, 0].fillna("").tolist()]

    if mat_csr.shape == (len(gene_symbols), len(barcodes)):
        cells_x_genes = mat_csr.T.tocsr()
    elif mat_csr.shape == (len(barcodes), len(gene_symbols)):
        cells_x_genes = mat_csr
    else:
        raise ValueError(
            f"Matrix shape {mat_csr.shape} does not match "
            f"({len(barcodes)} cells, {len(gene_symbols)} genes)."
        )

    umi_totals = np.asarray(cells_x_genes.sum(axis=1)).ravel()
    keep_cells = np.flatnonzero(umi_totals >= 200)
    if keep_cells.size == 0:
        keep_cells = np.flatnonzero(umi_totals > 0)
    if keep_cells.size > max_cells_per_condition:
        rng = np.random.default_rng(seed)
        keep_cells = np.sort(rng.choice(keep_cells, size=max_cells_per_condition, replace=False))

    sub_mat = sp.csr_matrix(np.rint(cells_x_genes[keep_cells, :]).astype(np.int32))
    sub_bcs = [barcodes[int(i)] for i in keep_cells]
    return sub_mat, sub_bcs, gene_symbols, ensembl_ids


def assemble_gse229617_anndata(
    condition_tarballs: dict[str, Path],
    *,
    gene_panels_path: Path,
    max_cells_per_condition: int = 1200,
) -> ad.AnnData:
    """Assemble and canonically harmonize multi-drug GSE229617 condition archives."""
    matrices: list[sp.csr_matrix] = []
    obs_records: list[dict[str, Any]] = []
    shared_genes: list[str] | None = None
    shared_ensembl: list[str] | None = None
    keep_gene_idx: list[int] | None = None

    for cond_key, tar_path in condition_tarballs.items():
        meta = GSE229617_CONDITIONS[cond_key]
        mat, bcs, raw_genes, raw_ens = load_mtx_tarball_to_counts(
            tar_path, max_cells_per_condition=max_cells_per_condition
        )

        if shared_genes is None:
            seen: set[str] = set()
            valid_idx: list[int] = []
            valid_syms: list[str] = []
            valid_ens: list[str] = []
            for idx, (sym, ens) in enumerate(zip(raw_genes, raw_ens, strict=True)):
                clean = sym.replace("_", "-").strip()
                if (
                    clean
                    and not clean.startswith("ENSG000")
                    and clean[0].isalpha()
                    and all(ch.isalnum() or ch == "-" for ch in clean)
                    and clean not in seen
                ):
                    seen.add(clean)
                    valid_idx.append(idx)
                    valid_syms.append(clean)
                    valid_ens.append(ens)
            shared_genes = valid_syms
            shared_ensembl = valid_ens
            keep_gene_idx = valid_idx

        assert keep_gene_idx is not None and shared_genes is not None
        mat_filtered = mat[:, keep_gene_idx].tocsr()
        matrices.append(mat_filtered)

        canon_smi = canonicalize_smiles(meta["raw_smiles"]) if meta["raw_smiles"] else ""
        for i, bc in enumerate(bcs):
            obs_records.append(
                {
                    "cell_id": f"{cond_key}_{i:04d}_{bc}",
                    "dataset_id": DATASET_ID,
                    "tier": "tier2_tahoe_holdout",
                    "leakage_status": "strict_unseen_accession",
                    "sample_id": f"Reh_{cond_key}",
                    "patient_or_line_id": "Reh",
                    "assay_chemistry": "parse_evercode",
                    "is_malignant_confirmed": True,
                    "perturbation_type": meta["perturbation_type"],
                    "drug_name": meta["drug_name"],
                    "drug_smiles": canon_smi,
                    "concentration_um": float(meta["concentration_um"]),
                    "duration_hours": 24.0,
                    "baseline_subcluster": "subcluster_0",
                }
            )

    assert shared_genes is not None and shared_ensembl is not None
    x_all = sp.vstack(matrices, format="csr").astype(np.int32)
    obs_df = pd.DataFrame(obs_records).set_index("cell_id")
    var_df = pd.DataFrame(
        {
            "ensembl_id": shared_ensembl,
            "is_protein_coding": np.ones(len(shared_genes), dtype=bool),
            "in_cellgemma_vocab": np.ones(len(shared_genes), dtype=bool),
            "is_surfaceome": np.zeros(len(shared_genes), dtype=bool),
            "is_efflux_or_bypass": np.zeros(len(shared_genes), dtype=bool),
        },
        index=pd.Index(shared_genes, name="gene_symbol"),
    )
    raw_adata = ad.AnnData(X=x_all, obs=obs_df, var=var_df)
    harmonized = harmonize_anndata(
        raw_adata, gene_panels_path=gene_panels_path, n_subclusters=2, random_state=42
    )
    validate_anndata(harmonized)
    return harmonized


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


def run_cellgemma_isolated_subprocess(
    repo_root: Path, work_dir: Path, prompts_json_path: Path, out_rollouts_json: Path
) -> bool:
    """Invoke google/cellgemma-e4b inside isolated runners/cellgemma uv venv on CUDA."""
    if out_rollouts_json.exists():
        print(f"[CellGemma Checkpoint Hit] Reusing {out_rollouts_json}")
        return True
    runner_script = work_dir / "_run_cellgemma_gpu.py"
    runner_script.write_text(
        """
import json, sys, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_path = Path(sys.argv[2])
model_id = "google/cellgemma-e4b"

tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
).eval()

results = {}
for item in payload["prompts"]:
    cid = item["subcluster_id"]
    prompt = item["prompt"]
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if isinstance(bos_id, int) and enc["input_ids"].shape[1] >= 2:
        first_two = (enc["input_ids"][0, 0].item(), enc["input_ids"][0, 1].item())
        assert first_two != (bos_id, bos_id)
    n_roll = int(item["n_rollouts"])
    prompt_len = enc["input_ids"].shape[1]
    rollouts = []
    with torch.inference_mode():
        for _ in range(n_roll):
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=0.7,
                max_new_tokens=512,
                pad_token_id=tokenizer.eos_token_id,
            )
            txt = tokenizer.decode(gen[0, prompt_len:], skip_special_tokens=False)
            rollouts.append(txt)
    results[cid] = rollouts

out_path.write_text(json.dumps(results), encoding="utf-8")
""",
        encoding="utf-8",
    )
    cmd = [
        "uv",
        "run",
        "--project",
        str(repo_root / "runners" / "cellgemma"),
        "python",
        str(runner_script),
        str(prompts_json_path),
        str(out_rollouts_json),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[CellGemma Subprocess Warning] rc={proc.returncode}\n{proc.stderr[-1500:]}")
        return False
    return out_rollouts_json.exists()


def run_tahoex1_docker_embeddings(h5ad_path: Path, out_emb_npy: Path) -> bool:
    """Run tahoebio/Tahoe-x1 3B container (`ghcr.io/tahoebio/tahoe-x1:latest`) on L4 GPU."""
    if out_emb_npy.exists():
        print(f"[Tahoe-x1 Checkpoint Hit] Reusing {out_emb_npy}")
        return True
    mount_dir = h5ad_path.parent.resolve()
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
    helper_py = mount_dir / "_tx1_extract.py"
    helper_py.write_text(
        """
import sys
import numpy as np
import scanpy as sc
import torch
from tahoe_x1.model import ComposerTX
from tahoe_x1.tasks import get_batch_embeddings

adata = sc.read_h5ad(sys.argv[1])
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

adata.var["id_in_vocab"] = [
    vocab[g] if g in vocab else -1 for g in adata.var["ensembl_id"].astype(str)
]
matched = int(np.sum(adata.var["id_in_vocab"] >= 0))
print(f"[Tahoe-x1] Matched {matched}/{adata.n_vars} Ensembl IDs in vocab (size={len(vocab)})")
adata_sub = adata[:, adata.var["id_in_vocab"] >= 0].copy()
gene_ids = np.array([vocab[g] for g in adata_sub.var["ensembl_id"].astype(str)], dtype=int)

cell_array = get_batch_embeddings(
    adata=adata_sub,
    model=tx_model,
    vocab=vocab,
    model_cfg=model_cfg,
    collator_cfg=coll_cfg,
    gene_ids=gene_ids,
    batch_size=16,
    num_workers=2,
    prefetch_factor=4,
    max_length=2048,
    return_gene_embeddings=False,
)
norms = np.linalg.norm(cell_array, axis=1, keepdims=True)
cell_array = np.nan_to_num(cell_array / np.maximum(norms, 1e-8), nan=0.0)
np.save(sys.argv[2], np.asarray(cell_array, dtype=np.float32))
""",
        encoding="utf-8",
    )
    cmd = [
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
        f"{mount_dir}:/work",
        "ghcr.io/tahoebio/tahoe-x1:latest",
        "python",
        "/work/_tx1_extract.py",
        f"/work/{h5ad_path.name}",
        f"/work/{out_emb_npy.name}",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout[-1200:])
    if proc.returncode != 0:
        print(f"[Tahoe-x1 Container Note] rc={proc.returncode}\n{proc.stderr[-1800:]}")
        return False
    return out_emb_npy.exists()


def run_remote_pipeline(gcs_bucket: str, work_dir: Path, n_rollouts: int = 8) -> Path:
    """Execute end-to-end Tier-2 GSE229617 ingestion, GPU inference, and leaderboard export."""
    repo_root = Path(__file__).resolve().parents[1]
    work_dir.mkdir(parents=True, exist_ok=True)
    gcs_root = gcs_bucket.rstrip("/")

    h5ad_local = work_dir / f"{DATASET_ID}.h5ad"
    h5ad_gcs = f"{gcs_root}/processed/{DATASET_ID}.h5ad"

    if not h5ad_local.exists() and _gcs_exists(h5ad_gcs):
        print(f"[AnnData Checkpoint Hit] Pulling cached harmonized {h5ad_gcs}")
        _gcs_cp(h5ad_gcs, h5ad_local)

    if h5ad_local.exists():
        adata = ad.read_h5ad(h5ad_local)
        validate_anndata(adata)
    else:
        dl_dir = work_dir / "geo_raw"
        dl_dir.mkdir(parents=True, exist_ok=True)
        tarballs: dict[str, Path] = {}
        for cond, meta in GSE229617_CONDITIONS.items():
            dest = dl_dir / f"{cond}.tar.gz"
            if not dest.exists():
                print(f"[GEO Download] Fetching {cond} -> {dest.name}")
                urllib.request.urlretrieve(meta["geo_url"], dest)
            tarballs[cond] = dest

        adata = assemble_gse229617_anndata(
            tarballs,
            gene_panels_path=repo_root / "configs" / "gene_panels.yaml",
            max_cells_per_condition=800,
        )
        adata.write_h5ad(h5ad_local, compression="gzip")
        _gcs_cp(h5ad_local, h5ad_gcs)
        ckpt_meta = {
            "dataset_id": DATASET_ID,
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "conditions": adata.obs["drug_name"].value_counts().to_dict(),
        }
        ckpt_file = work_dir / f"{DATASET_ID}.checkpoint.json"
        ckpt_file.write_text(json.dumps(ckpt_meta, indent=2), encoding="utf-8")
        _gcs_cp(ckpt_file, f"{gcs_root}/processed/{DATASET_ID}.checkpoint.json")

    # Split along unseen compound axis: hold out 'fludarabine'
    ctrl_all = adata[adata.obs["perturbation_type"] == "control"].copy()
    rng = np.random.default_rng(42)
    perm = rng.permutation(ctrl_all.n_obs)
    half = ctrl_all.n_obs // 2
    train_ctrl = ctrl_all[perm[:half]].copy()
    test_ctrl = ctrl_all[perm[half:]].copy()

    train_treated = adata[
        (adata.obs["perturbation_type"] == "small_molecule")
        & (adata.obs["drug_name"] != "fludarabine")
    ].copy()
    train_adata = ad.concat([train_ctrl, train_treated], merge="same")
    test_true = adata[adata.obs["drug_name"] == "fludarabine"].copy()

    external_preds: dict[str, np.ndarray] = {}
    model_status: dict[str, str] = {}

    # 1. CellGemma-E4B (Pseudobulk-ZeroShot & Subcluster-Mixture)
    mean_shift = GlobalMeanShiftBaseline().fit(train_adata)
    delta_art = MeanDeltaGlobalArtifact(
        decoder_name="tahoe", gene_deltas=mean_shift.to_gene_delta_dict()
    )
    pert_spec = PerturbationSpec.from_obs(test_true)
    sampling_cfg = CellGemmaSamplingConfig(n_rollouts=n_rollouts)

    mode_a = build_pseudobulk_prompt(
        test_ctrl, pert_spec, delta_art, decoder_name="tahoe", sampling_config=sampling_cfg
    )
    mode_b = build_subcluster_mixture_prompts(
        test_ctrl, pert_spec, delta_art, decoder_name="tahoe", sampling_config=sampling_cfg
    )

    prompts_json = work_dir / "cellgemma_prompts.json"
    rollouts_json = work_dir / "cellgemma_rollouts.json"
    gcs_rollouts = f"{gcs_root}/predictions/cellgemma/fludarabine_rollouts.json"
    if not rollouts_json.exists() and _gcs_exists(gcs_rollouts):
        subprocess.run(
            ["gcloud", "storage", "cp", gcs_rollouts, str(rollouts_json), "--quiet"], check=True
        )

    all_prompt_items = [
        {"subcluster_id": "MODE_A_ALL", "prompt": mode_a.prompt, "n_rollouts": n_rollouts},
        *[
            {"subcluster_id": sp_i.subcluster_id, "prompt": sp_i.prompt, "n_rollouts": n_rollouts}
            for sp_i in mode_b.subcluster_prompts
        ],
    ]
    prompts_json.write_text(json.dumps({"prompts": all_prompt_items}), encoding="utf-8")

    if run_cellgemma_isolated_subprocess(repo_root, work_dir, prompts_json, rollouts_json):
        rollout_map = json.loads(rollouts_json.read_text(encoding="utf-8"))
        _gcs_cp(rollouts_json, gcs_rollouts)
        decoder = CellGemmaExpressionDecoder(
            decoder_name="tahoe", gene_names=tuple(adata.var_names)
        )
        ctrl_dense = test_ctrl.layers["log1p_norm"].toarray()
        ctrl_mean = ctrl_dense.mean(axis=0)

        scores_a = parse_rollout_batch(rollout_map["MODE_A_ALL"], list(adata.var_names))
        decoded_a = decoder.decode(ctrl_mean, delta_art, scores_a.mean(axis=0))
        pred_a = np.repeat(decoded_a[None, :], repeats=test_ctrl.n_obs, axis=0).astype(np.float32)
        external_preds["CellGemma-Pseudobulk-ZeroShot"] = pred_a

        sub_preds: dict[str, np.ndarray] = {}
        sub_weights: dict[str, float] = {}
        for sp_item in mode_b.subcluster_prompts:
            cid = sp_item.subcluster_id
            sub_mask = (test_ctrl.obs["baseline_subcluster"].astype(str) == cid).to_numpy()
            sub_ctrl_mean = ctrl_dense[sub_mask].mean(axis=0)
            scores_c = parse_rollout_batch(rollout_map[cid], list(adata.var_names))
            roll_decoded = np.vstack(
                [decoder.decode(sub_ctrl_mean, delta_art, s_r) for s_r in scores_c]
            )
            sub_preds[cid] = roll_decoded
            sub_weights[cid] = sp_item.mixture_weight

        pred_b = aggregate_subcluster_mixture_rollouts(
            sub_preds, sub_weights, total_cells=test_ctrl.n_obs, seed=42
        )
        external_preds["CellGemma-Subcluster-Mixture"] = pred_b
        np.save(work_dir / "cellgemma_mode_a.npy", pred_a)
        np.save(work_dir / "cellgemma_mode_b.npy", pred_b)
        _gcs_cp(work_dir / "cellgemma_mode_a.npy", f"{gcs_root}/predictions/cellgemma/mode_a.npy")
        _gcs_cp(work_dir / "cellgemma_mode_b.npy", f"{gcs_root}/predictions/cellgemma/mode_b.npy")
        model_status["cellgemma_e4b"] = "succeeded"
    else:
        model_status["cellgemma_e4b"] = "skipped_or_failed"

    # 2. Tahoe-x1-3B Embeddings + Ridge & OT-CFM Transition Heads
    emb_npy = work_dir / "tahoex1_embeddings.npy"
    gcs_emb = f"{gcs_root}/embeddings/tahoex1/{DATASET_ID}_X_tahoex1.npy"
    if not emb_npy.exists() and _gcs_exists(gcs_emb):
        _gcs_cp(gcs_emb, emb_npy)
    if run_tahoex1_docker_embeddings(h5ad_local, emb_npy):
        z_all = np.load(emb_npy)
        _gcs_cp(emb_npy, f"{gcs_root}/embeddings/tahoex1/{DATASET_ID}_X_tahoex1.npy")
        obs_idx = {cid: i for i, cid in enumerate(adata.obs_names)}
        z_train_ctrl = z_all[[obs_idx[c] for c in train_ctrl.obs_names]]
        z_test_ctrl = z_all[[obs_idx[c] for c in test_ctrl.obs_names]]

        tx1_dec = TahoeX1LinearExpressionDecoder(alpha=10.0).fit(
            np.vstack([z_train_ctrl, z_all[[obs_idx[c] for c in train_treated.obs_names]]]),
            train_adata.layers["log1p_norm"].toarray(),
        )

        cond_sets = []
        for d_name in train_treated.obs["drug_name"].unique():
            d_sub = train_treated[train_treated.obs["drug_name"] == d_name]
            z_d = z_all[[obs_idx[c] for c in d_sub.obs_names]]
            cond_sets.append(
                (
                    z_train_ctrl,
                    z_d,
                    str(d_sub.obs["drug_smiles"].iloc[0]),
                    float(d_sub.obs["concentration_um"].iloc[0]),
                )
            )

        ot_head = TahoeX1ConditionalFlowMatchingHead(seed=42).fit_condition_sets(cond_sets)
        flud_smi = str(test_true.obs["drug_smiles"].iloc[0])
        flud_conc = float(test_true.obs["concentration_um"].iloc[0])
        z_pred_ot = ot_head.predict(z_test_ctrl, drug_smiles=flud_smi, concentration_um=flud_conc)
        pred_ot_expr = tx1_dec.predict(z_pred_ot)
        external_preds["Tahoe-x1-3B-OT-CFM"] = pred_ot_expr

        ridge_head = TahoeX1RidgeHead(alpha=10.0).fit_perturbation(
            np.repeat(z_train_ctrl.mean(axis=0, keepdims=True), train_treated.n_obs, axis=0),
            z_all[[obs_idx[c] for c in train_treated.obs_names]],
            drug_smiles=train_treated.obs["drug_smiles"].astype(str).tolist(),
            concentration_um=train_treated.obs["concentration_um"].to_numpy(dtype=float).tolist(),
        )
        z_pred_ridge = ridge_head.predict_perturbation(
            z_test_ctrl, drug_smiles=flud_smi, concentration_um=flud_conc
        )
        external_preds["Tahoe-x1-3B-Ridge"] = tx1_dec.predict(z_pred_ridge)
        np.save(work_dir / "tahoex1_ot_cfm.npy", pred_ot_expr)
        np.save(work_dir / "tahoex1_ridge.npy", external_preds["Tahoe-x1-3B-Ridge"])
        _gcs_cp(work_dir / "tahoex1_ot_cfm.npy", f"{gcs_root}/predictions/tahoex1/ot_cfm.npy")
        _gcs_cp(work_dir / "tahoex1_ridge.npy", f"{gcs_root}/predictions/tahoex1/ridge.npy")
        model_status["tahoe_x1_3b"] = "succeeded"
    else:
        model_status["tahoe_x1_3b"] = "skipped_or_failed"

    # 3. Evaluate Mandatory Baselines + All Succeeded Foundation Models (Pre-projected fast CIs)
    leaderboard_df = run_condition_benchmark(
        train_adata,
        test_ctrl,
        test_true,
        external_predictions=external_preds,
        n_bootstraps=100,
        seed=42,
    )
    out_parquet = work_dir / "tier2_gse229617_fludarabine_leaderboard.parquet"
    leaderboard_df.write_parquet(out_parquet)
    _gcs_cp(out_parquet, f"{gcs_root}/leaderboards/tier2_gse229617_fludarabine_leaderboard.parquet")

    wide_df = summarize_leaderboard_wide(leaderboard_df)
    summary_json = work_dir / "smoke_run_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "dataset_id": DATASET_ID,
                "held_out_test_drug": "fludarabine",
                "n_train_cells": int(train_adata.n_obs),
                "n_test_control_cells": int(test_ctrl.n_obs),
                "n_test_treated_cells": int(test_true.n_obs),
                "n_genes": int(adata.n_vars),
                "model_status": model_status,
                "wide_leaderboard": wide_df.to_dicts(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _gcs_cp(summary_json, f"{gcs_root}/leaderboards/smoke_run_summary.json")
    print(wide_df)
    return out_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="GCP L4 Tier-2 GSE229617 smoke-test worker.")
    parser.add_argument("--gcs-bucket", default="gs://persister-bench-scbasecount-505915")
    parser.add_argument("--work-dir", default="/tmp/persister_smoke")
    parser.add_argument("--n-rollouts", type=int, default=8)
    parser.add_argument(
        "--run-remote-pipeline",
        action="store_true",
        help="Execute remote pipeline (ONLY set inside ephemeral GCP GPU VM).",
    )
    args = parser.parse_args()
    if not args.run_remote_pipeline:
        raise SystemExit(
            "Refusing to download real GEO data without --run-remote-pipeline inside a cloud VM."
        )
    if os.name == "nt":
        raise SystemExit("Refusing to execute remote GPU pipeline on local Windows host.")
    run_remote_pipeline(args.gcs_bucket, Path(args.work_dir), n_rollouts=args.n_rollouts)


if __name__ == "__main__":
    main()
