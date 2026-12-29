"""Unit tests for GCP Tier-2 GSE229617 archive assembler and SMILES metadata."""

from __future__ import annotations

import importlib.util
import tarfile
from pathlib import Path
from types import ModuleType

import anndata as ad
import scipy.io

from persister_bench.schema import canonicalize_smiles, validate_anndata

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_worker_module() -> ModuleType:
    worker_path = REPO_ROOT / "scripts" / "gcp_tier2_smoke_worker.py"
    spec = importlib.util.spec_from_file_location("gcp_tier2_smoke_worker", worker_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gse229617_smiles_all_valid_rdkit() -> None:
    mod = _load_worker_module()
    for cond, meta in mod.GSE229617_CONDITIONS.items():
        if meta["perturbation_type"] == "control":
            assert meta["raw_smiles"] == ""
            assert meta["concentration_um"] == 0.0
        else:
            canon = canonicalize_smiles(meta["raw_smiles"])
            assert len(canon) > 5, cond
            assert meta["concentration_um"] > 0.0


def test_assemble_gse229617_anndata_from_mock_mtx_tarballs(
    mock_adata: ad.AnnData, tmp_path: Path
) -> None:
    mod = _load_worker_module()
    gene_panels_path = REPO_ROOT / "configs" / "gene_panels.yaml"
    tarballs: dict[str, Path] = {}

    for idx, cond_key in enumerate(("Control", "Fludarabine", "Imatinib")):
        sub = mock_adata[idx * 8 : (idx + 1) * 8, :].copy()
        stage_dir = tmp_path / f"stage_{cond_key}"
        stage_dir.mkdir(parents=True, exist_ok=True)

        scipy.io.mmwrite(str(stage_dir / "matrix.mtx"), sub.X.T.tocoo())
        features_lines = [
            f"{sub.var['ensembl_id'].iloc[g]}\t{sym}\tGene Expression"
            for g, sym in enumerate(sub.var_names)
        ]
        (stage_dir / "features.tsv").write_text("\n".join(features_lines) + "\n", encoding="utf-8")
        (stage_dir / "barcodes.tsv").write_text(
            "\n".join(sub.obs_names.tolist()) + "\n", encoding="utf-8"
        )

        tar_out = tmp_path / f"{cond_key}.tar.gz"
        with tarfile.open(tar_out, "w:gz") as tf:
            for fname in ("matrix.mtx", "features.tsv", "barcodes.tsv"):
                tf.add(stage_dir / fname, arcname=f"{cond_key}/{fname}")
        tarballs[cond_key] = tar_out

    assembled = mod.assemble_gse229617_anndata(
        tarballs, gene_panels_path=gene_panels_path, max_cells_per_condition=50
    )
    assert assembled.shape == (24, 200)
    validate_anndata(assembled)
    assert set(assembled.obs["drug_name"].unique()) == {"DMSO", "fludarabine", "imatinib"}
