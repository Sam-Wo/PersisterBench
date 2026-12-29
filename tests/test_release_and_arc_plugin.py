# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Apache-2.0 Hugging Face release bundler & isolated Arc STATE GCP CLI builders."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_huggingface_publisher_stages_apache2_bundle_and_blocks_noncommercial(
    tmp_path: Path,
) -> None:
    pub_mod = _load_module(
        "_test_publish_hf",
        REPO_ROOT / "scripts" / "publish_huggingface_dataset.py",
    )

    frontmatter = pub_mod.verify_dataset_card_frontmatter(REPO_ROOT / "docs" / "DATASET_CARD.md")
    assert frontmatter["license"] == "apache-2.0"

    staging_dir = tmp_path / "hf_stage"
    bundle = pub_mod.stage_lightweight_hf_bundle(REPO_ROOT, staging_dir)
    assert bundle.parquet_count >= 10
    assert (staging_dir / "README.md").exists()
    assert (staging_dir / "LICENSE").exists()
    assert (staging_dir / "release_manifest.json").exists()
    assert (staging_dir / "fixtures" / "mock_50cells_200genes.h5ad").exists()

    manifest = json.loads((staging_dir / "release_manifest.json").read_text(encoding="utf-8"))
    assert manifest["license"] == "Apache-2.0"
    assert manifest["noncommercial_arc_state_excluded"] is True

    # Non-commercial Arc STATE paths MUST be rejected by the Apache-2.0 firewall
    bad_file = tmp_path / "academic_appendix_arc_state_summary.json"
    bad_file.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Apache-2.0 License Firewall"):
        pub_mod.stage_lightweight_hf_bundle(
            REPO_ROOT, tmp_path / "hf_stage_bad", extra_paths=[bad_file]
        )

    # Non-commercial model rows inside a Parquet leaderboard MUST also be blocked
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "docs").mkdir(parents=True)
    (fake_repo / "reports" / "leaderboards").mkdir(parents=True)
    (fake_repo / "docs" / "DATASET_CARD.md").write_text(
        (REPO_ROOT / "docs" / "DATASET_CARD.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    poisoned_df = pl.DataFrame(
        {
            "dataset_id": ["ds1"],
            "tier": ["tier2_tahoe_holdout"],
            "leakage_status": ["strict_unseen_accession"],
            "model_name": ["Arc-SE-600M-Spherical-OT-CFM"],
            "metric_name": ["pearson_delta"],
            "metric_value": [0.5],
            "ci95_low": [0.4],
            "ci95_high": [0.6],
        }
    )
    poisoned_df.write_parquet(fake_repo / "reports" / "leaderboards" / "poisoned.parquet")
    with pytest.raises(ValueError, match="Apache-2.0 License Firewall blocked non-commercial"):
        pub_mod.stage_lightweight_hf_bundle(fake_repo, tmp_path / "hf_stage_poisoned")


def test_arc_state_gcp_cli_builders_and_tahoe_vocab_matcher() -> None:
    arc_gcp_mod = _load_module(
        "_test_arc_gcp_runner",
        REPO_ROOT / "runners" / "plugin_arc_state" / "gcp_run_state.py",
    )

    emb_cmd = arc_gcp_mod.build_se_transform_cli_command(
        state_bin=Path("/root/.local/bin/state"),
        model_folder=Path("/tmp/models/SE-600M"),
        checkpoint_path=Path("/tmp/models/SE-600M/se600m_epoch16.ckpt"),
        protein_embeddings_path=Path("/tmp/models/SE-600M/protein_embeddings.pt"),
        input_h5ad_path=Path("/tmp/in.h5ad"),
        output_npy_path=Path("/tmp/out_X_state.npy"),
        batch_size=32,
    )
    assert emb_cmd[1:3] == ["emb", "transform"]
    assert emb_cmd[emb_cmd.index("--output") + 1].endswith(".npy")

    with pytest.raises(ValueError, match="\\.npy"):
        arc_gcp_mod.build_se_transform_cli_command(
            state_bin=Path("/root/.local/bin/state"),
            model_folder=Path("/tmp/models/SE-600M"),
            checkpoint_path=Path("/tmp/models/SE-600M/se600m_epoch16.ckpt"),
            protein_embeddings_path=Path("/tmp/models/SE-600M/protein_embeddings.pt"),
            input_h5ad_path=Path("/tmp/in.h5ad"),
            output_npy_path=Path("/tmp/out.h5ad"),
        )

    st_cmd = arc_gcp_mod.build_st_tahoe_infer_cli_command(
        state_bin=Path("/root/.local/bin/state"),
        model_dir=Path("/tmp/models/ST-SE-Tahoe"),
        checkpoint_path=Path("/tmp/models/ST-SE-Tahoe/checkpoints/final.ckpt"),
        input_h5ad_path=Path("/tmp/in.h5ad"),
        output_path=Path("/tmp/out.h5ad"),
        max_set_len=256,
    )
    assert st_cmd[1:3] == ["tx", "infer"]
    assert "--max-set-len" in st_cmd and "256" in st_cmd

    with pytest.raises(ValueError, match="256, 512"):
        arc_gcp_mod.build_st_tahoe_infer_cli_command(
            state_bin=Path("/root/.local/bin/state"),
            model_dir=Path("/tmp/models/ST-SE-Tahoe"),
            checkpoint_path=Path("/tmp/models/ST-SE-Tahoe/checkpoints/final.ckpt"),
            input_h5ad_path=Path("/tmp/in.h5ad"),
            output_path=Path("/tmp/out.h5ad"),
            max_set_len=64,
        )

    sample_vocab = [
        "[('DMSO_TF', 0.0, 'uM')]",
        "[('Trametinib', 0.05, 'uM')]",
        "[('Trametinib', 0.5, 'uM')]",
        "[('Imatinib', 5.0, 'uM')]",
    ]
    # Closest log-concentration match for 0.1 uM Trametinib is 0.05 uM (0.301 vs 0.699)
    assert (
        arc_gcp_mod.match_drug_to_tahoe_pert_vocab("trametinib", 0.1, sample_vocab)
        == "[('Trametinib', 0.05, 'uM')]"
    )
    # Novel chemical holdouts and multi-drug combinations return None (OOV)
    assert arc_gcp_mod.match_drug_to_tahoe_pert_vocab("XRP44X", 1.0, sample_vocab) is None
    assert (
        arc_gcp_mod.match_drug_to_tahoe_pert_vocab("dabrafenib+trametinib", 1.0, sample_vocab)
        is None
    )


def test_cohort_extension_parsers_malignant_gate_and_9_shard_registry(tmp_path: Path) -> None:
    import gzip

    import scipy.sparse as sp

    m4_mod = _load_module(
        "_test_m4_ext",
        REPO_ROOT / "scripts" / "gcp_m4_multitier_sweep.py",
    )
    pub_mod = _load_module(
        "_test_pub_ext",
        REPO_ROOT / "scripts" / "publish_huggingface_dataset.py",
    )
    arc_gcp_mod = _load_module(
        "_test_arc_ext",
        REPO_ROOT / "runners" / "plugin_arc_state" / "gcp_run_state.py",
    )

    # 1. Verify all 9 cohort dataset IDs match across M4 sweep, Arc runner, and HF publisher
    assert len(m4_mod.ALL_9_COHORT_DATASET_IDS) == 9
    assert arc_gcp_mod.COHORT_DATASET_IDS == m4_mod.ALL_9_COHORT_DATASET_IDS
    expected_shards = tuple(f"{ds}.h5ad" for ds in m4_mod.ALL_9_COHORT_DATASET_IDS)
    assert tuple(pub_mod.GCS_HARMONIZED_SHARDS) == expected_shards

    # 2. Verify all new RDKit SMILES strings parse and canonicalize cleanly
    for raw_smi in (
        m4_mod.PLX4720_RAW_SMILES,
        m4_mod.PREXASERTIB_RAW_SMILES,
        m4_mod.AFATINIB_RAW_SMILES,
        m4_mod.AZD5991_RAW_SMILES,
        m4_mod.EVEROLIMUS_RAW_SMILES,
        m4_mod.GEMCITABINE_RAW_SMILES,
        m4_mod.JQ1_RAW_SMILES,
        m4_mod.TASELISIB_RAW_SMILES,
        m4_mod.CAPECITABINE_RAW_SMILES,
    ):
        canon = m4_mod.canonicalize_smiles(raw_smi)
        assert len(canon) > 10

    # 3. Verify 3-row transposed GSE324655 ClonMapper barcode CSV parser & zero clonal leakage
    transposed_csv = tmp_path / "sample_LineageBC_cellBC.csv.gz"
    with gzip.open(transposed_csv, "wt", encoding="utf-8") as fh:
        fh.write(",0,1,2\n")
        fh.write("Barcode,ACGTACGTACGTACGTACGT,TGCATGCATGCATGCATGCA,ACGTACGTACGTACGTACGT\n")
        fh.write("Cell Barcode,AAACCTGAGCTGAAAT,AAACCTGAGCTGAAAU,AAACGGGAGCTGAAAT\n")

    bc_map = m4_mod.parse_transposed_clonmapper_barcode_csv(transposed_csv)
    assert bc_map["AAACCTGAGCTGAAAT"] == "ACGTACGTACGTACGTACGT"
    assert bc_map["AAACGGGAGCTGAAAT"] == "ACGTACGTACGTACGTACGT"

    # Two distinct cells sharing the same 20-bp LineageBC MUST map to the exact same partition
    c_a, lin_a = m4_mod.assign_clonmapper_clonal_partition("AAACCTGAGCTGAAAT-1", bc_map)
    c_b, lin_b = m4_mod.assign_clonmapper_clonal_partition("AAACGGGAGCTGAAAT-1", bc_map)
    assert lin_a == lin_b == "ACGTACGTACGTACGTACGT"
    assert c_a == c_b

    # 4. Verify GSE307398 clinical CRC malignant epithelial carcinoma gate
    syms = ["EPCAM", "KRT19", "PTPRC", "COL1A1", "GAPDH"]
    # Cell 0: Pure malignant CRC epithelial (250 UMIs, EPCAM+KRT19=15, PTPRC=0, COL1A1=0) -> KEEP
    # Cell 1: T-cell / immune infiltrate (300 UMIs, PTPRC=8) -> REJECT
    # Cell 2: Cancer-associated fibroblast (260 UMIs, COL1A1=12) -> REJECT
    # Cell 3: Low-UMI debris (<200 UMIs) -> REJECT
    mat = sp.csr_matrix(
        [
            [10, 5, 0, 0, 235],
            [2, 1, 8, 0, 289],
            [0, 2, 0, 12, 246],
            [5, 5, 0, 0, 50],
        ],
        dtype="int32",
    )
    mask = m4_mod.filter_crc_malignant_epithelial_mask(mat, syms)
    assert mask.tolist() == [True, False, False, False]
