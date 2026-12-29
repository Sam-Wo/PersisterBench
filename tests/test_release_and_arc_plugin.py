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
