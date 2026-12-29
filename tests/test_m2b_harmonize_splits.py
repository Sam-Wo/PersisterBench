"""Milestone 2B unit tests for harmonization, deterministic split manifests, and cloud ingestion.

Runs strictly in-memory or in `tmp_path` against `fixtures/mock_50cells_200genes.h5ad`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from persister_bench.harmonize import (
    annotate_var_from_gene_panels,
    apply_tier3_malignant_gate,
    assign_matched_control_subclusters,
    compute_log1p_norm_layer,
    filter_protein_coding_hgnc,
    harmonize_anndata,
    isolate_confirmed_malignant,
    remap_hgnc_symbols,
)
from persister_bench.schema import (
    SchemaValidationError,
    assert_tier3_malignant_purity,
    validate_anndata,
    validate_datasets_manifest,
    validate_h5ad_metadata_backed,
)
from persister_bench.splits import (
    SplitSpec,
    apply_split_to_anndata,
    load_split_specs,
    validate_split_spec,
    validate_splits_against_datasets_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_YAML = REPO_ROOT / "configs" / "datasets.yaml"
GENE_PANELS_YAML = REPO_ROOT / "configs" / "gene_panels.yaml"
SPLITS_DIR = REPO_ROOT / "configs" / "splits"
CLOUD_INGEST_PATH = REPO_ROOT / "scripts" / "cloud_ingest.py"


def _load_cloud_ingest_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("cloud_ingest", CLOUD_INGEST_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["cloud_ingest"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Harmonization, Zero-Leakage Control Subclustering & Tier 3 Malignant Gate
# ---------------------------------------------------------------------------


def test_legacy_harmonize_helpers_backward_compatible(mock_adata: ad.AnnData) -> None:
    pc_only = filter_protein_coding_hgnc(mock_adata)
    assert pc_only.n_vars == 190
    assert bool(pc_only.var["is_protein_coding"].all())

    malig_only = isolate_confirmed_malignant(mock_adata)
    assert malig_only.n_obs == 48
    assert bool(malig_only.obs["is_malignant_confirmed"].all())

    remapped = remap_hgnc_symbols(mock_adata, {"EGFR": "EGFR"})
    assert remapped.n_vars == mock_adata.n_vars


def test_annotate_var_from_gene_panels_populates_and_repairs_var(mock_adata: ad.AnnData) -> None:
    stripped = mock_adata.copy()
    stripped.var = stripped.var.drop(
        columns=[
            "ensembl_id",
            "is_protein_coding",
            "in_cellgemma_vocab",
            "is_surfaceome",
            "is_efflux_or_bypass",
        ]
    )

    annotated = annotate_var_from_gene_panels(
        stripped,
        GENE_PANELS_YAML,
        protein_coding_symbols=set(
            mock_adata.var_names[mock_adata.var["is_protein_coding"]].tolist()
        ),
        cellgemma_vocab_symbols=set(
            mock_adata.var_names[mock_adata.var["in_cellgemma_vocab"]].tolist()
        ),
    )

    validate_anndata(annotated)
    assert bool(annotated.var.loc["TACSTD2", "is_surfaceome"])
    assert bool(annotated.var.loc["ABCB1", "is_efflux_or_bypass"])
    assert bool(annotated.var.loc["AXL", "is_surfaceome"])
    assert bool(annotated.var.loc["AXL", "is_efflux_or_bypass"])
    assert not bool(annotated.var.loc["MALAT1", "is_protein_coding"])
    assert not annotated.var.isna().any().any()


def test_assign_matched_control_subclusters_strict_zero_treated_to_control_leakage(
    mock_adata: ad.AnnData,
) -> None:
    """Prove mutating treated cells NEVER alters control subcluster assignments or PCA centroids."""
    clean_out = assign_matched_control_subclusters(
        mock_adata,
        n_clusters=2,
        n_pcs=16,
        random_state=42,
    )
    validate_anndata(clean_out)

    # Corrupt EVERY non-control cell's raw counts and log1p_norm expression dramatically
    mutated = mock_adata.copy()
    ctrl_mask = (mutated.obs["perturbation_type"].astype(str) == "control").to_numpy()
    treat_mask = ~ctrl_mask
    assert int(treat_mask.sum()) > 0

    x_dense = mutated.X.toarray().astype(np.int32)
    rng = np.random.default_rng(999)
    x_dense[treat_mask, :] = rng.integers(500, 25000, size=(int(treat_mask.sum()), mutated.n_vars))
    mutated.X = sp.csr_matrix(x_dense, dtype=np.int32)
    mutated.layers["log1p_norm"] = compute_log1p_norm_layer(mutated.X, target_sum=1e4)

    mutated_out = assign_matched_control_subclusters(
        mutated,
        n_clusters=2,
        n_pcs=16,
        random_state=42,
    )

    # Control cells' baseline_subcluster assignments must be 100% identical
    assert (
        clean_out.obs.loc[ctrl_mask, "baseline_subcluster"].tolist()
        == mutated_out.obs.loc[ctrl_mask, "baseline_subcluster"].tolist()
    )

    # Control PCA subcluster centroids must be bit-for-bit identical for every donor/line
    clean_centroids = clean_out.uns["control_subcluster_pca_centroids"]
    mutated_centroids = mutated_out.uns["control_subcluster_pca_centroids"]
    assert set(clean_centroids.keys()) == set(mutated_centroids.keys())
    for grp_key in clean_centroids:
        assert np.array_equal(clean_centroids[grp_key], mutated_centroids[grp_key]), grp_key


def test_assign_matched_control_subclusters_small_n_ctrl_and_missing_control_error(
    mock_adata: ad.AnnData,
) -> None:
    # Requesting n_clusters=5 when A549 has 4 controls and PT02 has 2 controls falls back cleanly
    out = assign_matched_control_subclusters(mock_adata, n_clusters=5, n_pcs=8, random_state=7)
    validate_anndata(out)
    pt02_ctrl = out.obs[
        (out.obs["patient_or_line_id"] == "PT02") & (out.obs["perturbation_type"] == "control")
    ]
    assert pt02_ctrl["baseline_subcluster"].tolist() == ["subcluster_0", "subcluster_1"]

    # Removing all control cells for a donor/line must fail rather than leaking treated cells
    no_mcf7_ctrl = mock_adata[
        ~(
            (mock_adata.obs["patient_or_line_id"] == "MCF7")
            & (mock_adata.obs["perturbation_type"] == "control")
        )
    ].copy()
    with pytest.raises(SchemaValidationError, match="0 untreated 'control' cells"):
        assign_matched_control_subclusters(no_mcf7_ctrl)


def test_apply_tier3_malignant_gate_copykat_and_aneuploidy_score(mock_adata: ad.AnnData) -> None:
    contaminated = mock_adata.copy()
    tier3_indices = contaminated.obs.index[
        contaminated.obs["tier"] == "tier3_clinical_biopsy"
    ].tolist()
    assert len(tier3_indices) == 10

    # Mark 2 Tier 3 cells (one PT01, one PT02) as diploid TME contaminants via copykat_pred
    contaminated.obs["copykat_pred"] = "aneuploid"
    contaminated.obs.loc[tier3_indices[0], "copykat_pred"] = "diploid"
    contaminated.obs.loc[tier3_indices[-1], "copykat_pred"] = "diploid"

    gated_ck = apply_tier3_malignant_gate(contaminated, copykat_col="copykat_pred")
    assert gated_ck.n_obs == 48
    assert_tier3_malignant_purity(gated_ck)
    validate_anndata(gated_ck)

    # Also test numeric aneuploidy_score_col gate
    scored = mock_adata.copy()
    scored.obs["aneuploidy_score"] = 0.18
    scored.obs.loc[tier3_indices[1], "aneuploidy_score"] = 0.01
    gated_sc = apply_tier3_malignant_gate(
        scored,
        aneuploidy_score_col="aneuploidy_score",
        min_aneuploidy_score=0.05,
    )
    assert gated_sc.n_obs == 49
    assert_tier3_malignant_purity(gated_sc)

    # Rejects clinical shard when 0 confirmed malignant Tier 3 cells survive gating
    all_diploid_t3 = mock_adata[mock_adata.obs["tier"] == "tier3_clinical_biopsy"].copy()
    all_diploid_t3.obs["copykat_pred"] = "diploid"
    with pytest.raises(SchemaValidationError, match="0 confirmed malignant"):
        apply_tier3_malignant_gate(all_diploid_t3, copykat_col="copykat_pred")


def test_harmonize_anndata_end_to_end_pipeline(mock_adata: ad.AnnData) -> None:
    raw = mock_adata.copy()
    # Convert .X to dense int64, drop log1p_norm, inject legacy lowercase alias + unmapped Ensembl,
    # strip .var panel columns, and inject an unconfirmed Tier 3 TME cell
    raw.X = raw.X.toarray().astype(np.int64)
    del raw.layers["log1p_norm"]

    var_names = list(raw.var_names)
    egfr_pos = var_names.index("EGFR")
    malat1_pos = var_names.index("MALAT1")
    var_names[egfr_pos] = "her1_legacy"
    var_names[malat1_pos] = "ENSG00000251562"
    raw.var_names = var_names
    raw.var = raw.var.drop(columns=["is_surfaceome", "is_efflux_or_bypass"])

    t3_first = raw.obs.index[raw.obs["tier"] == "tier3_clinical_biopsy"][0]
    raw.obs.loc[t3_first, "is_malignant_confirmed"] = False

    harmonized = harmonize_anndata(
        raw,
        gene_panels_path=GENE_PANELS_YAML,
        alias_to_approved={"her1_legacy": "EGFR"},
        n_subclusters=2,
        random_state=42,
    )

    validate_anndata(harmonized)
    assert isinstance(harmonized.X, sp.csr_matrix)
    assert harmonized.X.dtype == np.dtype("int32")
    assert harmonized.n_obs == 49  # 1 unconfirmed Tier 3 cell removed; Tier 2 KD cells preserved
    assert harmonized.n_vars == 199  # Unmapped ENSG00000251562 dropped; her1_legacy -> EGFR kept
    assert "EGFR" in harmonized.var_names
    assert bool(harmonized.var.loc["EGFR", "is_surfaceome"])

    # Pre-logged fractional floats in .X must be rejected rather than truncated to int32
    bad_prelogged = mock_adata.copy()
    bad_x = bad_prelogged.X.astype(np.float32).copy()
    bad_x.data[0] = np.float32(2.718)
    bad_prelogged.X = bad_x
    with pytest.raises(SchemaValidationError, match="non-integer float"):
        harmonize_anndata(bad_prelogged, gene_panels_path=GENE_PANELS_YAML)


# ---------------------------------------------------------------------------
# 2. Deterministic Split Specs, Manifest Cross-Validation & Zero-Overlap Slicing
# ---------------------------------------------------------------------------


def test_all_four_split_manifests_load_and_cross_reference_datasets_yaml() -> None:
    datasets_manifest = validate_datasets_manifest(DATASETS_YAML)
    expected_dataset_ids = {d["dataset_id"] for d in datasets_manifest["datasets"]}

    mock_specs = load_split_specs(SPLITS_DIR / "mock_split.json")
    t1_specs = load_split_specs(SPLITS_DIR / "tier1_dtp_splits.json")
    t2_specs = load_split_specs(SPLITS_DIR / "tier2_chemical_holdout_splits.json")
    t3_specs = load_split_specs(SPLITS_DIR / "tier3_clinical_biopsy_splits.json")

    assert len(mock_specs) == 1
    assert len(t1_specs) == 6
    assert len(t2_specs) == 6
    assert len(t3_specs) == 6

    prod_specs = [*t1_specs, *t2_specs, *t3_specs]
    validate_splits_against_datasets_manifest(prod_specs, datasets_manifest, allow_mock=False)
    validate_splits_against_datasets_manifest(
        [*mock_specs, *prod_specs], datasets_manifest, allow_mock=True
    )

    # Every audited dataset in configs/datasets.yaml has an explicit deterministic split spec
    assert {s.dataset_id for s in prod_specs} == expected_dataset_ids

    # Tier 1 invariant: post-2025 unseen accessions are zero-shot only; pre-2025 SRA are quarantined
    t1_by_ds = {s.dataset_id: s for s in t1_specs}
    for unseen_t1 in (
        "tier1_gse324655_melanoma_clonmapper_dtp",
        "tier1_gse302284_nsclc_osimertinib_dtp",
        "tier1_gse291678_tnbc_clonmapper_doxorubicin",
        "tier1_gse303284_nsclc_krt17_osimertinib_dtpc",
    ):
        assert t1_by_ds[unseen_t1].leakage_status == "strict_unseen_accession"
        assert t1_by_ds[unseen_t1].zero_shot_only is True
        assert t1_by_ds[unseen_t1].train_ids == ()
    for seen_t1 in (
        "tier1_gse150949_pc9_watermelon_osimertinib",
        "tier1_gse233622_melanoma_fatemap_vemurafenib",
    ):
        assert t1_by_ds[seen_t1].leakage_status == "seen_calibration_only"

    # Tier 2 invariant: official 5 held-out Tahoe-100M zero-shot cell lines
    t2_by_ds = {s.dataset_id: s for s in t2_specs}
    assert t2_by_ds["tier2_tahoe100m_zeroshot_cellline_holdout"].test_ids == (
        "C32",
        "HOP-62",
        "HepG2/C3A",
        "Hs 766T",
        "PANC-1",
    )

    # Tier 3 invariant: 3-5 calibration patients on seen_calibration_only cohorts; pure zero-shot
    # on strict_unseen_accession clinical cohorts
    t3_by_ds = {s.dataset_id: s for s in t3_specs}
    for cal_t3 in (
        "tier3_egas00001004809_bassez_biokey_breast",
        "tier3_gse246613_shiao_tnbc_serial_biopsies",
        "tier3_prjna591860_maynard_nsclc_residual_disease",
    ):
        assert t3_by_ds[cal_t3].leakage_status == "seen_calibration_only"
        assert 3 <= len(t3_by_ds[cal_t3].calibration_ids) <= 5
    for unseen_t3 in (
        "tier3_gse307398_crc_paired_clinical_biopsies",
        "tier3_scp2079_braf_crc_targeted_paired",
        "tier3_gse116237_rambow_melanoma_mrd",
    ):
        assert t3_by_ds[unseen_t3].leakage_status == "strict_unseen_accession"
        assert t3_by_ds[unseen_t3].zero_shot_only is True
        assert t3_by_ds[unseen_t3].train_ids == ()
        assert t3_by_ds[unseen_t3].calibration_ids == ()


def test_split_spec_rejects_overlapping_or_invalid_ids() -> None:
    # Overlap between train_ids and test_ids
    with pytest.raises(SchemaValidationError, match="train_ids and test_ids overlap"):
        validate_split_spec(
            SplitSpec(
                split_id="bad_overlap_1",
                dataset_id="mock_ds",
                tier="tier1_dtp",
                leakage_status="strict_unseen_accession",
                split_axis="patient_or_line_id",
                train_ids=("PC9", "A549"),
                calibration_ids=("PT01",),
                test_ids=("A549", "MCF7"),
            )
        )

    # Overlap between calibration_ids and test_ids
    with pytest.raises(SchemaValidationError, match="calibration_ids and test_ids overlap"):
        validate_split_spec(
            SplitSpec(
                split_id="bad_overlap_2",
                dataset_id="mock_ds",
                tier="tier3_clinical_biopsy",
                leakage_status="seen_calibration_only",
                split_axis="patient_or_line_id",
                train_ids=("PT01",),
                calibration_ids=("PT02",),
                test_ids=("PT02",),
            )
        )

    # Empty train_ids without zero_shot_only=True
    with pytest.raises(SchemaValidationError, match="zero_shot_only"):
        validate_split_spec(
            SplitSpec(
                split_id="bad_empty_train",
                dataset_id="mock_ds",
                tier="tier1_dtp",
                leakage_status="strict_unseen_accession",
                split_axis="patient_or_line_id",
                train_ids=(),
                test_ids=("PC9",),
                zero_shot_only=False,
            )
        )

    # Malformed drug_cell_combo identifier without '::' separator
    with pytest.raises(SchemaValidationError, match="drug_cell_combo"):
        validate_split_spec(
            SplitSpec(
                split_id="bad_combo_fmt",
                dataset_id="mock_ds",
                tier="tier2_tahoe_holdout",
                leakage_status="unseen_drug_cell_combo",
                split_axis="drug_cell_combo",
                train_ids=("trametinib_A549",),
                test_ids=("lapatinib::MCF7",),
            )
        )


def test_apply_split_to_anndata_slices_mock_adata_with_zero_overlap(
    mock_adata: ad.AnnData,
) -> None:
    mock_spec = load_split_specs(SPLITS_DIR / "mock_split.json")[0]
    slices = apply_split_to_anndata(mock_adata, mock_spec)

    train_ad = slices["train"]
    cal_ad = slices["calibration"]
    test_ad = slices["test"]

    assert train_ad.n_obs == 34  # PC9 (20) + A549 (14)
    assert cal_ad.n_obs == 6  # PT01 (6)
    assert test_ad.n_obs == 10  # MCF7 (6) + PT02 (4)
    assert train_ad.n_obs + cal_ad.n_obs + test_ad.n_obs == mock_adata.n_obs == 50

    train_names = set(train_ad.obs_names)
    cal_names = set(cal_ad.obs_names)
    test_names = set(test_ad.obs_names)
    assert not (train_names & cal_names)
    assert not (train_names & test_names)
    assert not (cal_names & test_names)

    for sub in (train_ad, cal_ad, test_ad):
        validate_anndata(sub)

    # Verify drug_cell_combo axis also produces strictly disjoint cell slices
    combo_spec = SplitSpec(
        split_id="mock_combo_split",
        dataset_id="mock_tier2_screen",
        tier="tier2_tahoe_holdout",
        leakage_status="unseen_drug_cell_combo",
        split_axis="drug_cell_combo",
        train_ids=("DMSO::A549", "trametinib::A549"),
        calibration_ids=("erlotinib::A549",),
        test_ids=("DMSO::MCF7", "lapatinib::MCF7"),
    )
    combo_slices = apply_split_to_anndata(mock_adata, combo_spec, restrict_to_dataset_id=True)
    assert combo_slices["train"].n_obs == 8
    assert combo_slices["calibration"].n_obs == 4
    assert combo_slices["test"].n_obs == 6
    assert not (set(combo_slices["train"].obs_names) & set(combo_slices["test"].obs_names))


# ---------------------------------------------------------------------------
# 3. Cloud Ingestion Dry-Run Planner & Atomic Spot-Preemption Checkpointing
# ---------------------------------------------------------------------------


def test_cloud_ingest_dry_run_and_hygiene_constants(capsys: pytest.CaptureFixture[str]) -> None:
    cloud_ingest = _load_cloud_ingest_module()
    assert cloud_ingest.TIMEOUT_SECONDS == 3600
    assert cloud_ingest.VOLUME_NAME == "persister-bench-data"

    rc = cloud_ingest.main(["--dry-run"])
    assert rc == 0
    captured = capsys.readouterr()
    plan = json.loads(captured.out)
    assert plan["timeout_seconds"] == 3600
    assert plan["volume_name"] == "persister-bench-data"
    assert plan["shard_count"] == 18
    assert plan["total_split_specs_validated"] == 19  # 1 mock + 6 Tier1 + 6 Tier2 + 6 Tier3

    # Invoking without --dry-run locally must refuse synchronous local execution
    with pytest.raises(SystemExit):
        cloud_ingest.main([])


def test_ingest_and_checkpoint_shard_atomic_write_and_spot_resume(
    mock_adata: ad.AnnData,
    tmp_path: Path,
) -> None:
    cloud_ingest = _load_cloud_ingest_module()
    out_dir = tmp_path / "processed"
    out_dir.mkdir()

    ds_id = "mock_spot_shard"
    # Simulate an interrupted spot worker leaving behind a stale .h5ad.tmp artifact
    stale_tmp = out_dir / f"{ds_id}.h5ad.tmp"
    stale_tmp.write_bytes(b"corrupted_partial_hdf5_from_preempted_worker")

    commit_calls: list[int] = []
    uploaded_uris: list[str] = []

    def _fake_commit() -> None:
        commit_calls.append(1)

    def _fake_r2_upload(local_path: Path, shard_id: str) -> str:
        uri = f"s3://persister-bench-r2/processed/{shard_id}.h5ad"
        assert local_path.exists()
        uploaded_uris.append(uri)
        return uri

    # First run cleans up stale .h5ad.tmp, harmonizes, atomically renames, commits volume & R2
    ckpt1 = cloud_ingest.ingest_and_checkpoint_shard(
        mock_adata,
        dataset_id=ds_id,
        output_dir=out_dir,
        gene_panels_path=GENE_PANELS_YAML,
        volume_commit_fn=_fake_commit,
        r2_upload_fn=_fake_r2_upload,
    )
    assert ckpt1.resumed_from_checkpoint is False
    assert ckpt1.n_obs == 50
    assert ckpt1.n_vars == 200
    assert ckpt1.r2_uri == f"s3://persister-bench-r2/processed/{ds_id}.h5ad"
    assert len(commit_calls) == 1
    assert len(uploaded_uris) == 1
    assert not stale_tmp.exists()

    final_h5ad = out_dir / f"{ds_id}.h5ad"
    ckpt_json = out_dir / f"{ds_id}.checkpoint.json"
    assert final_h5ad.exists()
    assert ckpt_json.exists()
    validate_h5ad_metadata_backed(final_h5ad)

    # Second run after simulated spot preemption resumes immediately even with raw_adata=None
    ckpt2 = cloud_ingest.ingest_and_checkpoint_shard(
        None,
        dataset_id=ds_id,
        output_dir=out_dir,
        gene_panels_path=GENE_PANELS_YAML,
        volume_commit_fn=_fake_commit,
        r2_upload_fn=_fake_r2_upload,
    )
    assert ckpt2.resumed_from_checkpoint is True
    assert ckpt2.sha256 == ckpt1.sha256
    assert len(commit_calls) == 1  # Not re-committed because shard was already complete
    assert len(uploaded_uris) == 1

    # Tampering with checkpoint SHA-256 forces safe recomputation instead of trusting bad state
    tampered = json.loads(ckpt_json.read_text(encoding="utf-8"))
    tampered["sha256"] = "0" * 64
    ckpt_json.write_text(json.dumps(tampered), encoding="utf-8")

    ckpt3 = cloud_ingest.ingest_and_checkpoint_shard(
        mock_adata,
        dataset_id=ds_id,
        output_dir=out_dir,
        gene_panels_path=GENE_PANELS_YAML,
        volume_commit_fn=_fake_commit,
        r2_upload_fn=_fake_r2_upload,
    )
    assert ckpt3.resumed_from_checkpoint is False
    assert len(commit_calls) == 2
