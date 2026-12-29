"""Milestone 2 unit tests for configs/datasets.yaml and configs/gene_panels.yaml."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

import anndata as ad
import pytest

from persister_bench.schema import (
    SchemaValidationError,
    validate_datasets_manifest,
    validate_gene_panels_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_YAML = REPO_ROOT / "configs" / "datasets.yaml"
GENE_PANELS_YAML = REPO_ROOT / "configs" / "gene_panels.yaml"


def test_datasets_manifest_passes_audit_and_tier_quotas() -> None:
    manifest = validate_datasets_manifest(DATASETS_YAML)
    datasets = manifest["datasets"]
    tier_counts = Counter(entry["tier"] for entry in datasets)

    assert 4 <= tier_counts["tier1_dtp"] <= 6
    assert 4 <= tier_counts["tier2_tahoe_holdout"] <= 6
    assert 4 <= tier_counts["tier3_clinical_biopsy"] <= 6

    # Ensure each tier has at least two strictly unseen or held-out evaluation cohorts
    for tier in ("tier1_dtp", "tier2_tahoe_holdout", "tier3_clinical_biopsy"):
        eval_ready = [
            d
            for d in datasets
            if d["tier"] == tier
            and d["leakage_status"] in {"strict_unseen_accession", "unseen_drug_cell_combo"}
        ]
        assert len(eval_ready) >= 2, f"Expected >=2 zero-shot evaluation datasets in {tier}"

    # Verify explicitly audited contaminated/incompatible accessions stay excluded
    excluded_ids = {item["accession"] for item in manifest["excluded_contaminated_candidates"]}
    active_ids = {item["accession"] for item in datasets}
    assert {"GSE139944", "GSE169246", "GSE193258"} <= excluded_ids
    assert not (excluded_ids & active_ids)


def test_datasets_manifest_rejects_false_strict_unseen_claim() -> None:
    manifest = validate_datasets_manifest(DATASETS_YAML)
    corrupted = copy.deepcopy(manifest)
    # Attempt to relabel a pretrain-exposed dataset as strict_unseen_accession
    for entry in corrupted["datasets"]:
        if entry["leakage_status"] == "seen_calibration_only":
            entry["leakage_status"] = "strict_unseen_accession"
            break
    with pytest.raises(SchemaValidationError, match="strict_unseen_accession"):
        validate_datasets_manifest(corrupted)


def test_datasets_manifest_rejects_tier3_without_malignant_isolation() -> None:
    manifest = validate_datasets_manifest(DATASETS_YAML)
    corrupted = copy.deepcopy(manifest)
    for entry in corrupted["datasets"]:
        if entry["tier"] == "tier3_clinical_biopsy":
            entry["malignant_isolation_method"] = ""
            break
    with pytest.raises(SchemaValidationError, match="malignant_isolation_method"):
        validate_datasets_manifest(corrupted)


def test_gene_panels_manifest_valid_and_covers_fixture(mock_adata: ad.AnnData) -> None:
    panels = validate_gene_panels_manifest(GENE_PANELS_YAML)
    assert len(panels["surfaceome"]) >= 50
    assert {"ABCB1", "ABCG2", "ABCC1"} <= set(panels["abc_efflux"])
    assert {"MET", "AXL", "ERBB3", "FGFR1", "KRAS", "BRAF", "STAT3", "YAP1"} <= set(
        panels["rtk_mapk_bypass"]
    )

    # Every surfaceome and efflux/bypass gene in mock_50cells_200genes.h5ad is covered
    fixture_surf = set(mock_adata.var_names[mock_adata.var["is_surfaceome"]])
    fixture_esc = set(mock_adata.var_names[mock_adata.var["is_efflux_or_bypass"]])
    assert fixture_surf <= set(panels["surfaceome"])
    assert fixture_esc <= (set(panels["abc_efflux"]) | set(panels["rtk_mapk_bypass"]))


def test_gene_panels_rejects_lowercase_or_ensembl_ids() -> None:
    panels = validate_gene_panels_manifest(GENE_PANELS_YAML)

    bad_lower = copy.deepcopy(panels)
    bad_lower["surfaceome"].append("tacstd2")
    with pytest.raises(SchemaValidationError, match="invalid HGNC"):
        validate_gene_panels_manifest(bad_lower)

    bad_ens = copy.deepcopy(panels)
    bad_ens["abc_efflux"].append("ENSG00000085563")
    with pytest.raises(SchemaValidationError, match="invalid HGNC"):
        validate_gene_panels_manifest(bad_ens)
