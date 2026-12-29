"""Unit tests for canonical AnnData & Parquet schema validation (SPEC.md Section 3)."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from persister_bench.schema import (
    SchemaValidationError,
    assert_tier3_malignant_purity,
    validate_anndata,
    validate_h5ad_metadata_backed,
    validate_leaderboard_parquet,
)


def test_fixture_passes_canonical_schema(mock_adata: ad.AnnData, fixture_path: Path) -> None:
    assert mock_adata.shape == (50, 200)
    validate_anndata(mock_adata)
    validate_h5ad_metadata_backed(fixture_path)


def test_float32_integer_csr_counts_accepted(mock_adata: ad.AnnData) -> None:
    mock_adata.X = mock_adata.X.astype(np.float32)
    validate_anndata(mock_adata)


def test_rejects_dense_x_matrix(mock_adata: ad.AnnData) -> None:
    mock_adata.X = mock_adata.X.toarray()
    with pytest.raises(SchemaValidationError, match="csr_matrix"):
        validate_anndata(mock_adata)


def test_rejects_csc_x_matrix(mock_adata: ad.AnnData) -> None:
    mock_adata.X = mock_adata.X.tocsc()
    with pytest.raises(SchemaValidationError, match="csr_matrix"):
        validate_anndata(mock_adata)


def test_rejects_int64_x_dtype(mock_adata: ad.AnnData) -> None:
    mock_adata.X = mock_adata.X.astype(np.int64)
    with pytest.raises(SchemaValidationError, match="int32 or float32"):
        validate_anndata(mock_adata)


def test_rejects_negative_counts_in_x(mock_adata: ad.AnnData) -> None:
    x_bad = mock_adata.X.copy()
    x_bad.data[0] = -3
    mock_adata.X = x_bad
    with pytest.raises(SchemaValidationError, match="non-negative"):
        validate_anndata(mock_adata)


def test_rejects_prelogged_fractional_floats_in_x(mock_adata: ad.AnnData) -> None:
    x_bad = mock_adata.X.astype(np.float32).copy()
    x_bad.data[0] = np.float32(1.425)
    mock_adata.X = x_bad
    with pytest.raises(SchemaValidationError, match="non-integer float"):
        validate_anndata(mock_adata)


def test_rejects_missing_or_corrupted_log1p_norm_layer(mock_adata: ad.AnnData) -> None:
    adata_no_layer = mock_adata.copy()
    del adata_no_layer.layers["log1p_norm"]
    with pytest.raises(SchemaValidationError, match="log1p_norm"):
        validate_anndata(adata_no_layer)

    adata_f64 = mock_adata.copy()
    adata_f64.layers["log1p_norm"] = adata_f64.layers["log1p_norm"].astype(np.float64)
    with pytest.raises(SchemaValidationError, match="float32"):
        validate_anndata(adata_f64)

    adata_bad_norm = mock_adata.copy()
    corrupted = sp.csr_matrix(adata_bad_norm.layers["log1p_norm"]).copy()
    corrupted.data *= np.float32(0.5)
    adata_bad_norm.layers["log1p_norm"] = corrupted
    with pytest.raises(SchemaValidationError, match="target_sum=1e4"):
        validate_anndata(adata_bad_norm)


def test_rejects_lowercase_or_ensembl_var_names(mock_adata: ad.AnnData) -> None:
    lower_adata = mock_adata.copy()
    names = list(lower_adata.var_names)
    names[0] = "egfr"
    lower_adata.var_names = names
    with pytest.raises(SchemaValidationError, match="uppercase"):
        validate_anndata(lower_adata)

    ens_adata = mock_adata.copy()
    names = list(ens_adata.var_names)
    names[0] = "ENSG00000146648"
    ens_adata.var_names = names
    with pytest.raises(SchemaValidationError, match="Ensembl IDs"):
        validate_anndata(ens_adata)


def test_rejects_missing_var_or_obs_columns(mock_adata: ad.AnnData) -> None:
    bad_var = mock_adata.copy()
    bad_var.var = bad_var.var.drop(columns=["is_surfaceome"])
    with pytest.raises(SchemaValidationError, match="is_surfaceome"):
        validate_anndata(bad_var)

    bad_obs = mock_adata.copy()
    bad_obs.obs = bad_obs.obs.drop(columns=["leakage_status"])
    with pytest.raises(SchemaValidationError, match="leakage_status"):
        validate_anndata(bad_obs)


def test_rejects_invalid_enum_tags_and_leakage_status(mock_adata: ad.AnnData) -> None:
    bad_leak = mock_adata.copy()
    bad_leak.obs["leakage_status"] = "unverified_split"
    with pytest.raises(SchemaValidationError, match="leakage_status"):
        validate_anndata(bad_leak)

    bad_tier = mock_adata.copy()
    bad_tier.obs["tier"] = "tier4_unknown"
    with pytest.raises(SchemaValidationError, match="tier"):
        validate_anndata(bad_tier)


def test_enforces_tier3_malignant_confirmed_purity(mock_adata: ad.AnnData) -> None:
    tier3_idx = mock_adata.obs.index[mock_adata.obs["tier"] == "tier3_clinical_biopsy"][0]
    mock_adata.obs.loc[tier3_idx, "is_malignant_confirmed"] = False
    with pytest.raises(SchemaValidationError, match="Tier 3 clinical biopsy purity violation"):
        validate_anndata(mock_adata)
    with pytest.raises(SchemaValidationError, match="Tier 3 clinical biopsy purity violation"):
        assert_tier3_malignant_purity(mock_adata)
    # Explicit microenvironment control override permits inspection when requested
    validate_anndata(mock_adata, allow_tier3_microenvironment=True)


def test_rejects_invalid_smiles_and_control_concentration(mock_adata: ad.AnnData) -> None:
    bad_smi = mock_adata.copy()
    bad_smi.obs["drug_smiles"] = bad_smi.obs["drug_smiles"].astype(str)
    sm_idx = bad_smi.obs.index[bad_smi.obs["perturbation_type"] == "small_molecule"][0]
    bad_smi.obs.loc[sm_idx, "drug_smiles"] = "NOT_A_VALID_SMILES(((("
    with pytest.raises(SchemaValidationError, match="invalid RDKit SMILES"):
        validate_anndata(bad_smi)

    non_canon_smi = mock_adata.copy()
    non_canon_smi.obs["drug_smiles"] = non_canon_smi.obs["drug_smiles"].astype(str)
    non_canon_smi.obs.loc[sm_idx, "drug_smiles"] = "C(O)C"
    with pytest.raises(SchemaValidationError, match="not canonical isomeric RDKit SMILES"):
        validate_anndata(non_canon_smi)

    bad_ctrl = mock_adata.copy()
    ctrl_idx = bad_ctrl.obs.index[bad_ctrl.obs["perturbation_type"] == "control"][0]
    bad_ctrl.obs.loc[ctrl_idx, "concentration_um"] = 1.0
    with pytest.raises(SchemaValidationError, match="0.0 for all 'control'"):
        validate_anndata(bad_ctrl)


def test_validate_leaderboard_parquet() -> None:
    good = pl.DataFrame(
        {
            "dataset_id": ["mock_tier1_pc9_dtp"],
            "tier": ["tier1_dtp"],
            "leakage_status": ["strict_unseen_accession"],
            "model_name": ["Identity"],
            "metric_name": ["rbf_mmd"],
            "metric_value": [0.12],
            "ci95_low": [0.09],
            "ci95_high": [0.15],
        }
    )
    validate_leaderboard_parquet(good)

    bad = good.drop("leakage_status")
    with pytest.raises(SchemaValidationError, match="leakage_status"):
        validate_leaderboard_parquet(bad)
