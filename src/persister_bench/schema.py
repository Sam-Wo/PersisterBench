"""Canonical AnnData and Parquet contract validation for PersisterBench (SPEC.md Section 3)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
import yaml
from rdkit import Chem, RDLogger

# Silence noisy C++ RDKit parse warnings during negative validation checks
RDLogger.DisableLog("rdApp.*")

ALLOWED_TIERS: frozenset[str] = frozenset(
    {"tier1_dtp", "tier2_tahoe_holdout", "tier3_clinical_biopsy"}
)
ALLOWED_LEAKAGE_STATUSES: frozenset[str] = frozenset(
    {"strict_unseen_accession", "unseen_drug_cell_combo", "seen_calibration_only"}
)
ALLOWED_ASSAY_CHEMISTRIES: frozenset[str] = frozenset(
    {"parse_evercode", "10x_3p_v3", "10x_5p", "smartseq2"}
)
ALLOWED_PERTURBATION_TYPES: frozenset[str] = frozenset(
    {"control", "small_molecule", "genetic", "clinical_regimen", "combination"}
)

REQUIRED_VAR_BOOL_COLUMNS: tuple[str, ...] = (
    "is_protein_coding",
    "in_cellgemma_vocab",
    "is_surfaceome",
    "is_efflux_or_bypass",
)
REQUIRED_VAR_COLUMNS: tuple[str, ...] = ("ensembl_id", *REQUIRED_VAR_BOOL_COLUMNS)

REQUIRED_OBS_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "tier",
    "leakage_status",
    "sample_id",
    "patient_or_line_id",
    "assay_chemistry",
    "is_malignant_confirmed",
    "perturbation_type",
    "drug_name",
    "drug_smiles",
    "concentration_um",
    "duration_hours",
    "baseline_subcluster",
)

REQUIRED_LEADERBOARD_COLUMNS: tuple[str, ...] = (
    "dataset_id",
    "tier",
    "leakage_status",
    "model_name",
    "metric_name",
    "metric_value",
    "ci95_low",
    "ci95_high",
)

_HGNC_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9-]*$")
_ENSEMBL_GENE_RE = re.compile(r"^ENSG\d{8,}(?:\.\d+)?$")


class SchemaValidationError(ValueError):
    """Raised when an AnnData or Parquet artifact violates the PersisterBench schema."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = list(violations)
        joined = "\n  - ".join(self.violations)
        super().__init__(
            f"PersisterBench schema validation failed "
            f"({len(self.violations)} error(s)):\n  - {joined}"
        )


def canonicalize_smiles(smiles: str) -> str:
    """Return canonical RDKit isomeric SMILES, or raise ValueError if invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES string must be non-empty.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid RDKit SMILES string: {smiles!r}")
    return str(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))


def _is_string_series(series: pd.Series) -> bool:
    """Return True if a pandas Series stores strictly non-null Python strings."""
    if series.isna().any():
        return False
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return all(isinstance(cat, str) for cat in dtype.categories)
    if pd.api.types.is_string_dtype(dtype):
        return all(isinstance(val, str) for val in series.tolist())
    return False


def assert_tier3_malignant_purity(
    adata: ad.AnnData, *, allow_microenvironment_control: bool = False
) -> None:
    """Assert Tier 3 clinical tumor cells have is_malignant_confirmed == True."""
    if allow_microenvironment_control:
        return
    if "tier" not in adata.obs.columns or "is_malignant_confirmed" not in adata.obs.columns:
        raise SchemaValidationError(
            ["adata.obs must include 'tier' and 'is_malignant_confirmed' columns."]
        )
    tier_series = adata.obs["tier"].astype(str)
    tier3_mask = tier_series == "tier3_clinical_biopsy"
    if bool(tier3_mask.any()):
        malig = adata.obs.loc[tier3_mask, "is_malignant_confirmed"]
        if malig.isna().any() or not pd.api.types.is_bool_dtype(
            adata.obs["is_malignant_confirmed"].dtype
        ):
            raise SchemaValidationError(
                ["Tier 3 cells require non-null boolean 'is_malignant_confirmed'."]
            )
        if not bool(malig.all()):
            n_bad = int((~malig.astype(bool)).sum())
            raise SchemaValidationError(
                [
                    f"Tier 3 clinical biopsy purity violation: {n_bad} cell(s) have "
                    "is_malignant_confirmed == False."
                ]
            )


def _validate_var(var: pd.DataFrame, violations: list[str]) -> None:
    if len(var) == 0:
        violations.append("adata.var must contain at least 1 gene.")
        return

    if not var.index.is_unique:
        violations.append("adata.var_names must be unique.")

    bad_symbols: list[str] = []
    ensembl_in_index: list[str] = []
    for sym in var.index:
        if not isinstance(sym, str) or not sym:
            bad_symbols.append(repr(sym))
            continue
        if _ENSEMBL_GENE_RE.match(sym):
            ensembl_in_index.append(sym)
        elif sym != sym.upper() or not _HGNC_SYMBOL_RE.match(sym):
            bad_symbols.append(sym)

    if ensembl_in_index:
        violations.append(
            "adata.var_names must be uppercase HGNC symbols, not Ensembl IDs "
            f"(e.g. {ensembl_in_index[:5]})."
        )
    if bad_symbols:
        violations.append(
            "adata.var_names contains non-uppercase or invalid HGNC symbols "
            f"(e.g. {bad_symbols[:5]})."
        )

    for col in REQUIRED_VAR_COLUMNS:
        if col not in var.columns:
            violations.append(f"adata.var is missing required column {col!r}.")

    if "ensembl_id" in var.columns:
        ens = var["ensembl_id"]
        if not _is_string_series(ens):
            violations.append("adata.var['ensembl_id'] must be a non-null string column.")
        else:
            invalid_ens = [v for v in ens.astype(str) if not _ENSEMBL_GENE_RE.match(v)]
            if invalid_ens:
                violations.append(
                    "adata.var['ensembl_id'] contains invalid Ensembl IDs "
                    f"(e.g. {invalid_ens[:5]})."
                )

    for col in REQUIRED_VAR_BOOL_COLUMNS:
        if col in var.columns:
            series = var[col]
            if series.isna().any() or not pd.api.types.is_bool_dtype(series.dtype):
                violations.append(f"adata.var[{col!r}] must be a non-null boolean column.")


def _validate_obs(
    obs: pd.DataFrame, violations: list[str], *, allow_tier3_microenvironment: bool
) -> None:
    if len(obs) == 0:
        violations.append("adata.obs must contain at least 1 cell.")
        return

    if not obs.index.is_unique:
        violations.append("adata.obs_names must be unique.")

    for col in REQUIRED_OBS_COLUMNS:
        if col not in obs.columns:
            violations.append(f"adata.obs is missing required column {col!r}.")

    str_nonempty_cols = (
        "dataset_id",
        "tier",
        "leakage_status",
        "sample_id",
        "patient_or_line_id",
        "assay_chemistry",
        "perturbation_type",
        "drug_name",
        "baseline_subcluster",
    )
    for col in str_nonempty_cols:
        if col in obs.columns:
            s = obs[col]
            if not _is_string_series(s):
                violations.append(f"adata.obs[{col!r}] must be a non-null string column.")
            elif any(not v.strip() for v in s.astype(str)):
                violations.append(f"adata.obs[{col!r}] must not contain empty strings.")

    if "drug_smiles" in obs.columns and not _is_string_series(obs["drug_smiles"]):
        violations.append("adata.obs['drug_smiles'] must be a non-null string column.")

    enum_checks: tuple[tuple[str, frozenset[str]], ...] = (
        ("tier", ALLOWED_TIERS),
        ("leakage_status", ALLOWED_LEAKAGE_STATUSES),
        ("assay_chemistry", ALLOWED_ASSAY_CHEMISTRIES),
        ("perturbation_type", ALLOWED_PERTURBATION_TYPES),
    )
    for col, allowed in enum_checks:
        if col in obs.columns and _is_string_series(obs[col]):
            observed = set(obs[col].astype(str).unique())
            invalid = sorted(observed - allowed)
            if invalid:
                violations.append(
                    f"adata.obs[{col!r}] contains invalid values {invalid}; "
                    f"allowed={sorted(allowed)}."
                )

    if "is_malignant_confirmed" in obs.columns:
        malig = obs["is_malignant_confirmed"]
        if malig.isna().any() or not pd.api.types.is_bool_dtype(malig.dtype):
            violations.append(
                "adata.obs['is_malignant_confirmed'] must be a non-null boolean column."
            )
        elif (
            not allow_tier3_microenvironment
            and "tier" in obs.columns
            and _is_string_series(obs["tier"])
        ):
            tier3_mask = obs["tier"].astype(str) == "tier3_clinical_biopsy"
            if bool(tier3_mask.any()) and not bool(malig.loc[tier3_mask].all()):
                n_bad = int((~malig.loc[tier3_mask].astype(bool)).sum())
                violations.append(
                    f"Tier 3 clinical biopsy purity violation: {n_bad} Tier 3 cell(s) have "
                    "is_malignant_confirmed == False."
                )

    for float_col in ("concentration_um", "duration_hours"):
        if float_col in obs.columns:
            s = obs[float_col]
            if s.isna().any() or not pd.api.types.is_float_dtype(s.dtype):
                violations.append(f"adata.obs[{float_col!r}] must be a non-null float column.")
            else:
                vals = s.to_numpy(dtype=np.float64)
                if not np.isfinite(vals).all():
                    violations.append(f"adata.obs[{float_col!r}] contains NaN or infinite values.")
                elif (vals < 0.0).any():
                    violations.append(f"adata.obs[{float_col!r}] must be non-negative (>= 0.0).")

    if (
        "perturbation_type" in obs.columns
        and _is_string_series(obs["perturbation_type"])
        and "concentration_um" in obs.columns
        and pd.api.types.is_float_dtype(obs["concentration_um"].dtype)
        and not obs["concentration_um"].isna().any()
    ):
        pert = obs["perturbation_type"].astype(str)
        conc = obs["concentration_um"].to_numpy(dtype=np.float64)
        ctrl_mask = (pert == "control").to_numpy()
        if ctrl_mask.any() and not np.all(conc[ctrl_mask] == 0.0):
            violations.append("adata.obs['concentration_um'] must be 0.0 for all 'control' cells.")
        sm_mask = (pert == "small_molecule").to_numpy()
        if sm_mask.any() and not np.all(conc[sm_mask] > 0.0):
            violations.append(
                "adata.obs['concentration_um'] must be strictly > 0.0 for 'small_molecule' cells."
            )

    if (
        "perturbation_type" in obs.columns
        and _is_string_series(obs["perturbation_type"])
        and "drug_smiles" in obs.columns
        and _is_string_series(obs["drug_smiles"])
    ):
        pert_list = obs["perturbation_type"].astype(str).tolist()
        smiles_list = obs["drug_smiles"].astype(str).tolist()
        validated_cache: dict[str, bool] = {}

        for p_type, smi in zip(pert_list, smiles_list, strict=True):
            if p_type == "control" and smi != "":
                violations.append("adata.obs['drug_smiles'] must be '' for 'control' cells.")
                break
            if p_type == "small_molecule" and smi == "":
                violations.append(
                    "adata.obs['drug_smiles'] must be a non-empty canonical RDKit SMILES "
                    "for 'small_molecule' cells."
                )
                break
            if smi != "":
                if smi not in validated_cache:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None:
                        validated_cache[smi] = False
                    else:
                        canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                        validated_cache[smi] = canon == smi
                if not validated_cache[smi]:
                    mol_check = Chem.MolFromSmiles(smi)
                    if mol_check is None:
                        violations.append(
                            f"adata.obs['drug_smiles'] contains invalid RDKit SMILES: {smi!r}."
                        )
                    else:
                        expected = Chem.MolToSmiles(mol_check, isomericSmiles=True, canonical=True)
                        violations.append(
                            f"adata.obs['drug_smiles'] {smi!r} is not canonical isomeric "
                            f"RDKit SMILES (expected {expected!r})."
                        )
                    break


def validate_anndata(
    adata: ad.AnnData,
    *,
    check_normalization_sum: bool = True,
    allow_tier3_microenvironment: bool = False,
) -> None:
    """Validate an in-memory AnnData object against SPEC.md Section 3.

    Raises
    ------
    SchemaValidationError
        If any matrix, layer, `.var`, or `.obs` invariant is violated.
    """
    if not isinstance(adata, ad.AnnData):
        raise SchemaValidationError([f"Expected anndata.AnnData, got {type(adata).__name__}."])

    violations: list[str] = []

    # 1. Validate adata.X: CSR matrix, int32 or float32 holding non-negative exact integers
    raw_x = adata.X
    if raw_x is None:
        violations.append("adata.X must not be None.")
    elif not isinstance(raw_x, sp.csr_matrix):
        violations.append(
            "adata.X must be a scipy.sparse.csr_matrix, got "
            f"{type(raw_x).__module__}.{type(raw_x).__name__}."
        )
    else:
        if raw_x.dtype not in (np.dtype("int32"), np.dtype("float32")):
            violations.append(
                "adata.X.dtype must be int32 or float32 holding non-negative integers, "
                f"got {raw_x.dtype}."
            )
        data = raw_x.data
        if data.size > 0:
            if not np.isfinite(data).all():
                violations.append("adata.X contains NaN or infinite values.")
            else:
                if (data < 0).any():
                    violations.append("adata.X must contain strictly non-negative counts (>= 0).")
                if np.issubdtype(raw_x.dtype, np.floating) and not np.array_equal(
                    np.floor(data), data
                ):
                    violations.append(
                        "adata.X contains non-integer float values; pre-logged or "
                        "normalized counts are forbidden in .X."
                    )

    # 2. Validate adata.layers["log1p_norm"]
    if "log1p_norm" not in adata.layers:
        violations.append("adata.layers is missing required layer 'log1p_norm'.")
    else:
        layer = adata.layers["log1p_norm"]
        if layer.shape != adata.shape:
            violations.append(
                f"adata.layers['log1p_norm'] shape {layer.shape} does not match "
                f"adata.shape {adata.shape}."
            )
        if layer.dtype != np.dtype("float32"):
            violations.append(
                f"adata.layers['log1p_norm'] dtype must be float32, got {layer.dtype}."
            )
        layer_vals = layer.data if sp.issparse(layer) else np.asarray(layer)
        if layer_vals.size > 0:
            if not np.isfinite(layer_vals).all():
                violations.append("adata.layers['log1p_norm'] contains NaN or infinite values.")
            elif (layer_vals < 0).any():
                violations.append("adata.layers['log1p_norm'] contains negative values.")
            elif float(np.max(layer_vals)) > float(np.log1p(1e4)) + 1e-2:
                violations.append(
                    "adata.layers['log1p_norm'] exceeds log1p(1e4); expected "
                    "library-size target_sum=1e4 + log1p."
                )

        if (
            check_normalization_sum
            and isinstance(raw_x, sp.csr_matrix)
            and layer.shape == adata.shape
            and layer.dtype == np.dtype("float32")
            and (layer_vals.size == 0 or np.isfinite(layer_vals).all())
        ):
            raw_row_sums = np.asarray(raw_x.sum(axis=1), dtype=np.float64).ravel()
            if sp.issparse(layer):
                layer_csr = layer.tocsr()
                expm1_csr = layer_csr.copy()
                expm1_csr.data = np.expm1(expm1_csr.data.astype(np.float64))
                norm_sums = np.asarray(expm1_csr.sum(axis=1), dtype=np.float64).ravel()
            else:
                norm_sums = np.expm1(np.asarray(layer, dtype=np.float64)).sum(axis=1)

            pos_rows = raw_row_sums > 0
            if pos_rows.any() and not np.allclose(norm_sums[pos_rows], 1e4, rtol=1e-2, atol=1.0):
                violations.append(
                    "adata.layers['log1p_norm'] expm1 row sums do not match "
                    "target_sum=1e4 library-size normalization."
                )
            zero_rows = ~pos_rows
            if zero_rows.any() and not np.allclose(norm_sums[zero_rows], 0.0, atol=1e-5):
                violations.append("adata.layers['log1p_norm'] must be 0.0 for zero-UMI rows.")

    # 3. Validate .var and .obs
    _validate_var(adata.var, violations)
    _validate_obs(adata.obs, violations, allow_tier3_microenvironment=allow_tier3_microenvironment)

    if violations:
        raise SchemaValidationError(violations)


def validate_h5ad_metadata_backed(
    path: str | Path, *, allow_tier3_microenvironment: bool = False
) -> None:
    """Validate .obs, .var, and layer presence in backed='r' mode without materializing .X[:]."""
    adata_backed = ad.read_h5ad(Path(path), backed="r")
    try:
        violations: list[str] = []
        if "log1p_norm" not in adata_backed.layers:
            violations.append("adata.layers is missing required layer 'log1p_norm'.")
        _validate_var(adata_backed.var, violations)
        _validate_obs(
            adata_backed.obs,
            violations,
            allow_tier3_microenvironment=allow_tier3_microenvironment,
        )
        if violations:
            raise SchemaValidationError(violations)
    finally:
        if adata_backed.isbacked:
            adata_backed.file.close()


def validate_leaderboard_parquet(df: pl.DataFrame) -> None:
    """Validate a standardized Polars leaderboard DataFrame (SPEC.md Section 6)."""
    violations: list[str] = []
    for col in REQUIRED_LEADERBOARD_COLUMNS:
        if col not in df.columns:
            violations.append(f"Leaderboard DataFrame missing required column {col!r}.")
    if "tier" in df.columns:
        bad_tiers = set(df["tier"].drop_nulls().to_list()) - ALLOWED_TIERS
        if bad_tiers:
            violations.append(f"Leaderboard contains invalid tier values: {sorted(bad_tiers)}.")
    if "leakage_status" in df.columns:
        bad_leak = set(df["leakage_status"].drop_nulls().to_list()) - ALLOWED_LEAKAGE_STATUSES
        if bad_leak:
            violations.append(
                f"Leaderboard contains invalid leakage_status values: {sorted(bad_leak)}."
            )
    if violations:
        raise SchemaValidationError(violations)


AUDITED_MODEL_KEYS: tuple[str, ...] = ("cellgemma_e4b", "arc_state", "tahoe_x1")
REQUIRED_GENE_PANEL_KEYS: tuple[str, ...] = (
    "surfaceome",
    "abc_efflux",
    "rtk_mapk_bypass",
    "dtp_markers",
)


def validate_datasets_manifest(manifest: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Validate `configs/datasets.yaml` accession entries and 3-model leakage audit invariants."""
    if isinstance(manifest, str | Path):
        loaded = yaml.safe_load(Path(manifest).read_text(encoding="utf-8"))
    else:
        loaded = dict(manifest)

    violations: list[str] = []
    if not isinstance(loaded, dict):
        raise SchemaValidationError(["Datasets manifest root must be a mapping."])

    manifests_meta = loaded.get("model_training_manifests")
    if not isinstance(manifests_meta, Mapping):
        violations.append("Missing 'model_training_manifests' audit summary block.")
    else:
        for mk in AUDITED_MODEL_KEYS:
            if mk not in manifests_meta:
                violations.append(f"'model_training_manifests' missing entry for {mk!r}.")

    datasets = loaded.get("datasets")
    if not isinstance(datasets, list) or len(datasets) == 0:
        violations.append("'datasets' must be a non-empty list of accession entries.")
        raise SchemaValidationError(violations)

    seen_ids: set[str] = set()
    for idx, entry in enumerate(datasets):
        if not isinstance(entry, Mapping):
            violations.append(f"datasets[{idx}] must be a mapping.")
            continue
        ds_id = entry.get("dataset_id")
        prefix = f"datasets[{ds_id or idx}]"
        if not isinstance(ds_id, str) or not ds_id.strip():
            violations.append(f"{prefix}: missing non-empty 'dataset_id'.")
        elif ds_id in seen_ids:
            violations.append(f"{prefix}: duplicate dataset_id {ds_id!r}.")
        else:
            seen_ids.add(ds_id)

        acc = entry.get("accession")
        if not isinstance(acc, str) or not acc.strip():
            violations.append(f"{prefix}: missing non-empty 'accession'.")

        tier = entry.get("tier")
        if tier not in ALLOWED_TIERS:
            violations.append(f"{prefix}: invalid tier {tier!r}; allowed={sorted(ALLOWED_TIERS)}.")

        chem = entry.get("assay_chemistry")
        if chem not in ALLOWED_ASSAY_CHEMISTRIES:
            violations.append(
                f"{prefix}: invalid assay_chemistry {chem!r}; "
                f"allowed={sorted(ALLOWED_ASSAY_CHEMISTRIES)}."
            )

        pert = entry.get("perturbation_type")
        if pert not in ALLOWED_PERTURBATION_TYPES or pert == "control":
            violations.append(
                f"{prefix}: invalid dataset perturbation_type {pert!r} (must be non-control)."
            )

        est_cells = entry.get("estimated_cells")
        if not isinstance(est_cells, int) or isinstance(est_cells, bool) or est_cells <= 0:
            violations.append(f"{prefix}: 'estimated_cells' must be a positive integer.")

        leakage = entry.get("leakage_status")
        if leakage not in ALLOWED_LEAKAGE_STATUSES:
            violations.append(
                f"{prefix}: invalid leakage_status {leakage!r}; "
                f"allowed={sorted(ALLOWED_LEAKAGE_STATUSES)}."
            )

        audit = entry.get("model_audit")
        if not isinstance(audit, Mapping):
            violations.append(f"{prefix}: missing 'model_audit' mapping.")
        else:
            for mk in AUDITED_MODEL_KEYS:
                m_val = audit.get(mk)
                if not isinstance(m_val, str) or not m_val.strip():
                    violations.append(f"{prefix}: model_audit[{mk!r}] must be a non-empty string.")
            rationale = audit.get("rationale")
            if not isinstance(rationale, str) or len(rationale.strip()) < 20:
                violations.append(
                    f"{prefix}: model_audit['rationale'] must document the audit finding."
                )
            if leakage == "strict_unseen_accession":
                non_unseen = [mk for mk in AUDITED_MODEL_KEYS if audit.get(mk) != "unseen"]
                if non_unseen:
                    violations.append(
                        f"{prefix}: leakage_status is 'strict_unseen_accession', but "
                        f"model_audit is not 'unseen' for {non_unseen}."
                    )

        if tier == "tier3_clinical_biopsy":
            iso = entry.get("malignant_isolation_method")
            if not isinstance(iso, str) or not iso.strip():
                violations.append(
                    f"{prefix}: Tier 3 clinical datasets must specify 'malignant_isolation_method'."
                )
            mal_cells = entry.get("estimated_malignant_cells")
            if not isinstance(mal_cells, int) or isinstance(mal_cells, bool) or mal_cells <= 0:
                violations.append(
                    f"{prefix}: Tier 3 clinical datasets require positive integer "
                    "'estimated_malignant_cells'."
                )
            elif isinstance(est_cells, int) and mal_cells > est_cells:
                violations.append(
                    f"{prefix}: estimated_malignant_cells ({mal_cells}) exceeds "
                    f"estimated_cells ({est_cells})."
                )

    if violations:
        raise SchemaValidationError(violations)
    return loaded


def validate_gene_panels_manifest(manifest: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Validate `configs/gene_panels.yaml` for strict uppercase HGNC compliance and uniqueness."""
    if isinstance(manifest, str | Path):
        loaded = yaml.safe_load(Path(manifest).read_text(encoding="utf-8"))
    else:
        loaded = dict(manifest)

    if not isinstance(loaded, dict):
        raise SchemaValidationError(["Gene panels manifest root must be a mapping."])

    violations: list[str] = []

    def _check_symbol_list(name: str, symbols: Any) -> list[str]:
        if not isinstance(symbols, list) or len(symbols) == 0:
            violations.append(f"Panel {name!r} must be a non-empty list of HGNC gene symbols.")
            return []
        if len(set(symbols)) != len(symbols):
            violations.append(f"Panel {name!r} contains duplicate gene symbols.")
        bad = [
            s
            for s in symbols
            if not isinstance(s, str)
            or _ENSEMBL_GENE_RE.match(s)
            or s != s.upper()
            or not _HGNC_SYMBOL_RE.match(s)
        ]
        if bad:
            violations.append(
                f"Panel {name!r} contains non-uppercase or invalid HGNC symbols: {bad[:5]}."
            )
        return [str(s) for s in symbols if isinstance(s, str)]

    panel_sets: dict[str, set[str]] = {}
    for key in REQUIRED_GENE_PANEL_KEYS:
        if key not in loaded:
            violations.append(f"Gene panels manifest missing required panel {key!r}.")
        else:
            panel_sets[key] = set(_check_symbol_list(key, loaded[key]))

    submodules = loaded.get("dtp_submodules")
    if submodules is not None:
        if not isinstance(submodules, Mapping) or len(submodules) == 0:
            violations.append("'dtp_submodules' must be a non-empty mapping when present.")
        else:
            union_sub: set[str] = set()
            for sub_name, sub_list in submodules.items():
                union_sub.update(_check_symbol_list(f"dtp_submodules.{sub_name}", sub_list))
            if "dtp_markers" in panel_sets and union_sub != panel_sets["dtp_markers"]:
                diff = sorted(union_sub ^ panel_sets["dtp_markers"])
                violations.append(
                    f"'dtp_markers' does not match union of 'dtp_submodules'; diff={diff[:10]}."
                )

    if violations:
        raise SchemaValidationError(violations)
    return loaded
