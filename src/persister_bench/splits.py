"""Deterministic train/calibration/test split specifications and zero-leakage AnnData slicing."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad

from persister_bench.schema import (
    ALLOWED_LEAKAGE_STATUSES,
    ALLOWED_TIERS,
    SchemaValidationError,
    validate_datasets_manifest,
)

ALLOWED_SPLIT_AXES: frozenset[str] = frozenset(
    {"patient_or_line_id", "drug_name", "drug_cell_combo"}
)
DRUG_CELL_COMBO_SEP: str = "::"


@dataclass(frozen=True)
class SplitSpec:
    """Audited deterministic train/calibration/test split specification."""

    split_id: str
    dataset_id: str
    tier: str
    leakage_status: str
    split_axis: str
    train_ids: tuple[str, ...] = ()
    calibration_ids: tuple[str, ...] = ()
    test_ids: tuple[str, ...] = ()
    notes: str = ""
    zero_shot_only: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "train_ids", tuple(str(x) for x in self.train_ids))
        object.__setattr__(self, "calibration_ids", tuple(str(x) for x in self.calibration_ids))
        object.__setattr__(self, "test_ids", tuple(str(x) for x in self.test_ids))


def _check_id_tuple(
    ids: tuple[str, ...],
    field_name: str,
    split_axis: str,
    prefix: str,
    violations: list[str],
) -> None:
    if any(not isinstance(v, str) or not v.strip() for v in ids):
        violations.append(f"{prefix}: {field_name} must contain non-empty strings only.")
    if len(set(ids)) != len(ids):
        violations.append(f"{prefix}: {field_name} contains duplicate identifiers.")
    if split_axis == "drug_cell_combo":
        for tok in ids:
            if DRUG_CELL_COMBO_SEP not in tok:
                violations.append(
                    f"{prefix}: {field_name} entry {tok!r} must use "
                    f"'<drug_name>{DRUG_CELL_COMBO_SEP}<patient_or_line_id>' format "
                    "for split_axis='drug_cell_combo'."
                )
                break
            drug_part, line_part = tok.split(DRUG_CELL_COMBO_SEP, 1)
            if not drug_part.strip() or not line_part.strip():
                violations.append(
                    f"{prefix}: {field_name} entry {tok!r} has an empty drug_name or "
                    "patient_or_line_id segment."
                )
                break


def validate_split_spec(spec: SplitSpec) -> None:
    """Validate a `SplitSpec` for enum validity, non-emptiness, and pairwise ID disjointness."""
    violations: list[str] = []
    prefix = f"SplitSpec[{spec.split_id or '<unnamed>'}]"

    if not isinstance(spec.split_id, str) or not spec.split_id.strip():
        violations.append(f"{prefix}: 'split_id' must be a non-empty string.")
    if not isinstance(spec.dataset_id, str) or not spec.dataset_id.strip():
        violations.append(f"{prefix}: 'dataset_id' must be a non-empty string.")

    if spec.tier not in ALLOWED_TIERS:
        violations.append(f"{prefix}: invalid tier {spec.tier!r}; allowed={sorted(ALLOWED_TIERS)}.")
    if spec.leakage_status not in ALLOWED_LEAKAGE_STATUSES:
        violations.append(
            f"{prefix}: invalid leakage_status {spec.leakage_status!r}; "
            f"allowed={sorted(ALLOWED_LEAKAGE_STATUSES)}."
        )
    if spec.split_axis not in ALLOWED_SPLIT_AXES:
        violations.append(
            f"{prefix}: invalid split_axis {spec.split_axis!r}; "
            f"allowed={sorted(ALLOWED_SPLIT_AXES)}."
        )

    _check_id_tuple(spec.train_ids, "train_ids", spec.split_axis, prefix, violations)
    _check_id_tuple(spec.calibration_ids, "calibration_ids", spec.split_axis, prefix, violations)
    _check_id_tuple(spec.test_ids, "test_ids", spec.split_axis, prefix, violations)

    if len(spec.test_ids) == 0:
        violations.append(f"{prefix}: 'test_ids' must be non-empty.")
    if not spec.zero_shot_only and len(spec.train_ids) == 0:
        violations.append(
            f"{prefix}: 'train_ids' must be non-empty unless 'zero_shot_only' is True."
        )

    train_set = set(spec.train_ids)
    cal_set = set(spec.calibration_ids)
    test_set = set(spec.test_ids)

    overlap_train_cal = sorted(train_set & cal_set)
    if overlap_train_cal:
        violations.append(
            f"{prefix}: train_ids and calibration_ids overlap on {overlap_train_cal}."
        )
    overlap_train_test = sorted(train_set & test_set)
    if overlap_train_test:
        violations.append(f"{prefix}: train_ids and test_ids overlap on {overlap_train_test}.")
    overlap_cal_test = sorted(cal_set & test_set)
    if overlap_cal_test:
        violations.append(f"{prefix}: calibration_ids and test_ids overlap on {overlap_cal_test}.")

    if violations:
        raise SchemaValidationError(violations)


def _parse_split_dict(raw: Mapping[str, Any], source_label: str) -> SplitSpec:
    required_str_keys = ("split_id", "dataset_id", "tier", "leakage_status", "split_axis")
    missing = [k for k in required_str_keys if k not in raw]
    if missing:
        raise SchemaValidationError([f"{source_label}: missing required split key(s): {missing}."])

    train_raw = raw.get("train_ids")
    if train_raw is None and not bool(raw.get("zero_shot_only", False)):
        raise SchemaValidationError([f"{source_label}: missing required key 'train_ids'."])
    test_raw = raw.get("test_ids")
    if test_raw is None:
        raise SchemaValidationError([f"{source_label}: missing required key 'test_ids'."])
    cal_raw = raw.get("calibration_ids", [])

    for key_name, val in (
        ("train_ids", train_raw if train_raw is not None else []),
        ("calibration_ids", cal_raw),
        ("test_ids", test_raw),
    ):
        if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
            raise SchemaValidationError(
                [f"{source_label}: {key_name!r} must be a JSON list of strings."]
            )

    zero_shot_raw = raw.get("zero_shot_only", False)
    if not isinstance(zero_shot_raw, bool):
        raise SchemaValidationError([f"{source_label}: 'zero_shot_only' must be a boolean."])

    notes_raw = raw.get("notes", "")
    if not isinstance(notes_raw, str):
        raise SchemaValidationError([f"{source_label}: 'notes' must be a string."])

    spec = SplitSpec(
        split_id=str(raw["split_id"]),
        dataset_id=str(raw["dataset_id"]),
        tier=str(raw["tier"]),
        leakage_status=str(raw["leakage_status"]),
        split_axis=str(raw["split_axis"]),
        train_ids=tuple(train_raw or []),
        calibration_ids=tuple(cal_raw),
        test_ids=tuple(test_raw),
        notes=notes_raw,
        zero_shot_only=zero_shot_raw,
    )
    validate_split_spec(spec)
    return spec


def load_split_specs(path: str | Path) -> list[SplitSpec]:
    """Load and validate either a single-split JSON object or a multi-split manifest JSON."""
    file_path = Path(path)
    loaded = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise SchemaValidationError([f"{file_path}: root JSON value must be an object."])

    if "splits" in loaded:
        raw_splits = loaded["splits"]
        if not isinstance(raw_splits, list) or len(raw_splits) == 0:
            raise SchemaValidationError(
                [f"{file_path}: 'splits' must be a non-empty list of split objects."]
            )
        specs: list[SplitSpec] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_splits):
            if not isinstance(item, Mapping):
                raise SchemaValidationError([f"{file_path}: splits[{idx}] must be a JSON object."])
            spec = _parse_split_dict(item, f"{file_path}#splits[{idx}]")
            if spec.split_id in seen_ids:
                raise SchemaValidationError(
                    [f"{file_path}: duplicate split_id {spec.split_id!r} in manifest."]
                )
            seen_ids.add(spec.split_id)
            specs.append(spec)
        return specs

    return [_parse_split_dict(loaded, str(file_path))]


def validate_splits_against_datasets_manifest(
    specs: Sequence[SplitSpec],
    datasets_manifest: Mapping[str, Any] | str | Path,
    *,
    allow_mock: bool = False,
) -> None:
    """Cross-check split `dataset_id`, `tier`, and `leakage_status` with `configs/datasets.yaml`."""
    manifest = validate_datasets_manifest(datasets_manifest)
    by_id: dict[str, Mapping[str, Any]] = {
        str(entry["dataset_id"]): entry for entry in manifest["datasets"]
    }

    violations: list[str] = []
    for spec in specs:
        validate_split_spec(spec)
        if allow_mock and spec.dataset_id.startswith("mock_"):
            continue
        if spec.dataset_id not in by_id:
            violations.append(
                f"SplitSpec[{spec.split_id}] references unknown dataset_id {spec.dataset_id!r} "
                "not present in configs/datasets.yaml."
            )
            continue
        ds_entry = by_id[spec.dataset_id]
        expected_tier = str(ds_entry["tier"])
        expected_leakage = str(ds_entry["leakage_status"])
        if spec.tier != expected_tier:
            violations.append(
                f"SplitSpec[{spec.split_id}] tier {spec.tier!r} does not match "
                f"datasets.yaml tier {expected_tier!r} for {spec.dataset_id!r}."
            )
        if spec.leakage_status != expected_leakage:
            violations.append(
                f"SplitSpec[{spec.split_id}] leakage_status {spec.leakage_status!r} does not match "
                f"datasets.yaml leakage_status {expected_leakage!r} for {spec.dataset_id!r}."
            )

    if violations:
        raise SchemaValidationError(violations)


def _compute_obs_split_keys(adata: ad.AnnData, split_axis: str) -> list[str]:
    if split_axis == "patient_or_line_id":
        if "patient_or_line_id" not in adata.obs.columns:
            raise KeyError("adata.obs is missing required column 'patient_or_line_id'.")
        return adata.obs["patient_or_line_id"].astype(str).tolist()

    if split_axis == "drug_name":
        if "drug_name" not in adata.obs.columns:
            raise KeyError("adata.obs is missing required column 'drug_name'.")
        return adata.obs["drug_name"].astype(str).tolist()

    if split_axis == "drug_cell_combo":
        if "drug_name" not in adata.obs.columns or "patient_or_line_id" not in adata.obs.columns:
            raise KeyError(
                "adata.obs requires both 'drug_name' and 'patient_or_line_id' "
                "for split_axis='drug_cell_combo'."
            )
        drugs = adata.obs["drug_name"].astype(str).tolist()
        lines = adata.obs["patient_or_line_id"].astype(str).tolist()
        return [
            f"{drug}{DRUG_CELL_COMBO_SEP}{line}" for drug, line in zip(drugs, lines, strict=True)
        ]

    raise SchemaValidationError([f"Unsupported split_axis {split_axis!r}."])


def apply_split_to_anndata(
    adata: ad.AnnData,
    spec: SplitSpec,
    *,
    restrict_to_dataset_id: bool = False,
) -> dict[str, ad.AnnData]:
    """Slice `adata` into pairwise-disjoint `{'train', 'calibration', 'test'}` AnnData copies."""
    validate_split_spec(spec)
    if not adata.obs_names.is_unique:
        raise SchemaValidationError(["adata.obs_names must be unique before applying a SplitSpec."])

    working = adata
    if restrict_to_dataset_id:
        if "dataset_id" not in adata.obs.columns:
            raise KeyError("adata.obs is missing required column 'dataset_id'.")
        ds_mask = (adata.obs["dataset_id"].astype(str) == spec.dataset_id).to_numpy()
        working = adata[ds_mask]

    keys = _compute_obs_split_keys(working, spec.split_axis)
    train_set = set(spec.train_ids)
    cal_set = set(spec.calibration_ids)
    test_set = set(spec.test_ids)

    train_mask = [k in train_set for k in keys]
    cal_mask = [k in cal_set for k in keys]
    test_mask = [k in test_set for k in keys]

    slices = {
        "train": working[train_mask, :].copy(),
        "calibration": working[cal_mask, :].copy(),
        "test": working[test_mask, :].copy(),
    }

    train_obs = set(slices["train"].obs_names)
    cal_obs = set(slices["calibration"].obs_names)
    test_obs = set(slices["test"].obs_names)
    if (train_obs & cal_obs) or (train_obs & test_obs) or (cal_obs & test_obs):
        raise SchemaValidationError(
            [f"SplitSpec[{spec.split_id}] produced overlapping obs_names across split slices."]
        )

    return slices
