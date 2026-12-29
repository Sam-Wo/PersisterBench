"""Spot-resilient remote Modal cloud ingestion, harmonization, and incremental shard checkpointing.

Safely importable in the local root `.venv` without `modal` installed. Never downloads or loads
production single-cell shards on the local IDE host (AGENTS.md Rule 1 & Rule 4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anndata as ad

from persister_bench.harmonize import harmonize_anndata
from persister_bench.schema import (
    SchemaValidationError,
    validate_datasets_manifest,
    validate_gene_panels_manifest,
    validate_h5ad_metadata_backed,
)
from persister_bench.splits import (
    SplitSpec,
    load_split_specs,
    validate_splits_against_datasets_manifest,
)

try:
    import modal  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local root .venv intentionally omits modal
    modal = None

# AGENTS.md Rule 4: Explicit 1-hour cloud timeout ceiling & persistent volume checkpoint storage
TIMEOUT_SECONDS: int = 3600
VOLUME_NAME: str = "persister-bench-data"
VOLUME_MOUNT_PATH: str = "/vol/persister_bench"
DEFAULT_R2_PREFIX: str = "persister-bench/processed"

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS_YAML: Path = REPO_ROOT / "configs" / "datasets.yaml"
DEFAULT_GENE_PANELS_YAML: Path = REPO_ROOT / "configs" / "gene_panels.yaml"
DEFAULT_SPLITS_DIR: Path = REPO_ROOT / "configs" / "splits"


@dataclass(frozen=True)
class ShardCheckpoint:
    """Persistent incremental checkpoint record for a harmonized `.h5ad` shard."""

    dataset_id: str
    h5ad_path: str
    n_obs: int
    n_vars: int
    sha256: str
    completed_at_utc: str
    status: str = "completed"
    r2_uri: str | None = None
    resumed_from_checkpoint: bool = False


def _compute_file_sha256(path: Path, chunk_size: int = 65536) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def upload_shard_to_r2(local_path: Path, dataset_id: str) -> str | None:
    """Optional Cloudflare R2 / S3 upload hook via `R2_ENDPOINT_URL` and `R2_BUCKET`."""
    endpoint_url = os.environ.get("R2_ENDPOINT_URL", "").strip()
    bucket = os.environ.get("R2_BUCKET", "").strip()
    if not endpoint_url or not bucket:
        return None

    try:
        import boto3  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - remote container dependency only
        raise RuntimeError(
            "R2_ENDPOINT_URL and R2_BUCKET are set, but 'boto3' is not installed in this runner."
        ) from exc

    prefix = os.environ.get("R2_PREFIX", DEFAULT_R2_PREFIX).strip("/")
    object_key = f"{prefix}/{dataset_id}.h5ad" if prefix else f"{dataset_id}.h5ad"
    client = boto3.client("s3", endpoint_url=endpoint_url)
    client.upload_file(str(local_path), bucket, object_key)
    return f"s3://{bucket}/{object_key}"


def _try_load_valid_checkpoint(
    *,
    dataset_id: str,
    final_h5ad: Path,
    ckpt_json: Path,
) -> ShardCheckpoint | None:
    """Verify an existing shard checkpoint in backed='r' mode without materializing `.X[:]`."""
    if not final_h5ad.exists() or not ckpt_json.exists():
        return None

    try:
        payload = json.loads(ckpt_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(payload, Mapping):
        return None
    if payload.get("status") != "completed" or payload.get("dataset_id") != dataset_id:
        return None

    expected_sha = payload.get("sha256")
    if not isinstance(expected_sha, str) or _compute_file_sha256(final_h5ad) != expected_sha:
        return None

    try:
        validate_h5ad_metadata_backed(final_h5ad)
    except (OSError, SchemaValidationError):
        return None

    return ShardCheckpoint(
        dataset_id=dataset_id,
        h5ad_path=str(final_h5ad),
        n_obs=int(payload["n_obs"]),
        n_vars=int(payload["n_vars"]),
        sha256=expected_sha,
        completed_at_utc=str(payload["completed_at_utc"]),
        status="completed",
        r2_uri=payload.get("r2_uri"),
        resumed_from_checkpoint=True,
    )


def ingest_and_checkpoint_shard(
    raw_adata: ad.AnnData | None,
    *,
    dataset_id: str,
    output_dir: str | Path,
    gene_panels_path: str | Path,
    alias_to_approved: Mapping[str, str] | None = None,
    n_subclusters: int = 2,
    random_state: int = 42,
    force_recompute: bool = False,
    volume_commit_fn: Callable[[], None] | None = None,
    r2_upload_fn: Callable[[Path, str], str | None] | None = None,
) -> ShardCheckpoint:
    """Harmonize a single shard, write atomically via `.h5ad.tmp`, and commit a spot checkpoint.

    On spot-preemption restart, already-validated shards with matching SHA-256 and backed-mode
    schema compliance are skipped immediately without re-running harmonization.
    """
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset_id must be a non-empty string.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    final_h5ad = out_dir / f"{dataset_id}.h5ad"
    tmp_h5ad = out_dir / f"{dataset_id}.h5ad.tmp"
    ckpt_json = out_dir / f"{dataset_id}.checkpoint.json"
    tmp_ckpt_json = out_dir / f"{dataset_id}.checkpoint.json.tmp"

    if not force_recompute:
        existing = _try_load_valid_checkpoint(
            dataset_id=dataset_id,
            final_h5ad=final_h5ad,
            ckpt_json=ckpt_json,
        )
        if existing is not None:
            return existing

    # Clean up any incomplete temporary artifacts left behind by an interrupted spot worker
    for partial_file in (tmp_h5ad, tmp_ckpt_json):
        if partial_file.exists():
            partial_file.unlink()

    if raw_adata is None:
        raise ValueError(
            f"Shard {dataset_id!r} has no valid checkpoint at {ckpt_json} and raw_adata is None."
        )

    harmonized = harmonize_anndata(
        raw_adata,
        gene_panels_path=gene_panels_path,
        alias_to_approved=alias_to_approved,
        n_subclusters=n_subclusters,
        random_state=random_state,
    )

    harmonized.write_h5ad(tmp_h5ad, compression="gzip")
    validate_h5ad_metadata_backed(tmp_h5ad)
    os.replace(tmp_h5ad, final_h5ad)

    sha256_hex = _compute_file_sha256(final_h5ad)
    uploader = r2_upload_fn if r2_upload_fn is not None else upload_shard_to_r2
    r2_uri = uploader(final_h5ad, dataset_id)

    completed_ts = datetime.now(tz=UTC).isoformat()
    checkpoint = ShardCheckpoint(
        dataset_id=dataset_id,
        h5ad_path=str(final_h5ad),
        n_obs=int(harmonized.n_obs),
        n_vars=int(harmonized.n_vars),
        sha256=sha256_hex,
        completed_at_utc=completed_ts,
        status="completed",
        r2_uri=r2_uri,
        resumed_from_checkpoint=False,
    )

    ckpt_payload = asdict(checkpoint)
    ckpt_payload.pop("resumed_from_checkpoint", None)
    tmp_ckpt_json.write_text(json.dumps(ckpt_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_ckpt_json, ckpt_json)

    if volume_commit_fn is not None:
        volume_commit_fn()

    return checkpoint


def build_ingestion_plan(
    *,
    datasets_yaml: str | Path = DEFAULT_DATASETS_YAML,
    gene_panels_yaml: str | Path = DEFAULT_GENE_PANELS_YAML,
    splits_dir: str | Path = DEFAULT_SPLITS_DIR,
    tier_filter: str | None = None,
    dataset_filter: str | None = None,
    output_root: str = VOLUME_MOUNT_PATH,
) -> dict[str, Any]:
    """Validate all manifests/splits and assemble the deterministic remote shard checkpoint plan."""
    datasets_manifest = validate_datasets_manifest(datasets_yaml)
    gene_panels = validate_gene_panels_manifest(gene_panels_yaml)

    splits_path = Path(splits_dir)
    split_files = sorted(splits_path.glob("*.json"))
    if not split_files:
        raise SchemaValidationError([f"No split JSON manifests found in {splits_path}."])

    all_splits: list[SplitSpec] = []
    seen_split_ids: set[str] = set()
    for sf in split_files:
        specs = load_split_specs(sf)
        for sp_item in specs:
            if sp_item.split_id in seen_split_ids:
                raise SchemaValidationError(
                    [f"Duplicate split_id {sp_item.split_id!r} across split manifests."]
                )
            seen_split_ids.add(sp_item.split_id)
            all_splits.append(sp_item)

    validate_splits_against_datasets_manifest(all_splits, datasets_manifest, allow_mock=True)

    splits_by_dataset: dict[str, list[str]] = {}
    for sp_item in all_splits:
        splits_by_dataset.setdefault(sp_item.dataset_id, []).append(sp_item.split_id)

    r2_configured = bool(
        os.environ.get("R2_ENDPOINT_URL", "").strip() and os.environ.get("R2_BUCKET", "").strip()
    )
    processed_root = f"{output_root.rstrip('/')}/processed"

    shard_plans: list[dict[str, Any]] = []
    for entry in datasets_manifest["datasets"]:
        ds_id = str(entry["dataset_id"])
        ds_tier = str(entry["tier"])
        if tier_filter is not None and ds_tier != tier_filter:
            continue
        if dataset_filter is not None and ds_id != dataset_filter:
            continue

        shard_plans.append(
            {
                "dataset_id": ds_id,
                "accession": str(entry["accession"]),
                "tier": ds_tier,
                "leakage_status": str(entry["leakage_status"]),
                "assay_chemistry": str(entry["assay_chemistry"]),
                "estimated_cells": int(entry["estimated_cells"]),
                "target_h5ad_path": f"{processed_root}/{ds_id}.h5ad",
                "tmp_h5ad_path": f"{processed_root}/{ds_id}.h5ad.tmp",
                "checkpoint_json_path": f"{processed_root}/{ds_id}.checkpoint.json",
                "split_ids": splits_by_dataset.get(ds_id, []),
                "timeout_seconds": TIMEOUT_SECONDS,
            }
        )

    return {
        "app_name": "persister-bench-cloud-ingest",
        "timeout_seconds": TIMEOUT_SECONDS,
        "volume_name": VOLUME_NAME,
        "volume_mount_path": output_root,
        "r2_upload_enabled": r2_configured,
        "gene_panel_counts": {
            "surfaceome": len(gene_panels["surfaceome"]),
            "abc_efflux": len(gene_panels["abc_efflux"]),
            "rtk_mapk_bypass": len(gene_panels["rtk_mapk_bypass"]),
            "dtp_markers": len(gene_panels["dtp_markers"]),
        },
        "total_split_specs_validated": len(all_splits),
        "shard_count": len(shard_plans),
        "shards": shard_plans,
    }


# ---------------------------------------------------------------------------
# Optional Modal Remote App Definition (guarded when `modal` is absent locally)
# ---------------------------------------------------------------------------
if modal is not None:  # pragma: no cover - executed in remote Modal CLI environment
    app = modal.App("persister-bench-cloud-ingest")
    persister_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    ingest_image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "anndata>=0.10.8",
        "boto3>=1.34.0",
        "numpy>=1.26.0",
        "polars>=1.0.0",
        "pyyaml>=6.0.1",
        "rdkit>=2024.3.1",
        "scanpy>=1.10.0",
        "scikit-learn>=1.5.0",
        "scipy>=1.13.0",
    )

    @app.function(
        image=ingest_image,
        timeout=TIMEOUT_SECONDS,
        cpu=8.0,
        memory=32768,
        volumes={VOLUME_MOUNT_PATH: persister_volume},
    )
    def remote_harmonize_staged_shard(
        dataset_id: str, force_recompute: bool = False
    ) -> dict[str, Any]:
        """Harmonize a raw `.h5ad` staged on `/vol/persister_bench/raw/` with checkpointing."""
        vol_root = Path(VOLUME_MOUNT_PATH)
        raw_path = vol_root / "raw" / f"{dataset_id}.raw.h5ad"
        processed_dir = vol_root / "processed"

        if not force_recompute:
            existing = _try_load_valid_checkpoint(
                dataset_id=dataset_id,
                final_h5ad=processed_dir / f"{dataset_id}.h5ad",
                ckpt_json=processed_dir / f"{dataset_id}.checkpoint.json",
            )
            if existing is not None:
                return asdict(existing)

        if not raw_path.exists():
            raise FileNotFoundError(
                f"Expected staged raw shard at {raw_path} inside Modal volume {VOLUME_NAME!r}."
            )

        raw_adata = ad.read_h5ad(raw_path)
        ckpt = ingest_and_checkpoint_shard(
            raw_adata,
            dataset_id=dataset_id,
            output_dir=processed_dir,
            gene_panels_path=DEFAULT_GENE_PANELS_YAML,
            force_recompute=force_recompute,
            volume_commit_fn=persister_volume.commit,
        )
        return asdict(ckpt)
else:
    app = None
    persister_volume = None


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "PersisterBench remote cloud ingestion & incremental shard checkpoint planner "
            "(AGENTS.md Rule 1 & Rule 4)."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate datasets, gene panels, and split manifests and print the remote shard plan.",
    )
    parser.add_argument(
        "--datasets-yaml",
        type=Path,
        default=DEFAULT_DATASETS_YAML,
        help="Path to configs/datasets.yaml.",
    )
    parser.add_argument(
        "--gene-panels-yaml",
        type=Path,
        default=DEFAULT_GENE_PANELS_YAML,
        help="Path to configs/gene_panels.yaml.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Directory containing configs/splits/*.json.",
    )
    parser.add_argument(
        "--tier",
        type=str,
        default=None,
        help="Optional tier filter (tier1_dtp, tier2_tahoe_holdout, tier3_clinical_biopsy).",
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default=None,
        help="Optional single dataset_id filter.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting `--dry-run` validation and shard checkpoint planning."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if not args.dry_run:
        parser.error(
            "Local synchronous dataset ingestion is forbidden by AGENTS.md Rule 1. "
            "Use '--dry-run' locally or dispatch remotely via 'modal run scripts/cloud_ingest.py'."
        )

    plan = build_ingestion_plan(
        datasets_yaml=args.datasets_yaml,
        gene_panels_yaml=args.gene_panels_yaml,
        splits_dir=args.splits_dir,
        tier_filter=args.tier,
        dataset_filter=args.dataset_id,
    )
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
