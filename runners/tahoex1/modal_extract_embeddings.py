# SPDX-License-Identifier: Apache-2.0
"""Isolated Modal & container GPU runner for `tahoebio/Tahoe-x1` (3B) embeddings (Milestone 3).

Runs strictly inside `ghcr.io/tahoebio/tahoe-x1:latest` on NVIDIA Ampere (`A100-80GB`, `L40S`) or
Hopper (`H100`) GPUs with CUDA 12.1+, keeping `mosaicml-composer`, `llm-foundry`, and `flash-attn`
completely isolated from the root `persister_bench` environment.

Implements SPEC.md Section 5.4 and AGENTS.md Rules 1–4:
  1. Loads `ComposerTX.from_hf(repo_id="tahoebio/Tahoe-x1", model_size="3b")`.
  2. Verifies Tier 3 malignant biopsy purity (`adata.obs["is_malignant_confirmed"].all()`) and
     presence of explicit `leakage_status` metadata before running GPU inference.
  3. Extracts dense cell embeddings (`obsm["X_tahoex1"]`) and gene embeddings (`varm["G_tahoex1"]`)
     via `get_batch_embeddings(..., return_gene_embeddings=True)` in bounded cell chunks.
  4. Enforces `timeout=3600` (hard 1-hour cloud ceiling) and checkpoints `.npy` shards incrementally
     after every completed chunk followed immediately by `volume.commit()`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import modal
except ModuleNotFoundError:  # pragma: no cover - root local .venv without modal installed
    modal = None  # type: ignore[assignment]

TAHOEX1_DOCKER_IMAGE: str = "ghcr.io/tahoebio/tahoe-x1:latest"
MODEL_REPO_ID: str = "tahoebio/Tahoe-x1"
MODEL_SIZE_DEFAULT: str = "3b"

APP_NAME: str = "persister-bench-tahoex1-3b"
VOLUME_NAME: str = "persister-bench-data"
VOLUME_MOUNT_PATH: str = "/vol/persister_bench"
CHECKPOINT_ROOT: str = f"{VOLUME_MOUNT_PATH}/checkpoints/tahoex1"
EMBEDDING_ROOT: str = f"{VOLUME_MOUNT_PATH}/embeddings/tahoex1"

DEFAULT_GPU: str = "A100-80GB"
SUPPORTED_GPUS: tuple[str, ...] = ("A100-80GB", "H100", "L40S")
TIMEOUT_SECONDS: int = 3600

DEFAULT_CHUNK_SIZE: int = 2048
DEFAULT_BATCH_SIZE: int = 16


class _LocalModalStubApp:
    """No-op decorator shim so pure-Python helpers remain importable without `modal` installed."""

    def function(self, *_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Any]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator

    def local_entrypoint(self, *_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Any]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator


class _LocalVolumeStub:
    """Fallback volume stub for standalone Docker / SkyPilot or local unit tests."""

    def commit(self) -> None:
        return None

    def reload(self) -> None:
        return None


if modal is not None:
    app: Any = modal.App(APP_NAME)
    volume: Any = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    tahoex1_image: Any = modal.Image.from_registry(TAHOEX1_DOCKER_IMAGE).pip_install(
        "anndata>=0.10.8",
        "boto3>=1.35.0",
        "polars>=1.0.0",
    )
else:  # pragma: no cover
    app = _LocalModalStubApp()
    volume = _LocalVolumeStub()
    tahoex1_image = None


def compute_chunk_ranges(n_obs: int, chunk_size: int) -> list[tuple[int, int]]:
    """Partition `n_obs` cells into bounded `[start, end)` index slices for incremental saves."""
    if n_obs <= 0:
        raise ValueError(f"n_obs must be > 0, got {n_obs}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}.")
    return [(start, min(start + chunk_size, n_obs)) for start in range(0, n_obs, chunk_size)]


def build_chunk_checkpoint_stem(
    checkpoint_dir: Path,
    *,
    dataset_id: str,
    start_idx: int,
    end_idx: int,
) -> Path:
    """Return deterministic sanitized chunk stem in `/vol/persister_bench/checkpoints/tahoex1`."""
    safe_ds = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id)
    return checkpoint_dir / safe_ds / f"chunk_{start_idx:08d}_{end_idx:08d}"


def verify_tahoex1_obs_invariants(
    obs_columns: set[str],
    *,
    tiers: set[str],
    is_malignant_all_true: bool,
    allow_microenvironment_control: bool = False,
) -> None:
    """Enforce AGENTS.md Rule 3 leakage-tag and Tier 3 clinical malignant purity checks."""
    if "leakage_status" not in obs_columns:
        raise KeyError("Input AnnData.obs is missing mandatory 'leakage_status' column.")
    if "tier3_clinical_biopsy" in tiers and not allow_microenvironment_control:
        if "is_malignant_confirmed" not in obs_columns:
            raise KeyError(
                "Tier 3 clinical biopsy AnnData.obs is missing 'is_malignant_confirmed'."
            )
        if not is_malignant_all_true:
            raise ValueError(
                "Tier 3 clinical biopsy contains unconfirmed non-malignant cells "
                "(adata.obs['is_malignant_confirmed'].all() is False). Refuse to mix "
                "microenvironment shifts into tumor embeddings."
            )


def _resolve_tahoex1_api() -> tuple[Any, Callable[..., Any]]:
    """Import `ComposerTX` and `get_batch_embeddings` from the isolated Tahoe-x1 container."""
    try:
        from tahoe_x1.model import ComposerTX  # type: ignore[import-not-found]
        from tahoe_x1.tasks import get_batch_embeddings  # type: ignore[import-not-found]

        return ComposerTX, get_batch_embeddings
    except ModuleNotFoundError:
        from tahoex1 import ComposerTX, get_batch_embeddings  # type: ignore[import-not-found]

        return ComposerTX, get_batch_embeddings


def _unpack_cell_and_gene_embeddings(raw_out: Any) -> tuple[Any, Any]:
    """Normalize `(cell_embs, gene_embs)` returned by `get_batch_embeddings`."""
    if isinstance(raw_out, dict):
        cell_emb = raw_out.get("cell_embeddings", raw_out.get("X_tahoex1"))
        gene_emb = raw_out.get("gene_embeddings", raw_out.get("G_tahoex1"))
        if cell_emb is None or gene_emb is None:
            raise ValueError(
                f"Expected both cell and gene embeddings from get_batch_embeddings, got keys "
                f"{sorted(raw_out.keys())}."
            )
        return cell_emb, gene_emb
    if isinstance(raw_out, tuple) and len(raw_out) >= 2:
        return raw_out[0], raw_out[1]
    raise TypeError(
        f"Unexpected return type {type(raw_out).__name__} from get_batch_embeddings(..., "
        "return_gene_embeddings=True)."
    )


def _maybe_upload_to_r2(local_path: Path, remote_key: str) -> None:
    """Optionally mirror `.npy` embedding artifacts to Cloudflare R2 if credentials are present."""
    endpoint = os.environ.get("R2_ENDPOINT_URL", "").strip()
    bucket = os.environ.get("R2_BUCKET_NAME", "").strip()
    access_key = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    if not (endpoint and bucket and access_key and secret_key):
        return

    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
    )
    s3.upload_file(str(local_path), bucket, remote_key)


@app.function(
    image=tahoex1_image,
    gpu=DEFAULT_GPU,
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
)
def extract_tahoex1_embeddings_shard(
    *,
    dataset_id: str,
    input_h5ad_relpath: str,
    model_repo_id: str = MODEL_REPO_ID,
    model_size: str = MODEL_SIZE_DEFAULT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    allow_microenvironment_control: bool = False,
    volume_root: str = VOLUME_MOUNT_PATH,
) -> dict[str, Any]:
    """Extract dense `X_tahoex1` cell and `G_tahoex1` gene embeddings with per-chunk checkpoints."""
    import anndata as ad
    import numpy as np
    import polars as pl

    vol_dir = Path(volume_root)
    h5ad_path = vol_dir / input_h5ad_relpath
    if not h5ad_path.exists():
        raise FileNotFoundError(f"Input harmonized AnnData shard not found at {h5ad_path}.")

    # Inspect metadata in backed read-only mode first before materializing bounded chunks
    backed_adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
        obs_cols = set(backed_adata.obs.columns)
        tiers = (
            set(backed_adata.obs["tier"].astype(str).unique().tolist())
            if "tier" in obs_cols
            else set()
        )
        malignant_ok = (
            bool(backed_adata.obs["is_malignant_confirmed"].astype(bool).all())
            if "is_malignant_confirmed" in obs_cols
            else False
        )
        verify_tahoex1_obs_invariants(
            obs_cols,
            tiers=tiers,
            is_malignant_all_true=malignant_ok,
            allow_microenvironment_control=allow_microenvironment_control,
        )
        n_obs = int(backed_adata.n_obs)
        n_vars = int(backed_adata.n_vars)
        obs_names = [str(x) for x in backed_adata.obs_names]
        var_names = [str(x) for x in backed_adata.var_names]
        obs_meta_df = pl.from_pandas(backed_adata.obs.reset_index(names="cell_id"))
    finally:
        if getattr(backed_adata, "file", None) is not None:
            backed_adata.file.close()

    chunks = compute_chunk_ranges(n_obs, chunk_size)
    ckpt_dir = Path(volume_root) / "checkpoints" / "tahoex1"
    emb_dir = Path(volume_root) / "embeddings" / "tahoex1" / dataset_id
    emb_dir.mkdir(parents=True, exist_ok=True)

    pending_chunks: list[tuple[int, int]] = []
    for start_idx, end_idx in chunks:
        stem = build_chunk_checkpoint_stem(
            ckpt_dir,
            dataset_id=dataset_id,
            start_idx=start_idx,
            end_idx=end_idx,
        )
        if not (
            stem.with_suffix(".done.json").exists()
            and stem.with_suffix(".cell_emb.npy").exists()
            and stem.with_suffix(".gene_emb.npy").exists()
        ):
            pending_chunks.append((start_idx, end_idx))

    completed_this_run = 0
    resumed_chunks = len(chunks) - len(pending_chunks)

    if pending_chunks:
        composer_tx_cls, get_batch_embeddings_fn = _resolve_tahoex1_api()
        tx_bundle = composer_tx_cls.from_hf(
            repo_id=model_repo_id,
            model_size=model_size,
        )
        if isinstance(tx_bundle, tuple):
            model, vocab, model_cfg, collator_cfg = (
                tx_bundle[0],
                tx_bundle[1],
                tx_bundle[2] if len(tx_bundle) > 2 else None,
                tx_bundle[3] if len(tx_bundle) > 3 else None,
            )
        else:
            model = tx_bundle
            vocab = getattr(tx_bundle, "vocab", None)
            model_cfg = getattr(tx_bundle, "model_cfg", None)
            collator_cfg = getattr(tx_bundle, "collator_cfg", None)

        try:
            import torch

            inner_tx = getattr(model, "model", model)
            if hasattr(inner_tx, "to"):
                model = inner_tx.to(dtype=torch.bfloat16)
            if hasattr(model, "eval"):
                model.eval()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ModuleNotFoundError:
            model = getattr(model, "model", model)

        if model_cfg is not None:
            model_cfg["precision"] = "amp_bf16"

        for start_idx, end_idx in pending_chunks:
            t0 = time.monotonic()
            # Slice only the bounded [start_idx:end_idx] cell chunk into memory
            backed_slice = ad.read_h5ad(h5ad_path, backed="r")
            try:
                chunk_adata = backed_slice[start_idx:end_idx, :].to_memory()
            finally:
                if getattr(backed_slice, "file", None) is not None:
                    backed_slice.file.close()

            gene_ids = None
            if vocab is not None and "ensembl_id" in chunk_adata.var.columns:
                chunk_adata.var["id_in_vocab"] = [
                    vocab[g] if g in vocab else -1
                    for g in chunk_adata.var["ensembl_id"].astype(str)
                ]
                if (chunk_adata.var["id_in_vocab"] >= 0).any():
                    chunk_adata = chunk_adata[:, chunk_adata.var["id_in_vocab"] >= 0].copy()
                    gene_ids = np.array(
                        [vocab[g] for g in chunk_adata.var["ensembl_id"].astype(str)],
                        dtype=int,
                    )

            embed_kwargs: dict[str, Any] = {
                "adata": chunk_adata,
                "model": model,
                "batch_size": batch_size,
                "max_length": 2048,
                "return_gene_embeddings": True,
            }
            if gene_ids is not None:
                embed_kwargs["gene_ids"] = gene_ids
            if vocab is not None:
                embed_kwargs["vocab"] = vocab
            if model_cfg is not None:
                embed_kwargs["model_cfg"] = model_cfg
            if collator_cfg is not None:
                embed_kwargs["collator_cfg"] = collator_cfg

            raw_embeddings = get_batch_embeddings_fn(**embed_kwargs)
            cell_emb_raw, gene_emb_raw = _unpack_cell_and_gene_embeddings(raw_embeddings)
            cell_emb = np.asarray(cell_emb_raw, dtype=np.float32)
            gene_emb = np.asarray(gene_emb_raw, dtype=np.float32)
            # Collapse per-cell gene tensor to chunk mean (n_vars, d_model) if 3D
            if gene_emb.ndim == 3:
                gene_emb = gene_emb.mean(axis=0, dtype=np.float32)

            stem = build_chunk_checkpoint_stem(
                ckpt_dir,
                dataset_id=dataset_id,
                start_idx=start_idx,
                end_idx=end_idx,
            )
            stem.parent.mkdir(parents=True, exist_ok=True)

            cell_tmp = stem.with_name(f"{stem.name}.cell_emb.tmp.npy")
            cell_final = stem.with_suffix(".cell_emb.npy")
            gene_tmp = stem.with_name(f"{stem.name}.gene_emb.tmp.npy")
            gene_final = stem.with_suffix(".gene_emb.npy")
            done_final = stem.with_suffix(".done.json")

            np.save(cell_tmp, cell_emb)
            cell_tmp.replace(cell_final)
            np.save(gene_tmp, gene_emb)
            gene_tmp.replace(gene_final)

            done_final.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "dataset_id": dataset_id,
                        "start_idx": start_idx,
                        "end_idx": end_idx,
                        "cell_emb_shape": list(cell_emb.shape),
                        "gene_emb_shape": list(gene_emb.shape),
                        "timeout_seconds": TIMEOUT_SECONDS,
                        "elapsed_seconds": round(time.monotonic() - t0, 3),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # Commit immediately after every chunk so spot preemptions lose zero completed work
            volume.commit()
            _maybe_upload_to_r2(
                cell_final,
                f"checkpoints/tahoex1/{dataset_id}/{cell_final.name}",
            )
            completed_this_run += 1

    # Consolidate chunk checkpoints into full X_tahoex1 (obsm) and G_tahoex1 (varm) arrays
    cell_arrays: list[Any] = []
    gene_accum: Any = None
    total_weighted_cells = 0

    for start_idx, end_idx in chunks:
        stem = build_chunk_checkpoint_stem(
            ckpt_dir,
            dataset_id=dataset_id,
            start_idx=start_idx,
            end_idx=end_idx,
        )
        c_arr = np.load(stem.with_suffix(".cell_emb.npy"))
        g_arr = np.load(stem.with_suffix(".gene_emb.npy"))
        weight = int(end_idx - start_idx)
        cell_arrays.append(c_arr)
        if gene_accum is None:
            gene_accum = g_arr.astype(np.float64) * float(weight)
        else:
            gene_accum += g_arr.astype(np.float64) * float(weight)
        total_weighted_cells += weight

    x_tahoex1 = np.concatenate(cell_arrays, axis=0).astype(np.float32)
    g_tahoex1 = (gene_accum / float(max(total_weighted_cells, 1))).astype(np.float32)

    x_out = emb_dir / "X_tahoex1.npy"
    g_out = emb_dir / "G_tahoex1.npy"
    meta_out = emb_dir / "obs_index.parquet"
    manifest_out = emb_dir / "manifest.json"

    np.save(x_out.with_name("X_tahoex1.tmp.npy"), x_tahoex1)
    x_out.with_name("X_tahoex1.tmp.npy").replace(x_out)

    np.save(g_out.with_name("G_tahoex1.tmp.npy"), g_tahoex1)
    g_out.with_name("G_tahoex1.tmp.npy").replace(g_out)

    obs_meta_df.write_parquet(meta_out)
    manifest_payload = {
        "dataset_id": dataset_id,
        "model_repo_id": model_repo_id,
        "model_size": model_size,
        "n_obs": n_obs,
        "n_vars": n_vars,
        "X_tahoex1_shape": list(x_tahoex1.shape),
        "G_tahoex1_shape": list(g_tahoex1.shape),
        "first_5_obs_names": obs_names[:5],
        "first_5_var_names": var_names[:5],
        "total_chunks": len(chunks),
        "completed_this_run": completed_this_run,
        "resumed_from_checkpoint": resumed_chunks,
    }
    manifest_out.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    volume.commit()
    _maybe_upload_to_r2(x_out, f"embeddings/tahoex1/{dataset_id}/X_tahoex1.npy")
    _maybe_upload_to_r2(g_out, f"embeddings/tahoex1/{dataset_id}/G_tahoex1.npy")
    _maybe_upload_to_r2(meta_out, f"embeddings/tahoex1/{dataset_id}/obs_index.parquet")
    return manifest_payload


@app.local_entrypoint()
def main(
    dataset_id: str = "tier2_gse229617_reh_evercode_drug_screen",
    input_h5ad_relpath: str = "",
    model_size: str = MODEL_SIZE_DEFAULT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    gpu: str = DEFAULT_GPU,
    hf_secret_name: str = "",
    r2_secret_name: str = "",
) -> None:
    """PowerShell-friendly Modal CLI entrypoint for `tahoebio/Tahoe-x1` (3B) embeddings."""
    if gpu not in SUPPORTED_GPUS:
        raise ValueError(f"Unsupported --gpu {gpu!r}; choose one of {SUPPORTED_GPUS}.")

    resolved_h5ad = input_h5ad_relpath or f"processed/{dataset_id}/{dataset_id}.h5ad"

    attached_secrets: list[Any] = []
    if modal is not None:
        if hf_secret_name:
            attached_secrets.append(modal.Secret.from_name(hf_secret_name))
        if r2_secret_name:
            attached_secrets.append(modal.Secret.from_name(r2_secret_name))

    runner_fn = (
        extract_tahoex1_embeddings_shard.with_options(gpu=gpu, secrets=attached_secrets)
        if modal is not None and (gpu != DEFAULT_GPU or attached_secrets)
        else extract_tahoex1_embeddings_shard
    )
    call_fn = runner_fn.remote if hasattr(runner_fn, "remote") else runner_fn
    result = call_fn(
        dataset_id=dataset_id,
        input_h5ad_relpath=resolved_h5ad,
        model_size=model_size,
        chunk_size=chunk_size,
        batch_size=batch_size,
    )
    print(json.dumps(result, indent=2))


def _run_standalone_cli() -> None:
    """Direct container CLI used by `Dockerfile` and `skypilot_tahoex1.yaml`."""
    parser = argparse.ArgumentParser(
        description="Extract Tahoe-x1 3B cell & gene embeddings with incremental chunk checkpoints."
    )
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Run directly inside container without Modal RPC wrapper.",
    )
    parser.add_argument(
        "--dataset-id",
        default="tier2_gse229617_reh_evercode_drug_screen",
        help="Canonical PersisterBench dataset_id.",
    )
    parser.add_argument(
        "--input-h5ad-relpath",
        default="",
        help="Path to harmonized .h5ad relative to --volume-root.",
    )
    parser.add_argument("--model-size", default=MODEL_SIZE_DEFAULT)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--volume-root",
        default=os.environ.get("PERSISTER_VOLUME_ROOT", VOLUME_MOUNT_PATH),
    )
    args = parser.parse_args()

    resolved_h5ad = args.input_h5ad_relpath or f"processed/{args.dataset_id}/{args.dataset_id}.h5ad"
    local_fn = getattr(
        extract_tahoex1_embeddings_shard,
        "local",
        extract_tahoex1_embeddings_shard,
    )
    manifest = local_fn(
        dataset_id=args.dataset_id,
        input_h5ad_relpath=resolved_h5ad,
        model_size=args.model_size,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        volume_root=args.volume_root,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    _run_standalone_cli()
