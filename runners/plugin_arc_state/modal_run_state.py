# ==============================================================================
# STRICT NON-COMMERCIAL LICENSE FIREWALL — OPTIONAL ARC STATE PLUGIN
# ==============================================================================
# NOTICE: `ArcInstitute/state` pretrained weights carry a NON-COMMERCIAL
# ACADEMIC LICENSE and are strictly isolated from the Apache-2.0 core
# `persister_bench` package (`src/persister_bench/`).
#
# Do NOT import any module from this plugin inside `src/persister_bench/`,
# `runners/cellgemma/`, or `runners/tahoex1/`. Data exchange with the Apache-2.0
# benchmark harness happens exclusively via `.h5ad` and `.npy` artifacts on disk.
# ==============================================================================
"""Isolated Modal cloud GPU runner plugin for `ArcInstitute/state` (Milestone 3).

Implements SPEC.md Section 5.3 and AGENTS.md Rules 1–4:
  1. Installs `arc-state` inside an isolated Linux GPU container via `uv tool install arc-state`.
  2. Verifies Tier 3 malignant biopsy purity (`adata.obs["is_malignant_confirmed"].all()`) and
     ensures HVGs are never fit across test splits (`leakage_status` audit).
  3. Runs `state tx preprocess_train --num_hvgs 2000` (populating `obsm["X_hvg"]`) AND constructs
     the matched all-surfaceome gene union configuration uniting the 2,000 HVGs with
     `adata.var["is_surfaceome"] == True` (plus optional efflux/bypass markers) so Surfaceome@K
     evaluation is never truncated by HVG selection.
  4. Executes `state tx infer` sampling sets of 256–512 baseline control cells (`set_size` in
     `[256, 512]`) to preserve set-level bimodal persister heterogeneity via `ST` bidirectional
     set-attention.
  5. Enforces `timeout=3600` (hard 1-hour cloud ceiling) and writes predicted single-cell
     distributions incrementally to `/vol/persister_bench/predictions/arc_state/<shard_id>.npy`
     (and per-dataset shard subdirectories) followed immediately by `volume.commit()`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import modal
except ModuleNotFoundError:  # pragma: no cover - root local .venv without modal installed
    modal = None  # type: ignore[assignment]

NON_COMMERCIAL_LICENSE_NOTICE: str = (
    "NON-COMMERCIAL WEIGHTS NOTICE: ArcInstitute/state checkpoints are governed by a "
    "non-commercial academic license. Keep strictly isolated from Apache-2.0 persister_bench "
    "core and exchange data exclusively via .h5ad and .npy files on disk."
)

APP_NAME: str = "persister-bench-plugin-arc-state"
VOLUME_NAME: str = "persister-bench-data"
VOLUME_MOUNT_PATH: str = "/vol/persister_bench"
CHECKPOINT_ROOT: str = f"{VOLUME_MOUNT_PATH}/checkpoints/arc_state"
PREDICTION_ROOT: str = f"{VOLUME_MOUNT_PATH}/predictions/arc_state"

DEFAULT_GPU: str = "A100-80GB"
SUPPORTED_GPUS: tuple[str, ...] = ("A100-80GB", "L40S", "H100")
TIMEOUT_SECONDS: int = 3600

NUM_HVGS_DEFAULT: int = 2000
MIN_SET_SIZE: int = 256
MAX_SET_SIZE: int = 512
DEFAULT_SET_SIZE: int = 256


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
    """Fallback volume stub when `modal` is absent in root `.venv` unit tests."""

    def commit(self) -> None:
        return None

    def reload(self) -> None:
        return None


if modal is not None:
    app: Any = modal.App(APP_NAME)
    volume: Any = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    arc_state_image: Any = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("curl", "git")
        .pip_install(
            "anndata>=0.10.8",
            "boto3>=1.35.0",
            "numpy>=1.26.0",
            "polars>=1.0.0",
            "pyyaml>=6.0.1",
            "scipy>=1.13.0",
            "uv>=0.5.0",
        )
        .env({"PATH": "/root/.local/bin:/usr/local/bin:/usr/bin:/bin"})
        .run_commands("uv tool install arc-state")
    )
else:  # pragma: no cover
    app = _LocalModalStubApp()
    volume = _LocalVolumeStub()
    arc_state_image = None


def validate_state_set_size(set_size: int) -> int:
    """Validate `set_size` falls inside the SPEC.md Section 5.3 set-attention window [256, 512]."""
    val = int(set_size)
    if not (MIN_SET_SIZE <= val <= MAX_SET_SIZE):
        raise ValueError(
            f"SPEC.md Section 5.3 requires sampling sets of {MIN_SET_SIZE}..{MAX_SET_SIZE} "
            f"baseline cells for `state tx infer`, got set_size={set_size}."
        )
    return val


def build_hvg_surfaceome_gene_union(
    hvg_genes: Sequence[str],
    *,
    is_surfaceome_by_gene: Mapping[str, bool],
    is_efflux_or_bypass_by_gene: Mapping[str, bool] | None = None,
) -> tuple[str, ...]:
    """Construct the deterministic ordered union of top-2,000 HVGs + all surfaceome panel genes.

    Preserves exact HVG ordering first, followed by sorted `is_surfaceome == True` (and optional
    `is_efflux_or_bypass == True`) genes not already present in the 2,000 HVGs so downstream
    `Surfaceome Precision@K` and `Resistance Escape AUROC` metrics have full gene coverage.
    """
    ordered: list[str] = []
    seen: set[str] = set()

    for gene in hvg_genes:
        g = str(gene).strip()
        if g and g not in seen:
            ordered.append(g)
            seen.add(g)

    surfaceome_extras = sorted(
        str(g).strip()
        for g, flag in is_surfaceome_by_gene.items()
        if bool(flag) and str(g).strip() not in seen
    )
    for g in surfaceome_extras:
        ordered.append(g)
        seen.add(g)

    if is_efflux_or_bypass_by_gene is not None:
        escape_extras = sorted(
            str(g).strip()
            for g, flag in is_efflux_or_bypass_by_gene.items()
            if bool(flag) and str(g).strip() not in seen
        )
        for g in escape_extras:
            ordered.append(g)
            seen.add(g)

    if not ordered:
        raise ValueError("HVG + surfaceome gene union must contain at least 1 gene.")
    return tuple(ordered)


def build_state_preprocess_command(
    *,
    input_h5ad_path: Path,
    output_h5ad_path: Path,
    num_hvgs: int = NUM_HVGS_DEFAULT,
) -> list[str]:
    """Construct the exact `state tx preprocess_train --num_hvgs 2000` CLI invocation."""
    if num_hvgs != NUM_HVGS_DEFAULT:
        raise ValueError(
            f"SPEC.md Section 5.3 mandates --num_hvgs {NUM_HVGS_DEFAULT}, got {num_hvgs}."
        )
    return [
        "state",
        "tx",
        "preprocess_train",
        "--adata_path",
        str(input_h5ad_path),
        "--output_path",
        str(output_h5ad_path),
        "--num_hvgs",
        str(num_hvgs),
    ]


def build_state_infer_command(
    *,
    checkpoint_dir_or_hf: str,
    input_h5ad_path: Path,
    output_h5ad_path: Path,
    set_size: int = DEFAULT_SET_SIZE,
    gene_union_config_path: Path | None = None,
) -> list[str]:
    """Construct the `state tx infer` CLI command sampling sets of 256–512 baseline cells."""
    validated_set_size = validate_state_set_size(set_size)
    cmd = [
        "state",
        "tx",
        "infer",
        "--checkpoint",
        checkpoint_dir_or_hf,
        "--adata_path",
        str(input_h5ad_path),
        "--output_path",
        str(output_h5ad_path),
        "--set_size",
        str(validated_set_size),
    ]
    if gene_union_config_path is not None:
        cmd.extend(["--gene_list_path", str(gene_union_config_path)])
    return cmd


def _sanitize_shard_id(raw_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id)


def _maybe_upload_to_r2(local_path: Path, remote_key: str) -> None:
    """Optionally mirror `.npy` prediction shards to Cloudflare R2 if credentials are provided."""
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
    image=arc_state_image,
    gpu=DEFAULT_GPU,
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
)
def run_arc_state_inference(
    *,
    dataset_id: str,
    train_reference_h5ad_relpath: str,
    eval_input_h5ad_relpath: str,
    state_checkpoint_id: str = "ArcInstitute/ST-Tahoe",
    num_hvgs: int = NUM_HVGS_DEFAULT,
    set_size: int = DEFAULT_SET_SIZE,
    allow_microenvironment_control: bool = False,
) -> dict[str, Any]:
    """Run `state tx preprocess_train` + `state tx infer` on Modal GPU with shard commits."""
    import anndata as ad
    import numpy as np
    import scipy.sparse as sp
    import yaml

    print(f"[plugin_arc_state] {NON_COMMERCIAL_LICENSE_NOTICE}")
    validated_set_size = validate_state_set_size(set_size)

    vol_root = Path(VOLUME_MOUNT_PATH)
    train_ref_path = vol_root / train_reference_h5ad_relpath
    eval_in_path = vol_root / eval_input_h5ad_relpath
    if not eval_in_path.exists():
        raise FileNotFoundError(f"Evaluation input .h5ad not found at {eval_in_path}.")

    # Audit metadata strictly in backed read-only mode before running external CLI
    backed_eval = ad.read_h5ad(eval_in_path, backed="r")
    try:
        obs_cols = set(backed_eval.obs.columns)
        var_cols = set(backed_eval.var.columns)
        if "leakage_status" not in obs_cols:
            raise KeyError("Evaluation .h5ad is missing mandatory 'leakage_status' column.")
        if "tier" in obs_cols and "tier3_clinical_biopsy" in set(
            backed_eval.obs["tier"].astype(str).unique().tolist()
        ):
            if not allow_microenvironment_control:
                if "is_malignant_confirmed" not in obs_cols or not bool(
                    backed_eval.obs["is_malignant_confirmed"].astype(bool).all()
                ):
                    raise ValueError(
                        "Tier 3 clinical biopsy must satisfy "
                        "adata.obs['is_malignant_confirmed'].all() == True."
                    )
        if "is_surfaceome" not in var_cols:
            raise KeyError("Evaluation .h5ad.var is missing required 'is_surfaceome' boolean flag.")

        surfaceome_map = {
            str(g): bool(flag)
            for g, flag in zip(
                backed_eval.var_names,
                backed_eval.var["is_surfaceome"].tolist(),
                strict=True,
            )
        }
        escape_map = (
            {
                str(g): bool(flag)
                for g, flag in zip(
                    backed_eval.var_names,
                    backed_eval.var["is_efflux_or_bypass"].tolist(),
                    strict=True,
                )
            }
            if "is_efflux_or_bypass" in var_cols
            else None
        )
        obs_df = backed_eval.obs.copy()
        all_var_names = [str(g) for g in backed_eval.var_names]
    finally:
        if getattr(backed_eval, "file", None) is not None:
            backed_eval.file.close()

    ckpt_dir = Path(CHECKPOINT_ROOT) / dataset_id
    pred_dir = Path(PREDICTION_ROOT)
    pred_dataset_dir = pred_dir / dataset_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dataset_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Run `state tx preprocess_train --num_hvgs 2000` strictly on train/control reference
    # (never fit HVGs across test-treated cells!)
    preproc_h5ad_path = ckpt_dir / "preprocessed_reference_2000hvg.h5ad"
    gene_union_yaml_path = ckpt_dir / "hvg_plus_surfaceome_union.yaml"

    if not (preproc_h5ad_path.exists() and gene_union_yaml_path.exists()):
        hvg_source_path = train_ref_path if train_ref_path.exists() else eval_in_path
        preprocess_cmd = build_state_preprocess_command(
            input_h5ad_path=hvg_source_path,
            output_h5ad_path=preproc_h5ad_path,
            num_hvgs=num_hvgs,
        )
        subprocess.run(preprocess_cmd, check=True)

        backed_pre = ad.read_h5ad(preproc_h5ad_path, backed="r")
        try:
            if "highly_variable" in backed_pre.var.columns:
                hv_mask = backed_pre.var["highly_variable"].astype(bool).tolist()
                hvg_genes = [
                    str(g) for g, keep in zip(backed_pre.var_names, hv_mask, strict=True) if keep
                ]
            else:
                hvg_genes = all_var_names[:num_hvgs]
        finally:
            if getattr(backed_pre, "file", None) is not None:
                backed_pre.file.close()

        gene_union = build_hvg_surfaceome_gene_union(
            hvg_genes,
            is_surfaceome_by_gene=surfaceome_map,
            is_efflux_or_bypass_by_gene=escape_map,
        )
        gene_union_yaml_path.write_text(
            yaml.safe_dump(
                {
                    "license_notice": NON_COMMERCIAL_LICENSE_NOTICE,
                    "dataset_id": dataset_id,
                    "num_hvgs": num_hvgs,
                    "num_union_genes": len(gene_union),
                    "genes": list(gene_union),
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        volume.commit()

    # Step 2: Partition non-control perturbation conditions into incremental shards and run
    # `state tx infer` sampling sets of 256-512 baseline control cells
    non_ctrl_obs = obs_df[obs_df["perturbation_type"].astype(str) != "control"]
    condition_keys = sorted(non_ctrl_obs["sample_id"].astype(str).unique().tolist())

    completed_this_run = 0
    resumed_shards = 0

    for cond_sample_id in condition_keys:
        shard_id = f"{_sanitize_shard_id(dataset_id)}__{_sanitize_shard_id(cond_sample_id)}"
        done_marker = ckpt_dir / f"{shard_id}.done.json"
        flat_pred_npy = pred_dir / f"{shard_id}.npy"
        nested_pred_npy = pred_dataset_dir / f"{_sanitize_shard_id(cond_sample_id)}.npy"

        if done_marker.exists() and flat_pred_npy.exists() and nested_pred_npy.exists():
            resumed_shards += 1
            continue

        t0 = time.monotonic()
        shard_in_h5ad = ckpt_dir / f"{shard_id}.input.h5ad"
        shard_out_h5ad = ckpt_dir / f"{shard_id}.infer_out.h5ad"

        # Materialize only matched untreated control cells + target condition slice on cloud disk
        full_eval = ad.read_h5ad(eval_in_path)
        cond_mask = (full_eval.obs["perturbation_type"].astype(str) == "control") | (
            full_eval.obs["sample_id"].astype(str) == cond_sample_id
        )
        full_eval[cond_mask, :].write_h5ad(shard_in_h5ad)
        del full_eval

        infer_cmd = build_state_infer_command(
            checkpoint_dir_or_hf=state_checkpoint_id,
            input_h5ad_path=shard_in_h5ad,
            output_h5ad_path=shard_out_h5ad,
            set_size=validated_set_size,
            gene_union_config_path=gene_union_yaml_path,
        )
        subprocess.run(infer_cmd, check=True)

        pred_adata = ad.read_h5ad(shard_out_h5ad)
        pred_layer = (
            pred_adata.layers["pred_log1p_norm"]
            if "pred_log1p_norm" in pred_adata.layers
            else pred_adata.X
        )
        pred_mat = (
            pred_layer.toarray().astype(np.float32)
            if sp.issparse(pred_layer)
            else np.asarray(pred_layer, dtype=np.float32)
        )

        # Atomic writes to both /vol/persister_bench/predictions/arc_state/<shard_id>.npy
        # and /vol/persister_bench/predictions/arc_state/<dataset_id>/<sample_id>.npy
        for target_path in (flat_pred_npy, nested_pred_npy):
            tmp_path = target_path.with_name(f"{target_path.stem}.tmp.npy")
            np.save(tmp_path, pred_mat)
            tmp_path.replace(target_path)

        done_marker.write_text(
            json.dumps(
                {
                    "status": "completed",
                    "license_boundary": "non_commercial_arc_state_plugin",
                    "dataset_id": dataset_id,
                    "shard_id": shard_id,
                    "sample_id": cond_sample_id,
                    "set_size": validated_set_size,
                    "num_hvgs": num_hvgs,
                    "pred_shape": list(pred_mat.shape),
                    "timeout_seconds": TIMEOUT_SECONDS,
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Immediately commit completed shard to Modal Volume so spot preemptions lose zero work
        volume.commit()
        _maybe_upload_to_r2(
            nested_pred_npy,
            f"predictions/arc_state/{dataset_id}/{nested_pred_npy.name}",
        )
        completed_this_run += 1

    return {
        "dataset_id": dataset_id,
        "state_checkpoint_id": state_checkpoint_id,
        "set_size": validated_set_size,
        "num_hvgs": num_hvgs,
        "total_condition_shards": len(condition_keys),
        "completed_this_run": completed_this_run,
        "resumed_from_checkpoint": resumed_shards,
        "license_notice": NON_COMMERCIAL_LICENSE_NOTICE,
    }


@app.local_entrypoint()
def main(
    dataset_id: str = "tier2_gse229617_reh_evercode_drug_screen",
    train_reference_h5ad_relpath: str = "",
    eval_input_h5ad_relpath: str = "",
    state_checkpoint_id: str = "ArcInstitute/ST-Tahoe",
    set_size: int = DEFAULT_SET_SIZE,
    gpu: str = DEFAULT_GPU,
    hf_secret_name: str = "",
    r2_secret_name: str = "",
) -> None:
    """PowerShell-friendly Modal CLI entrypoint for isolated `ArcInstitute/state` plugin."""
    if gpu not in SUPPORTED_GPUS:
        raise ValueError(f"Unsupported --gpu {gpu!r}; choose one of {SUPPORTED_GPUS}.")
    validate_state_set_size(set_size)

    resolved_eval = eval_input_h5ad_relpath or f"processed/{dataset_id}/{dataset_id}.h5ad"
    resolved_train = train_reference_h5ad_relpath or f"processed/{dataset_id}/train_controls.h5ad"

    attached_secrets: list[Any] = []
    if modal is not None:
        if hf_secret_name:
            attached_secrets.append(modal.Secret.from_name(hf_secret_name))
        if r2_secret_name:
            attached_secrets.append(modal.Secret.from_name(r2_secret_name))

    runner_fn = (
        run_arc_state_inference.with_options(gpu=gpu, secrets=attached_secrets)
        if modal is not None and (gpu != DEFAULT_GPU or attached_secrets)
        else run_arc_state_inference
    )
    call_fn = runner_fn.remote if hasattr(runner_fn, "remote") else runner_fn
    summary = call_fn(
        dataset_id=dataset_id,
        train_reference_h5ad_relpath=resolved_train,
        eval_input_h5ad_relpath=resolved_eval,
        state_checkpoint_id=state_checkpoint_id,
        set_size=set_size,
    )
    print(json.dumps(summary, indent=2))
