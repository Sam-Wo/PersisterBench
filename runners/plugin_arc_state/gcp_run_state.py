# ==============================================================================
# STRICT NON-COMMERCIAL LICENSE FIREWALL — OPTIONAL ARC STATE GCP RUNNER
# ==============================================================================
# NOTICE: Pretrained weights and outputs from `ArcInstitute/state` (`SE-600M` and
# `ST-SE-Tahoe`) carry the Arc Research Institute State Model Non-Commercial
# License (and `arc-state` code is CC BY-NC-SA 4.0).
#
# INVARIANTS (`AGENTS.md` Rules 1–4):
#   1. NEVER import `arc_state` or `state` in Python; invoke the isolated CLI
#      binary (`uv tool install --python 3.11 arc-state`) across a subprocess
#      process boundary and exchange data exclusively via `.h5ad` and `.npy`
#      files on disk.
#   2. NEVER overwrite or pollute the Apache-2.0 `m4/leaderboards/` prefix; all
#      outputs from this plugin write strictly under
#      `gs://<bucket>/noncommercial_appendix/arc_state/`.
#   3. Always report mandatory baselines (`Identity`, `Global Mean-Shift`,
#      `Linear Ridge`) on the exact same cell splits and assert
#      `adata.obs["is_malignant_confirmed"].all()` on Tier 3 clinical biopsies.
# ==============================================================================
"""Ephemeral GCP NVIDIA L4 runner for the isolated `ArcInstitute/state` academic appendix."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import polars as pl

NON_COMMERCIAL_APPENDIX_NOTICE: str = (
    "NON-COMMERCIAL ACADEMIC APPENDIX: Contains outputs derived from ArcInstitute/state "
    "(SE-600M / ST-SE-Tahoe) governed by the Arc Research Institute State Model "
    "Non-Commercial License. Excluded from Apache-2.0 commercial distributions."
)

COHORT_DATASET_IDS: tuple[str, ...] = (
    "tier1_gse302284_nsclc_osimertinib_dtp",
    "tier1_gse291678_tnbc_clonmapper_doxorubicin",
    "tier2_gse229617_reh_evercode_drug_screen",
    "tier2_figshare10298696_mixseq_chemical",
    "tier3_gse116237_rambow_melanoma_mrd",
)

SE600M_REPO_ID: str = "arcinstitute/SE-600M"
SE600M_REQUIRED_FILES: tuple[str, ...] = (
    "config.yaml",
    "protein_embeddings.pt",
    "se600m_epoch16.ckpt",
    "MODEL_LICENSE.md",
    "MODEL_ACCEPTABLE_USE_POLICY.md",
)

ST_SE_TAHOE_REPO_ID: str = "arcinstitute/ST-SE-Tahoe"
ST_SE_TAHOE_SUBDIR: str = "zeroshot/state_generalization_zeroshot_X_state"
ST_SE_TAHOE_REQUIRED_FILES: tuple[str, ...] = (
    f"{ST_SE_TAHOE_SUBDIR}/config.yaml",
    f"{ST_SE_TAHOE_SUBDIR}/var_dims.pkl",
    f"{ST_SE_TAHOE_SUBDIR}/pert_onehot_map.pt",
    f"{ST_SE_TAHOE_SUBDIR}/batch_onehot_map.torch",
    f"{ST_SE_TAHOE_SUBDIR}/cell_type_onehot_map.torch",
    f"{ST_SE_TAHOE_SUBDIR}/checkpoints/final.ckpt",
    "MODEL_LICENSE.md",
    "MODEL_ACCEPTABLE_USE_POLICY.md",
)

DEFAULT_ST_MAX_SET_LEN: int = 256


def build_se_transform_cli_command(
    *,
    state_bin: str | Path,
    model_folder: Path,
    checkpoint_path: Path,
    protein_embeddings_path: Path,
    input_h5ad_path: Path,
    output_npy_path: Path,
    batch_size: int = 32,
) -> list[str]:
    """Construct the subprocess CLI command for `state emb transform` outputting `.npy`."""
    if output_npy_path.suffix.lower() != ".npy":
        raise ValueError(
            f"Disk firewall requires `.npy` output from `state emb transform`, "
            f"got {output_npy_path}."
        )
    return [
        str(state_bin),
        "emb",
        "transform",
        "--model-folder",
        str(model_folder),
        "--checkpoint",
        str(checkpoint_path),
        "--protein-embeddings",
        str(protein_embeddings_path),
        "--input",
        str(input_h5ad_path),
        "--output",
        str(output_npy_path),
        "--batch-size",
        str(int(batch_size)),
    ]


def build_st_tahoe_infer_cli_command(
    *,
    state_bin: str | Path,
    model_dir: Path,
    checkpoint_path: Path,
    input_h5ad_path: Path,
    output_path: Path,
    max_set_len: int = DEFAULT_ST_MAX_SET_LEN,
    pert_col: str = "drugname_drugconc",
    embed_key: str = "X_state",
) -> list[str]:
    """Construct the subprocess CLI command for `state tx infer` (`max_set_len` in [256, 512])."""
    if not (256 <= int(max_set_len) <= 512):
        raise ValueError(
            f"SPEC.md §5.3 requires set-attention window in [256, 512], got {max_set_len}."
        )
    return [
        str(state_bin),
        "tx",
        "infer",
        "--model-dir",
        str(model_dir),
        "--checkpoint",
        str(checkpoint_path),
        "--adata",
        str(input_h5ad_path),
        "--embed-key",
        embed_key,
        "--pert-col",
        pert_col,
        "--max-set-len",
        str(int(max_set_len)),
        "--output",
        str(output_path),
    ]


def match_drug_to_tahoe_pert_vocab(
    drug_name: str,
    concentration_um: float,
    vocab_keys: list[str],
) -> str | None:
    """Match a drug name and concentration (uM) to `ST-SE-Tahoe` categorical `pert_onehot_map`."""
    needle = drug_name.strip().lower()
    if not needle or "+" in needle:
        # Fixed single-compound Tahoe-100M one-hot map cannot encode multi-drug combinations
        return None

    candidates: list[tuple[float, str]] = []
    for raw_key in vocab_keys:
        low_key = raw_key.lower()
        # Match `[('DrugName', 0.1, 'uM')]` or exact prefix token without substring collisions
        if f"'{needle}'" in low_key or f'"{needle}"' in low_key or low_key == needle:
            # Parse concentration float if tuple-formatted `[('Trametinib', 0.05, 'uM')]`
            dist = 999.0
            for tok in raw_key.replace("(", " ").replace(")", " ").replace(",", " ").split():
                try:
                    val = float(tok)
                    if val > 0 and concentration_um > 0:
                        dist = abs(np.log10(val) - np.log10(concentration_um))
                        break
                except ValueError:
                    continue
            candidates.append((dist, raw_key))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][1]


def _gcs_cp(src: str | Path, dst: str | Path) -> None:
    subprocess.run(["gcloud", "storage", "cp", str(src), str(dst), "--quiet"], check=True)


def _gcs_exists(gcs_uri: str) -> bool:
    res = subprocess.run(
        ["gcloud", "storage", "ls", gcs_uri, "--quiet"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def _download_arc_checkpoints(
    state_tool_python: Path,
    models_root: Path,
    *,
    need_se600m: bool = True,
) -> tuple[Path, Path, Path, list[str], str]:
    """Use the isolated `arc-state` tool Python to download checkpoints & read `pert_onehot_map`."""
    se_dir = models_root / "SE-600M"
    st_root = models_root / "ST-SE-Tahoe"
    se_dir.mkdir(parents=True, exist_ok=True)
    st_root.mkdir(parents=True, exist_ok=True)
    se_files_to_fetch = list(SE600M_REQUIRED_FILES) if need_se600m else ["MODEL_LICENSE.md"]

    helper_script = models_root / "_fetch_arc_assets.py"
    helper_script.write_text(
        """
import json, sys
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download

se_dir = Path(sys.argv[1])
st_root = Path(sys.argv[2])
out_vocab_json = Path(sys.argv[3])
se_files = json.loads(sys.argv[4])
st_files = json.loads(sys.argv[5])

try:
    import inspect
    import state.emb.inference as _se_inf

    inf_path = Path(inspect.getsourcefile(_se_inf) or "")
    if inf_path.is_file():
        inf_txt = inf_path.read_text(encoding="utf-8")
        patched = inf_txt.replace(
            "self.model = self.model.to(precision)",
            "self.model = self.model.to(device=device_type, dtype=precision)",
        )
        if patched != inf_txt:
            inf_path.write_text(patched, encoding="utf-8")
            print(f"[Arc SE-600M CUDA Fix] Patched {inf_path} to move model onto CUDA device.")
except Exception as patch_exc:
    print(f"[Arc SE-600M CUDA Fix Warning] {patch_exc}")

slim_ckpt = se_dir / "se600m_weights_only.ckpt"
active_se_ckpt = slim_ckpt if slim_ckpt.exists() else (se_dir / "se600m_epoch16.ckpt")
for fn in se_files:
    if fn == "se600m_epoch16.ckpt" and slim_ckpt.exists():
        continue
    hf_hub_download(repo_id="arcinstitute/SE-600M", filename=fn, local_dir=str(se_dir))

# Strip 8.7 GB of training Adam optimizer_states from se600m_epoch16.ckpt via mmap=True
# (importing state.emb first registers legacy `vci.*` pickle aliases used in SE-600M).
ckpt_file = se_dir / "se600m_epoch16.ckpt"
if not slim_ckpt.exists() and ckpt_file.exists():
    try:
        import state.emb  # noqa: F401 - registers `vci.*` module aliases in sys.modules

        raw_ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False, mmap=True)
        if isinstance(raw_ckpt, dict):
            raw_ckpt.pop("optimizer_states", None)
            raw_ckpt.pop("lr_schedulers", None)
        torch.save(raw_ckpt, slim_ckpt)
        del raw_ckpt
        ckpt_file.unlink(missing_ok=True)
        active_se_ckpt = slim_ckpt
        print(f"[Arc SE-600M Slim] Wrote {slim_ckpt} ({slim_ckpt.stat().st_size / 1e9:.2f} GB)")
    except Exception as exc:
        print(f"[Arc SE-600M Slim Fallback] Using full ckpt on 64GB RAM ({exc})")
        active_se_ckpt = ckpt_file

for fn in st_files:
    hf_hub_download(repo_id="arcinstitute/ST-SE-Tahoe", filename=fn, local_dir=str(st_root))

st_run_dir = st_root / "zeroshot" / "state_generalization_zeroshot_X_state"
pert_map = torch.load(st_run_dir / "pert_onehot_map.pt", map_location="cpu", weights_only=False)
keys = [str(k) for k in (pert_map.keys() if hasattr(pert_map, "keys") else list(pert_map))]
ctrl_candidates = [k for k in keys if "dmso" in k.lower() or "control" in k.lower()]
out_vocab_json.write_text(
    json.dumps(
        {
            "active_se_ckpt": str(active_se_ckpt),
            "n_vocab_perturbations": len(keys),
            "control_key": ctrl_candidates[0] if ctrl_candidates else "[('DMSO_TF', 0.0, 'uM')]",
            "keys": sorted(keys),
        },
        indent=2,
    ),
    encoding="utf-8",
)
""",
        encoding="utf-8",
    )
    vocab_json = models_root / "st_se_tahoe_vocab.json"
    subprocess.run(
        [
            str(state_tool_python),
            "-u",
            str(helper_script),
            str(se_dir),
            str(st_root),
            str(vocab_json),
            json.dumps(se_files_to_fetch),
            json.dumps(list(ST_SE_TAHOE_REQUIRED_FILES)),
        ],
        check=True,
    )
    payload = json.loads(vocab_json.read_text(encoding="utf-8"))
    st_run_dir = st_root / "zeroshot" / "state_generalization_zeroshot_X_state"
    se_ckpt_path = Path(payload.get("active_se_ckpt", str(se_dir / "se600m_epoch16.ckpt")))
    return se_dir, se_ckpt_path, st_run_dir, list(payload["keys"]), str(payload["control_key"])


def _extract_se600m_embeddings(
    *,
    state_bin: Path,
    state_tool_python: Path,
    work_dir: Path,
    gcs_root: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any], Path, list[str], str]:
    """Pull cached `.h5ad` shards from GCS and extract `SE-600M` `.npy` embeddings via CLI."""
    embs: dict[str, np.ndarray] = {}
    geom_stats: dict[str, Any] = {}
    h5ad_paths: dict[str, Path] = {}
    pending_ds: list[str] = []

    for ds_id in COHORT_DATASET_IDS:
        h5_local = work_dir / f"{ds_id}.h5ad"
        if not h5_local.exists():
            _gcs_cp(f"{gcs_root}/processed/{ds_id}.h5ad", h5_local)
        h5ad_paths[ds_id] = h5_local

        # Audit Tier 3 malignant biopsy purity in backed read-only mode before CLI execution
        backed = ad.read_h5ad(h5_local, backed="r")
        try:
            if "tier3_clinical_biopsy" in set(backed.obs["tier"].astype(str).unique().tolist()):
                if not bool(backed.obs["is_malignant_confirmed"].astype(bool).all()):
                    raise ValueError(f"Tier 3 {ds_id} failed is_malignant_confirmed check.")
        finally:
            if getattr(backed, "file", None) is not None:
                backed.file.close()

        npy_local = work_dir / f"{ds_id}_X_state.npy"
        npy_gcs = f"{gcs_root}/noncommercial_appendix/arc_state/embeddings/{ds_id}_X_state.npy"
        if not npy_local.exists() and _gcs_exists(npy_gcs):
            print(f"[Arc SE-600M Cache Hit] Pulling {npy_gcs}")
            _gcs_cp(npy_gcs, npy_local)
        if npy_local.exists():
            embs[ds_id] = np.load(npy_local)
        else:
            pending_ds.append(ds_id)

    se_dir, se_ckpt_path, st_run_dir, st_vocab_keys, st_ctrl_key = _download_arc_checkpoints(
        state_tool_python,
        work_dir / "models",
        need_se600m=bool(pending_ds),
    )

    for ds_id in pending_ds:
        npy_local = work_dir / f"{ds_id}_X_state.npy"
        npy_gcs = f"{gcs_root}/noncommercial_appendix/arc_state/embeddings/{ds_id}_X_state.npy"
        cmd = build_se_transform_cli_command(
            state_bin=state_bin,
            model_folder=se_dir,
            checkpoint_path=se_ckpt_path,
            protein_embeddings_path=se_dir / "protein_embeddings.pt",
            input_h5ad_path=h5ad_paths[ds_id],
            output_npy_path=npy_local,
            batch_size=32,
        )
        print(f"[Arc SE-600M CLI] Transforming {ds_id} -> {npy_local.name}")
        subprocess.run(cmd, check=True)
        _gcs_cp(npy_local, npy_gcs)
        embs[ds_id] = np.load(npy_local)

    for ds_id, arr in embs.items():
        norms = np.linalg.norm(arr, axis=1)
        geom_stats[ds_id] = {
            "shape": list(arr.shape),
            "l2_norm_mean": float(norms.mean()),
            "l2_norm_std": float(norms.std()),
        }

    return embs, geom_stats, st_run_dir, st_vocab_keys, st_ctrl_key


def _try_run_st_se_tahoe_zeroshot(
    *,
    state_bin: Path,
    st_run_dir: Path,
    st_vocab_keys: list[str],
    st_ctrl_key: str,
    cond_id: str,
    full_adata: ad.AnnData,
    z_state_all: np.ndarray,
    train_ctrl: ad.AnnData,
    train_trt: ad.AnnData,
    test_ctrl: ad.AnnData,
    test_trt: ad.AnnData,
    work_dir: Path,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Run `state tx infer` (`ST-SE-Tahoe`, `max_set_len=256`) if compound is in Tahoe vocab."""
    from persister_bench.adapters import TahoeX1LinearExpressionDecoder

    drug_name = str(test_trt.obs["drug_name"].iloc[0])
    conc_um = float(test_trt.obs["concentration_um"].iloc[0])
    matched_key = match_drug_to_tahoe_pert_vocab(drug_name, conc_um, st_vocab_keys)
    if matched_key is None:
        return None, {
            "cond_id": cond_id,
            "drug_name": drug_name,
            "in_st_se_tahoe_vocab": False,
            "matched_tahoe_key": None,
            "status": "oov_novel_or_combination_compound",
        }

    obs_idx = {str(cid): i for i, cid in enumerate(full_adata.obs_names)}
    z_tr_ctrl = z_state_all[[obs_idx[str(c)] for c in train_ctrl.obs_names]]
    z_tr_trt = z_state_all[[obs_idx[str(c)] for c in train_trt.obs_names]]
    z_te_ctrl = z_state_all[[obs_idx[str(c)] for c in test_ctrl.obs_names]]

    # Build temporary disk `.h5ad` carrying `obsm["X_state"]` for control + virtual target set
    ctrl_part = test_ctrl.copy()
    virt_part = test_ctrl.copy()
    ctrl_part.obs_names = [f"ctrl_{i}" for i in range(ctrl_part.n_obs)]
    virt_part.obs_names = [f"virt_{i}" for i in range(virt_part.n_obs)]
    ctrl_part.obsm["X_state"] = np.asarray(z_te_ctrl, dtype=np.float32)
    virt_part.obsm["X_state"] = np.asarray(z_te_ctrl, dtype=np.float32)
    ctrl_part.obs["drugname_drugconc"] = st_ctrl_key
    virt_part.obs["drugname_drugconc"] = matched_key
    ctrl_part.obs["cell_type"] = ctrl_part.obs["patient_or_line_id"].astype(str)
    virt_part.obs["cell_type"] = virt_part.obs["patient_or_line_id"].astype(str)
    ctrl_part.obs["plate"] = "plate1"
    virt_part.obs["plate"] = "plate1"

    if hasattr(ad, "settings") and hasattr(ad.settings, "allow_write_nullable_strings"):
        ad.settings.allow_write_nullable_strings = True

    try:
        st_in_h5ad = work_dir / f"_st_in_{cond_id}.h5ad"
        st_out_h5ad = work_dir / f"_st_out_{cond_id}.h5ad"
        ad.concat([ctrl_part, virt_part], merge="same").write_h5ad(st_in_h5ad)

        cmd = build_st_tahoe_infer_cli_command(
            state_bin=state_bin,
            model_dir=st_run_dir,
            checkpoint_path=st_run_dir / "checkpoints" / "final.ckpt",
            input_h5ad_path=st_in_h5ad,
            output_path=st_out_h5ad,
            max_set_len=DEFAULT_ST_MAX_SET_LEN,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not st_out_h5ad.exists():
            err_tail = (proc.stderr or proc.stdout or "")[-600:]
            return None, {
                "cond_id": cond_id,
                "drug_name": drug_name,
                "in_st_se_tahoe_vocab": True,
                "matched_tahoe_key": matched_key,
                "status": f"cli_error_rc_{proc.returncode}",
                "detail": err_tail,
            }

        sim_ad = ad.read_h5ad(st_out_h5ad)
        virt_mask = sim_ad.obs["drugname_drugconc"].astype(str) == matched_key
        sim_virt = sim_ad[virt_mask] if int(virt_mask.sum()) > 0 else sim_ad
        if "X_state" in sim_virt.obsm:
            z_pred_st = np.asarray(sim_virt.obsm["X_state"], dtype=np.float32)
        else:
            x_raw = sim_virt.X
            z_pred_st = (
                x_raw.toarray().astype(np.float32)
                if hasattr(x_raw, "toarray")
                else np.asarray(x_raw, dtype=np.float32)
            )
    except Exception as st_exc:
        return None, {
            "cond_id": cond_id,
            "drug_name": drug_name,
            "in_st_se_tahoe_vocab": True,
            "matched_tahoe_key": matched_key,
            "status": f"exception_{type(st_exc).__name__}",
            "detail": str(st_exc)[:500],
        }

    train_union = ad.concat([train_ctrl, train_trt], merge="same")
    state_dec = TahoeX1LinearExpressionDecoder(alpha=10.0).fit(
        np.vstack([z_tr_ctrl, z_tr_trt]),
        train_union.layers["log1p_norm"].toarray(),
    )
    y_pred = state_dec.predict(z_pred_st)
    return y_pred, {
        "cond_id": cond_id,
        "drug_name": drug_name,
        "in_st_se_tahoe_vocab": True,
        "matched_tahoe_key": matched_key,
        "status": "evaluated_zeroshot_st_se_tahoe",
        "n_predicted_cells": int(y_pred.shape[0]),
    }


def run_arc_state_gcp_appendix_sweep(
    *,
    gcs_bucket: str,
    work_dir: Path,
    state_bin: Path,
    state_tool_python: Path,
    n_rollouts: int = 8,
) -> Path:
    """Run isolated `ArcInstitute/state` sweep across all 5 cached GCS cohorts / 10 conditions."""
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))

    import gcp_m4_multitier_sweep as m4_mod
    from persister_bench.ablations import (
        aggregate_multitier_leaderboards,
        evaluate_cellgemma_ablation_suite,
    )
    from persister_bench.adapters import (
        CellGemmaSamplingConfig,
        FewShotCalibrationTriplet,
        MeanDeltaGlobalArtifact,
        PerturbationSpec,
        build_subcluster_mixture_prompts,
    )
    from persister_bench.baselines import GlobalMeanShiftBaseline
    from persister_bench.schema import validate_anndata, validate_leaderboard_parquet

    print(f"[plugin_arc_state] {NON_COMMERCIAL_APPENDIX_NOTICE}")
    work_dir.mkdir(parents=True, exist_ok=True)
    gcs_root = gcs_bucket.rstrip("/")

    # 1. Extract `SE-600M` `.npy` embeddings via subprocess CLI across all 5 cached cohorts
    se_embs_raw, se_geom_stats, st_run_dir, st_vocab_keys, st_ctrl_key = _extract_se600m_embeddings(
        state_bin=state_bin,
        state_tool_python=state_tool_python,
        work_dir=work_dir,
        gcs_root=gcs_root,
    )
    # Unit-normalized view for hyperspherical geodesic retraction comparison
    se_embs_unit: dict[str, np.ndarray] = {}
    for ds_id, mat in se_embs_raw.items():
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        se_embs_unit[ds_id] = np.nan_to_num(mat / np.maximum(norms, 1e-8), nan=0.0).astype(
            np.float32
        )

    # 2. Load the 5 cached harmonized `.h5ad` datasets + cached `Tahoe-x1-3B` & `CellGemma` caches
    adatas: dict[str, ad.AnnData] = {}
    tx1_embs: dict[str, np.ndarray] = {}
    for ds_id in COHORT_DATASET_IDS:
        a = ad.read_h5ad(work_dir / f"{ds_id}.h5ad")
        validate_anndata(a)
        adatas[ds_id] = a
        tx1_local = work_dir / f"{ds_id}_X_tahoex1.npy"
        if not tx1_local.exists():
            _gcs_cp(f"{gcs_root}/embeddings/tahoex1/{ds_id}_X_tahoex1.npy", tx1_local)
        tx1_embs[ds_id] = np.load(tx1_local)

    rollouts_local = work_dir / "m4_all_cellgemma_rollouts.json"
    if not rollouts_local.exists():
        _gcs_cp(
            f"{gcs_root}/predictions/cellgemma/m4_all_cellgemma_rollouts.json",
            rollouts_local,
        )
    rollout_store: dict[str, list[str]] = json.loads(rollouts_local.read_text(encoding="utf-8"))

    # 3. Reconstruct the exact 10 disjoint multi-tier splits from Milestone 4
    adata_t1 = adatas[m4_mod.TIER1_DATASET_ID]
    adata_t1b = adatas[m4_mod.TIER1_TNBC_DATASET_ID]
    adata_t2 = adatas[m4_mod.TIER2_DATASET_ID]
    adata_t2b = adatas[m4_mod.TIER2_MIXSEQ_DATASET_ID]
    adata_t3 = adatas[m4_mod.TIER3_DATASET_ID]

    specs: list[dict[str, Any]] = []

    t1_tr_ctrl = adata_t1[adata_t1.obs["sample_id"] == "DF282Veh"].copy()
    t1_tr_trt = adata_t1[adata_t1.obs["sample_id"] == "DF282Osi"].copy()
    specs.append(
        {
            "cond_id": "tier1_gse302284_pc9_osimertinib_dtp",
            "full_adata": adata_t1,
            "ds_id": m4_mod.TIER1_DATASET_ID,
            "train_ctrl": t1_tr_ctrl,
            "train_trt": t1_tr_trt,
            "cal_ctrl": t1_tr_ctrl,
            "cal_trt": t1_tr_trt,
            "test_ctrl": adata_t1[adata_t1.obs["sample_id"] == "PC9Veh"].copy(),
            "test_trt": adata_t1[adata_t1.obs["sample_id"] == "PC9Osi"].copy(),
            "enforce_disjoint_pids": True,
        }
    )

    t1b_tr_ctrl = adata_t1b[adata_t1b.obs["sample_id"] == "TNBC_PT1"].copy()
    t1b_tr_trt = adata_t1b[adata_t1b.obs["sample_id"] == "TNBC_Dox30h"].copy()
    t1b_te_ctrl = adata_t1b[adata_t1b.obs["sample_id"] == "TNBC_PT2"].copy()
    for dox_sid, dox_slug in (("TNBC_Dox250_A1", "dox250_dtp"), ("TNBC_Dox400_B2", "dox400_dtp")):
        specs.append(
            {
                "cond_id": f"tier1_gse291678_tnbc_{dox_slug}",
                "full_adata": adata_t1b,
                "ds_id": m4_mod.TIER1_TNBC_DATASET_ID,
                "train_ctrl": t1b_tr_ctrl,
                "train_trt": t1b_tr_trt,
                "cal_ctrl": t1b_tr_ctrl,
                "cal_trt": t1b_tr_trt,
                "test_ctrl": t1b_te_ctrl,
                "test_trt": adata_t1b[adata_t1b.obs["sample_id"] == dox_sid].copy(),
                "enforce_disjoint_pids": True,
            }
        )

    t2_ctrl_all = adata_t2[adata_t2.obs["perturbation_type"] == "control"].copy()
    p2 = np.random.default_rng(42).permutation(t2_ctrl_all.n_obs)
    c1, c2 = t2_ctrl_all.n_obs // 3, (2 * t2_ctrl_all.n_obs) // 3
    t2_ctrl_tr = t2_ctrl_all[p2[:c1]].copy()
    t2_ctrl_cal = t2_ctrl_all[p2[c1:c2]].copy()
    t2_ctrl_te = t2_ctrl_all[p2[c2:]].copy()
    t2_ctrl_tr.obs["sample_id"] = "Reh_Control_Train"
    t2_ctrl_cal.obs["sample_id"] = "Reh_Control_Cal"
    t2_ctrl_te.obs["sample_id"] = "Reh_Control_Test"
    t2_cal_dex = adata_t2[adata_t2.obs["drug_name"] == "dexamethasone"].copy()
    for heldout_drug in ("fludarabine", "imatinib", "XRP44X"):
        t2_tr_trt = adata_t2[
            (adata_t2.obs["perturbation_type"] == "small_molecule")
            & (~adata_t2.obs["drug_name"].isin([heldout_drug, "dexamethasone"]))
        ].copy()
        slug = heldout_drug.lower().replace("-", "")
        specs.append(
            {
                "cond_id": f"tier2_gse229617_{slug}",
                "full_adata": adata_t2,
                "ds_id": m4_mod.TIER2_DATASET_ID,
                "train_ctrl": t2_ctrl_tr,
                "train_trt": t2_tr_trt,
                "cal_ctrl": t2_ctrl_cal,
                "cal_trt": t2_cal_dex,
                "test_ctrl": t2_ctrl_te,
                "test_trt": adata_t2[adata_t2.obs["drug_name"] == heldout_drug].copy(),
                "enforce_disjoint_pids": False,
            }
        )

    mix_ctrl_all = adata_t2b[adata_t2b.obs["perturbation_type"] == "control"].copy()
    pm = np.random.default_rng(77).permutation(mix_ctrl_all.n_obs)
    mc1, mc2 = mix_ctrl_all.n_obs // 3, (2 * mix_ctrl_all.n_obs) // 3
    mix_ctrl_tr = mix_ctrl_all[pm[:mc1]].copy()
    mix_ctrl_cal = mix_ctrl_all[pm[mc1:mc2]].copy()
    mix_ctrl_te = mix_ctrl_all[pm[mc2:]].copy()
    mix_ctrl_tr.obs["sample_id"] = "MIX_DMSO_Train"
    mix_ctrl_cal.obs["sample_id"] = "MIX_DMSO_Cal"
    mix_ctrl_te.obs["sample_id"] = "MIX_DMSO_Test"
    mix_cal_bort = adata_t2b[adata_t2b.obs["drug_name"] == "bortezomib"].copy()
    for mix_test_drug, mix_train_drug in (
        ("trametinib", "idasanutlin"),
        ("idasanutlin", "trametinib"),
    ):
        specs.append(
            {
                "cond_id": f"tier2_mixseq_{mix_test_drug}_24h",
                "full_adata": adata_t2b,
                "ds_id": m4_mod.TIER2_MIXSEQ_DATASET_ID,
                "train_ctrl": mix_ctrl_tr,
                "train_trt": adata_t2b[adata_t2b.obs["drug_name"] == mix_train_drug].copy(),
                "cal_ctrl": mix_ctrl_cal,
                "cal_trt": mix_cal_bort,
                "test_ctrl": mix_ctrl_te,
                "test_trt": adata_t2b[adata_t2b.obs["drug_name"] == mix_test_drug].copy(),
                "enforce_disjoint_pids": False,
            }
        )

    t3_tr_ctrl = adata_t3[adata_t3.obs["sample_id"] == "MEL006_CAL_T0"].copy()
    t3_tr_trt = adata_t3[adata_t3.obs["sample_id"] == "MEL006_CAL_T4"].copy()
    t3_te_ctrl = adata_t3[adata_t3.obs["sample_id"] == "MEL006_TEST_T0"].copy()
    for t3_tp, t3_label in (("T28", "mrd_day28"), ("Tres", "relapse_tres")):
        specs.append(
            {
                "cond_id": f"tier3_gse116237_mel006_{t3_label}",
                "full_adata": adata_t3,
                "ds_id": m4_mod.TIER3_DATASET_ID,
                "train_ctrl": t3_tr_ctrl,
                "train_trt": t3_tr_trt,
                "cal_ctrl": t3_tr_ctrl,
                "cal_trt": t3_tr_trt,
                "test_ctrl": t3_te_ctrl,
                "test_trt": adata_t3[adata_t3.obs["sample_id"] == f"MEL006_TEST_{t3_tp}"].copy(),
                "enforce_disjoint_pids": True,
            }
        )

    # 4. Evaluate 3-Foundation-Model-Family Appendix across all 10 conditions
    sampling_cfg = CellGemmaSamplingConfig(n_rollouts=n_rollouts)
    out_dir = work_dir / "arc_state_appendix_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    condition_frames: dict[str, pl.DataFrame] = {}
    st_vocab_audit: list[dict[str, Any]] = []

    for sp_cfg in specs:
        cid = sp_cfg["cond_id"]
        ds_id = sp_cfg["ds_id"]
        cond_pq = out_dir / f"{cid}.parquet"
        cond_gcs = f"{gcs_root}/noncommercial_appendix/arc_state/leaderboards/{cid}.parquet"
        if not cond_pq.exists() and _gcs_exists(cond_gcs):
            print(f"[Arc STATE Appendix Cache Hit] Pulling completed {cond_gcs}")
            _gcs_cp(cond_gcs, cond_pq)
        if cond_pq.exists():
            cached_df = pl.read_parquet(cond_pq)
            validate_leaderboard_parquet(cached_df)
            condition_frames[cid] = cached_df
            drug_name = str(sp_cfg["test_trt"].obs["drug_name"].iloc[0])
            conc_um = float(sp_cfg["test_trt"].obs["concentration_um"].iloc[0])
            m_key = match_drug_to_tahoe_pert_vocab(drug_name, conc_um, st_vocab_keys)
            has_st = "Arc-ST-SE-Tahoe-ZeroShot" in set(cached_df["model_name"].unique().to_list())
            st_vocab_audit.append(
                {
                    "cond_id": cid,
                    "drug_name": drug_name,
                    "in_st_se_tahoe_vocab": m_key is not None,
                    "matched_tahoe_key": m_key,
                    "status": (
                        "evaluated_zeroshot_st_se_tahoe"
                        if has_st
                        else (
                            "oov_novel_or_combination_compound"
                            if m_key is None
                            else "cached_without_st"
                        )
                    ),
                }
            )
            continue

        print(f"=== [Arc STATE Appendix] Evaluating {cid} ===")
        train_ad = ad.concat([sp_cfg["train_ctrl"], sp_cfg["train_trt"]], merge="same")
        ms = GlobalMeanShiftBaseline().fit(train_ad)
        delta_art = MeanDeltaGlobalArtifact(
            decoder_name="tahoe", gene_deltas=ms.to_gene_delta_dict()
        )
        cal_trip = FewShotCalibrationTriplet.from_anndata_pair(
            sp_cfg["cal_ctrl"],
            sp_cfg["cal_trt"],
            mean_delta_global=delta_art,
            rollout_texts_or_scores=rollout_store[f"{cid}__CAL_MODE_A"],
        )
        mode_b = build_subcluster_mixture_prompts(
            sp_cfg["test_ctrl"],
            PerturbationSpec.from_obs(sp_cfg["test_trt"]),
            delta_art,
            decoder_name="tahoe",
            sampling_config=sampling_cfg,
        )
        sub_rollouts = {
            sub_p.subcluster_id: rollout_store[f"{cid}__SUB__{sub_p.subcluster_id}"]
            for sub_p in mode_b.subcluster_prompts
        }
        sub_weights = {
            sub_p.subcluster_id: sub_p.mixture_weight for sub_p in mode_b.subcluster_prompts
        }

        extra_preds: dict[str, np.ndarray] = {}
        # Apache-2.0 Tahoe-x1-3B reference heads
        extra_preds.update(
            m4_mod._fit_tahoex1_heads_for_split(
                sp_cfg["full_adata"],
                tx1_embs[ds_id],
                sp_cfg["train_ctrl"],
                sp_cfg["train_trt"],
                sp_cfg["test_ctrl"],
                sp_cfg["test_trt"],
            )
        )
        # Isolated Non-Commercial Arc SE-600M heads (apples-to-apples over `.npy` disk embeddings)
        arc_raw_heads = m4_mod._fit_tahoex1_heads_for_split(
            sp_cfg["full_adata"],
            se_embs_raw[ds_id],
            sp_cfg["train_ctrl"],
            sp_cfg["train_trt"],
            sp_cfg["test_ctrl"],
            sp_cfg["test_trt"],
        )
        arc_unit_heads = m4_mod._fit_tahoex1_heads_for_split(
            sp_cfg["full_adata"],
            se_embs_unit[ds_id],
            sp_cfg["train_ctrl"],
            sp_cfg["train_trt"],
            sp_cfg["test_ctrl"],
            sp_cfg["test_trt"],
        )
        extra_preds["Arc-SE-600M-Ridge"] = arc_raw_heads["Tahoe-x1-3B-Ridge"]
        extra_preds["Arc-SE-600M-OT-CFM"] = arc_raw_heads["Tahoe-x1-3B-OT-CFM"]
        extra_preds["Arc-SE-600M-Spherical-OT-CFM"] = arc_unit_heads["Tahoe-x1-3B-Spherical-OT-CFM"]

        # Also attempt zero-shot `ST-SE-Tahoe` set-transformer inference where compound is in-vocab
        st_pred, st_info = _try_run_st_se_tahoe_zeroshot(
            state_bin=state_bin,
            st_run_dir=st_run_dir,
            st_vocab_keys=st_vocab_keys,
            st_ctrl_key=st_ctrl_key,
            cond_id=cid,
            full_adata=sp_cfg["full_adata"],
            z_state_all=se_embs_raw[ds_id],
            train_ctrl=sp_cfg["train_ctrl"],
            train_trt=sp_cfg["train_trt"],
            test_ctrl=sp_cfg["test_ctrl"],
            test_trt=sp_cfg["test_trt"],
            work_dir=work_dir,
        )
        st_vocab_audit.append(st_info)
        if st_pred is not None:
            extra_preds["Arc-ST-SE-Tahoe-ZeroShot"] = st_pred

        lb_df = evaluate_cellgemma_ablation_suite(
            train_ad,
            sp_cfg["test_ctrl"],
            sp_cfg["test_trt"],
            mode_a_rollouts=rollout_store[f"{cid}__MODE_A"],
            subcluster_rollouts=sub_rollouts,
            subcluster_weights=sub_weights,
            calibration_triplets=[cal_trip],
            extra_predictions=extra_preds,
            n_bootstraps=100,
            seed=42,
            enforce_disjoint_patient_ids=bool(sp_cfg["enforce_disjoint_pids"]),
        )
        validate_leaderboard_parquet(lb_df)
        lb_df.write_parquet(cond_pq)
        _gcs_cp(cond_pq, cond_gcs)
        condition_frames[cid] = lb_df

    agg = aggregate_multitier_leaderboards(condition_frames)
    comb_pq = out_dir / "arc_state_appendix_combined_leaderboard.parquet"
    agg.combined_long_df.write_parquet(comb_pq)
    _gcs_cp(
        comb_pq,
        f"{gcs_root}/noncommercial_appendix/arc_state/leaderboards/{comb_pq.name}",
    )

    summary_json = out_dir / "arc_state_appendix_summary.json"
    summary_payload = {
        "license_notice": NON_COMMERCIAL_APPENDIX_NOTICE,
        "n_conditions": len(condition_frames),
        "conditions": list(condition_frames.keys()),
        "se600m_embedding_geometry": se_geom_stats,
        "st_se_tahoe_vocab_size": len(st_vocab_keys),
        "st_se_tahoe_condition_audit": st_vocab_audit,
        "primary_tier_summary": agg.primary_tier_summary_df.to_dicts(),
        "primary_overall_summary": agg.primary_overall_summary_df.to_dicts(),
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    _gcs_cp(
        summary_json,
        f"{gcs_root}/noncommercial_appendix/arc_state/leaderboards/{summary_json.name}",
    )
    print(agg.primary_overall_summary_df)
    return summary_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Isolated Non-Commercial ArcInstitute/state GCP L4 Appendix Runner."
    )
    parser.add_argument("--gcs-bucket", default="gs://persister-bench-scbasecount-505915")
    parser.add_argument("--work-dir", default="/tmp/persister_arc_state")
    parser.add_argument("--state-bin", default="/root/.local/bin/state")
    parser.add_argument(
        "--state-tool-python",
        default="/root/.local/share/uv/tools/arc-state/bin/python",
    )
    parser.add_argument("--n-rollouts", type=int, default=8)
    parser.add_argument("--run-remote-pipeline", action="store_true")
    args = parser.parse_args()
    if not args.run_remote_pipeline:
        raise SystemExit("Refusing to run real cloud data pipeline without --run-remote-pipeline.")
    if os.name == "nt":
        raise SystemExit("Refusing to run remote GPU pipeline on local Windows host.")
    run_arc_state_gcp_appendix_sweep(
        gcs_bucket=args.gcs_bucket,
        work_dir=Path(args.work_dir),
        state_bin=Path(args.state_bin),
        state_tool_python=Path(args.state_tool_python),
        n_rollouts=args.n_rollouts,
    )


if __name__ == "__main__":
    main()
