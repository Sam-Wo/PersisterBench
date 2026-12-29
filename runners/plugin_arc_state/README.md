# Isolated Arc STATE Optional Plugin (`runners/plugin_arc_state/`)

> **STRICT NON-COMMERCIAL LICENSE FIREWALL (`AGENTS.md` Rule 2 & `SPEC.md` §5.3)**
>
> Pretrained model weights and outputs from **`ArcInstitute/state`** (`SE-600M` observational embedding + `ST-SE-Tahoe` set-transition checkpoints) are distributed under a **Non-Commercial Academic License** (and `arc-state` source code under `CC BY-NC-SA 4.0`).
>
> To keep the core `persister_bench` package (`src/persister_bench/`), `runners/cellgemma/`, `runners/tahoex1/`, and primary `reports/leaderboards/` strictly **Apache-2.0** clean:
> 1. **Zero Python Coupling:** `arc_state` / `state` is **NEVER** imported inside `src/persister_bench/` or installed in the root `pyproject.toml`.
> 2. **CLI & Disk File Boundary Only:** [`modal_run_state.py`](modal_run_state.py) and [`gcp_run_state.py`](gcp_run_state.py) install `arc-state` strictly inside an ephemeral Linux GPU container/VM via `uv tool install --python 3.11 arc-state`, invoke `state emb transform`, `state tx preprocess_train`, and `state tx infer` across a subprocess CLI boundary, and exchange data with `persister_bench` **solely via `.h5ad` and `.npy` files on disk**.
> 3. **Quarantined Non-Commercial Output Prefix:** All GCP appendix outputs write exclusively under `gs://<bucket>/noncommercial_appendix/arc_state/` (and locally under `reports/academic_appendix_arc_state/`) and are automatically blocked by `scripts/publish_huggingface_dataset.py` from entering Apache-2.0 Hugging Face dataset releases.

---

## Scientific Protocol (`SPEC.md` §5.3)

1. **`SE-600M` (`X_state`) Cross-Cohort Embedding Extraction:**
   Extracts 600M-parameter ESM2-anchored cell embeddings (`state emb transform --output <ds>_X_state.npy`) across all 5 harmonized benchmark cohorts and evaluates `Arc-SE-600M-Ridge`, `Arc-SE-600M-OT-CFM`, and `Arc-SE-600M-Spherical-OT-CFM` head-to-head against `Tahoe-x1-3B` and `CellGemma-E4B` on the exact same 10 perturbation splits.
2. **Leakage-Safe HVG + All-Surfaceome Union & `ST-SE-Tahoe` Bidirectional Set-Attention (`256`–`512` Cells):**
   Audits categorical perturbation coverage against `ST-SE-Tahoe`'s `pert_onehot_map.pt` and runs `state tx infer --max-set-len 256` on in-vocabulary Tahoe compounds alongside `state tx preprocess_train --num_hvgs 2000` + `hvg_plus_surfaceome_union.yaml` in [`modal_run_state.py`](modal_run_state.py).
3. **Cloud Safety & Incremental Checkpoints:**
   Enforces a hard `3600s` (1 hour) timeout ceiling (`timeout=3600` on Modal; `--max-run-duration=3600s --instance-termination-action=DELETE` on GCP Compute Engine) and writes every `.npy` shard incrementally to persistent storage.

---

## Cloud Invocation (Windows PowerShell)

### Option A — Ephemeral GCP NVIDIA L4 VM (`gcp_state_startup.sh`)
```powershell
gcloud compute instances create persister-arc-l4 `
  --project=scbasecount-505915 `
  --zone=asia-east1-b `
  --machine-type=g2-standard-16 `
  --accelerator=type=nvidia-l4,count=1 `
  --image-family=ubuntu-accelerator-2204-amd64-with-nvidia-580 `
  --image-project=ubuntu-os-accelerator-images `
  --boot-disk-size=150GB `
  --boot-disk-type=pd-balanced `
  --maintenance-policy=TERMINATE `
  --max-run-duration=3600s `
  --instance-termination-action=DELETE `
  --scopes=https://www.googleapis.com/auth/cloud-platform `
  --metadata-from-file=startup-script=runners/plugin_arc_state/gcp_state_startup.sh `
  --quiet
```

### Option B — Modal Serverless GPU (`modal_run_state.py`)
```powershell
modal run runners/plugin_arc_state/modal_run_state.py `
  --dataset-id tier2_gse229617_reh_evercode_drug_screen `
  --set-size 256 `
  --gpu A100-80GB
```
