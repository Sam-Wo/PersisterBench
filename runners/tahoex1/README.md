# Isolated Tahoe-x1 Runner (`runners/tahoex1/`)

**License:** Apache-2.0
**Model:** `tahoebio/Tahoe-x1` (`model_size="3b"`, 266M-cell masked-language-modeling foundation transformer)
**Container Image:** `ghcr.io/tahoebio/tahoe-x1:latest` (NVIDIA Ampere `A100-80GB`/`L40S` or Hopper `H100`, CUDA 12.1+)
**Dependency Boundary:** `mosaicml-composer`, `llm-foundry`, and `flash-attn` stay strictly inside `ghcr.io/tahoebio/tahoe-x1:latest`—never in the root `persister_bench` environment.

---

## Cloud Execution Options

### Option A — Serverless Modal GPU (Recommended for Windows PowerShell)

```powershell
modal run runners/tahoex1/modal_extract_embeddings.py `
  --dataset-id tier2_gse229617_reh_evercode_drug_screen `
  --chunk-size 2048 `
  --batch-size 64 `
  --gpu A100-80GB
```

### Option B — SkyPilot Spot GPU (`--autodown` + R2/GCS Bucket Mount)

```powershell
sky launch --autodown -c pb-tahoex1 runners/tahoex1/skypilot_tahoex1.yaml `
  --env DATASET_ID=tier2_gse229617_reh_evercode_drug_screen
```

Both paths enforce a hard **1-hour timeout (`3600` seconds)** and checkpoint bounded cell chunks (`chunk_00000000_00002048.cell_emb.npy` + `.gene_emb.npy` + `.done.json`) incrementally to `/vol/persister_bench/checkpoints/tahoex1/<dataset_id>/` with immediate `volume.commit()` so spot preemptions resume cleanly without losing completed work.

---

## Output Artifact Layout & Transition Head Wiring (`SPEC.md` §5.4)

Upon completion, [`modal_extract_embeddings.py`](modal_extract_embeddings.py) writes consolidated embeddings to `/vol/persister_bench/embeddings/tahoex1/<dataset_id>/`:

| Artifact | Shape | AnnData Slot | Purpose |
| :--- | :--- | :--- | :--- |
| `X_tahoex1.npy` | `(n_obs, d_model)` `float32` | `adata.obsm["X_tahoex1"]` | Dense per-cell contextual representations |
| `G_tahoex1.npy` | `(n_vars, d_model)` `float32` | `adata.varm["G_tahoex1"]` | Dense HGNC gene representations for expression decoding |
| `obs_index.parquet` | `n_obs` rows | `adata.obs` join key | Aligns rows with `sample_id`, `drug_smiles`, `concentration_um`, and `leakage_status` |

### Feeding Embeddings into `persister_bench.adapters.tahoex1_heads`

1. **`TahoeX1RidgeHead` (Linear Latent Transition Probe):**
   Concatenates `[z_cell_control || Morgan_FP_2048d || log10(concentration_uM)]` strictly on training splits to fit `TahoeX1RidgeHead(alpha=10.0).fit(x_train, z_treated_train)`, predicts $\hat{z}_{\text{treated}}$, and projects back to `log1p` gene space via `G_tahoex1.npy` / a training-only linear decoder.
2. **`TahoeX1ConditionalFlowMatchingHead` (Optimal Transport / Conditional Flow-Matching):**
   Learns a time-dependent velocity field $v_\theta(z_t, t \mid \text{drug\_fp}, \text{dose})$ transporting untreated control cell distributions $z_0 \sim p(z_{\text{control}})$ to treated populations $z_1 \sim p(z_{\text{treated}})$ along mini-batch Optimal Transport couplings, preserving rare bimodal persister tails before decoding to `log1p` expression.
