# Beginner-Friendly Remote Cloud GPU Walkthrough (`PersisterBench`)

If you have never run machine learning models on cloud GPUs before—don't worry! This guide walks you through everything step by step from **Windows PowerShell**, with **zero Linux setup, zero Docker Desktop, zero SSH keys, and built-in billing guardrails** so you cannot accidentally leave a GPU running.

---

## 1. Why We Run Remotely (Instead of on Your Windows PC)

Trying to run modern single-cell foundation models locally on a Windows laptop or desktop hits three immediate walls:

1. **RAM Freezes (`10–50 GB` `.h5ad` Matrices):** Real single-cell pharmacology datasets hold tens or hundreds of thousands of cells × 20,000 genes. Unpacking one `.h5ad` shard into local RAM will max out Windows memory and freeze your PC.
2. **GPU Memory & Linux-Only CUDA Kernels:**
   - `google/cellgemma-e4b` (~8B effective parameters generating 16 × 8,192-token gene rollouts),
   - `tahoebio/Tahoe-x1` (3B transformer requiring NVIDIA Ampere/Hopper CUDA 12.1+ `flash-attn` and `mosaicml-composer`), and
   - `ArcInstitute/state` (bidirectional set-transformer over 256–512 cells at once)
   each require **40–80 GB of high-bandwidth server GPU VRAM** (`A100-80GB` or `L40S`) on Linux.
3. **Conflicting Python Dependencies:** `CellGemma`, `Tahoe-x1`, and `Arc STATE` require incompatible versions of PyTorch, Transformers, and FlashAttention—plus `Arc STATE` carries a non-commercial academic license that must stay strictly separated from our Apache-2.0 core repository.

### How Modal Solves All Three in 15 Seconds
[**Modal**](https://modal.com) lets you stay inside your normal **Windows PowerShell** terminal:
- When you type `modal run ...`, Modal spins up a fresh Linux `A100-80GB` or `L40S` GPU container in the cloud in ~15 seconds.
- Each model (`cellgemma`, `tahoex1`, `plugin_arc_state`) runs inside its own isolated cloud container and reads/writes data on a persistent cloud drive called a **Modal Volume** (`persister-bench-data`, mounted at `/vol/persister_bench`).
- Modal bills **by the exact second** a GPU is actively computing and shuts down to **\$0.00/hour** the instant your script finishes.

---

## 2. 5-Minute One-Time Setup on Windows PowerShell

Open **Windows PowerShell** in the `persister bench` project folder:

```powershell
cd "C:\Users\SamWo\Desktop\projects\gemini projects\persister bench"

# Make sure `uv` and `uv tool` scripts are on your PowerShell PATH for this session:
$env:PATH = "C:\Users\SamWo\AppData\Local\Programs\Python\Python313\Scripts;$env:USERPROFILE\.local\bin;$env:PATH"
```

### Step A — Install the Modal CLI
```powershell
uv tool install modal
```

### Step B — Sign In via Your Browser (Includes \$30/Month Free Starter Credits)
```powershell
modal setup
```
- A browser tab will open asking you to sign in with GitHub or Google.
- Click **Authorize** and return to PowerShell.
- Modal accounts include **\$30/month in free compute credits**—our entire first Tier-2 benchmark smoke test costs **under \$2 total**, so you will not pay anything out of pocket to test the full pipeline!

### Step C — (Optional) Connect Hugging Face or Cloudflare R2 Secrets
1. **Hugging Face Token (only needed if `google/cellgemma-e4b` weights are gated on Hugging Face):**
   Accept the model license on `https://huggingface.co/google/cellgemma-e4b`, create a Read-only token at `https://huggingface.co/settings/tokens`, and save it once in Modal:
   ```powershell
   modal secret create huggingface-secret HF_TOKEN=hf_your_token_here
   ```
   *(When saved, simply add `--hf-secret-name huggingface-secret` to any `modal run` command below.)*

2. **Cloudflare R2 Object Storage (optional backup off Modal Volumes):**
   Your cloud files are already saved persistently on the `persister-bench-data` Modal Volume at no extra setup cost. If you ever want to mirror `.npy` / `.parquet` files to an external Cloudflare R2 S3 bucket:
   ```powershell
   modal secret create r2-credentials `
     R2_ENDPOINT_URL=https://<account_id>.r2.cloudflarestorage.com `
     R2_BUCKET_NAME=persister-bench-data `
     R2_ACCESS_KEY_ID=<key_id> `
     R2_SECRET_ACCESS_KEY=<secret_key>
   ```

---

## 3. Built-In Safety & Cost Guardrails

Every single cloud script in `PersisterBench` has three automatic protections baked in (and verified by `tests/test_m3_runners_hygiene.py`):

1. **Hard 1-Hour Billing Ceiling (`timeout=3600`):**
   Every `@app.function(..., timeout=3600)` has a strict 60-minute wall-clock limit. Even if a network download stalls or a model hangs, Modal forcibly terminates the GPU after 1 hour (~2.50 USD max on an `A100-80GB`). Nothing can ever run overnight by accident.
2. **Incremental Shard Checkpointing + `volume.commit()`:**
   After **every single drug condition / subcluster** (`CellGemma`, `Arc STATE`) or **every 2,048-cell batch chunk** (`Tahoe-x1`), the runner writes an atomic `.npy` + `.done.json` checkpoint to `/vol/persister_bench/checkpoints/` and commits the cloud volume immediately.
   - If your laptop goes to sleep, your Wi-Fi drops, or a cloud GPU is preempted, **just run the exact same command again**—it automatically skips completed shards and finishes only what remains!
3. **Zero Large Files on Your Local Windows Drive:**
   Multi-gigabyte `.h5ad` datasets stay safely inside `/vol/persister_bench` in the cloud. Your Windows laptop only downloads tiny summary `.parquet` leaderboards (a few kilobytes).

---

## 4. Your First End-to-End Tier-2 Smoke Test (4 Copy-Paste Commands)

We recommend starting with **`tier2_gse229617_reh_evercode_drug_screen`** (Parse Evercode oncology drug screen across 5 small molecules at $\text{SI}_{50}$ doses; **~18,000 cells**, strict unseen accession across all three foundation models, **< \$2 total GPU cost**).

### Command 1 — Preview Locally (\$0), Then Ingest & Harmonize in the Cloud
First, run a fast local dry-run check (takes 1 second on Windows, downloads zero large files, verifies leakage audit tags):

```powershell
uv run python scripts/cloud_ingest.py --dataset-id tier2_gse229617_reh_evercode_drug_screen --dry-run
```

Once the dry-run plan looks good, execute the download, HGNC symbol harmonization, and `schema.py` validation remotely onto your `persister-bench-data` Modal Volume:

```powershell
modal run scripts/cloud_ingest.py --dataset-id tier2_gse229617_reh_evercode_drug_screen
```

---

### Command 2 — Run the Isolated Foundation Model Runners on Cloud GPUs
Each command launches an isolated cloud GPU container, saves incremental checkpoints to `/vol/persister_bench`, and shuts down automatically to \$0 when done:

```powershell
# (2a) CellGemma-E4B (Apache-2.0): Subcluster-Mixture + Zero-Shot (16 rollouts, temp=0.7)
modal run runners/cellgemma/modal_infer.py `
  --dataset-id tier2_gse229617_reh_evercode_drug_screen `
  --mode subcluster_mixture `
  --active-decoder-name tahoe

modal run runners/cellgemma/modal_infer.py `
  --dataset-id tier2_gse229617_reh_evercode_drug_screen `
  --mode pseudobulk `
  --active-decoder-name tahoe

# (2b) Tahoe-x1 3B (Apache-2.0): Dense cell (X_tahoex1) & gene (G_tahoex1) embeddings
modal run runners/tahoex1/modal_extract_embeddings.py `
  --dataset-id tier2_gse229617_reh_evercode_drug_screen

# (2c) [Optional Academic Non-Commercial Plugin] Arc STATE set-transformer (256-cell sets)
modal run runners/plugin_arc_state/modal_run_state.py `
  --dataset-id tier2_gse229617_reh_evercode_drug_screen `
  --set-size 256
```
*(Tip: If `google/cellgemma-e4b` required a Hugging Face token in Step 2C, append `--hf-secret-name huggingface-secret` to the `cellgemma` command.)*

---

### Command 3 — Score Models Against All 3 Mandatory Baselines
Compute the complete 3-pillar benchmark (`cell-eval` replicate-calibrated accuracy, bimodal persister distributional fidelity, and `Surfaceome Precision@K` / `Resistance Escape AUROC` with 95% bootstrap confidence intervals) comparing the foundation models directly against **`Identity (No-Change)`**, **`Global Mean-Shift`**, and **`Linear Ridge`**:

```powershell
modal run scripts/run_benchmark.py --dataset-id tier2_gse229617_reh_evercode_drug_screen
```

---

### Command 4 — Download ONLY the Lightweight `.parquet` Leaderboard to Windows
Never download raw multi-gigabyte `.h5ad` files! Pull down just the tiny kilobyte-sized `.parquet` leaderboard table (and optional compact `.npy` prediction summaries) to `./results/` and inspect it right in PowerShell:

```powershell
modal volume get persister-bench-data results/tier2_gse229617_reh_evercode_drug_screen/leaderboard.parquet ./results/

uv run python -c "import polars as pl; pl.Config.set_tbl_cols(12); print(pl.read_parquet('results/leaderboard.parquet'))"
```

---

## 5. When to Use SkyPilot (`runners/tahoex1/skypilot_tahoex1.yaml`) Instead of Modal

Stick with **Modal** unless you already have **university/academic cloud credits** on AWS or Google Cloud, or dedicated GPU accounts on **RunPod** or **Lambda Labs**.

If you want to burn existing cloud credits on those providers instead of Modal, [`runners/tahoex1/skypilot_tahoex1.yaml`](../runners/tahoex1/skypilot_tahoex1.yaml) runs the exact same `ghcr.io/tahoebio/tahoe-x1:latest` container with identical safety rails:
- `use_spot: true` (~60–70% cheaper spot GPUs across `A100-80GB`, `L40S`, or `H100`),
- `timeout --signal=TERM 3600` (hard 1-hour execution ceiling),
- `autostop: {idle_minutes: 10, down: true}` paired with `--autodown` so the cloud VM terminates and deletes itself automatically after finishing:

```powershell
sky launch --autodown -c pb-tahoex1 runners/tahoex1/skypilot_tahoex1.yaml `
  --env DATASET_ID=tier2_gse229617_reh_evercode_drug_screen
```

---

## 6. Handy PowerShell Commands & Troubleshooting

| What you want to check | PowerShell command |
| :--- | :--- |
| Check what files are stored on your cloud volume | `modal volume ls persister-bench-data` |
| See if any cloud GPU job is currently running | `modal app list` |
| Stop a running cloud job early | `modal app stop <app-id>` |
| Fix `"modal is not recognized"` in a new PowerShell tab | `$env:PATH = "$env:USERPROFILE\.local\bin;C:\Users\SamWo\AppData\Local\Programs\Python\Python313\Scripts;$env:PATH"` |
