# SPEC.md — PersisterBench: Single-Cell Pharmacology & Clinical Escape Benchmark

## 1. Scientific Objective & Core Hypothesis
Modern virtual-cell foundation models use fundamentally different inductive biases to predict drug response:
1. **CellGemma (`google/cellgemma-e4b`)**: Pseudobulks raw counts, ranks the top 1,000 expressed protein-coding HGNC genes, conditions on a dataset-wide `Mean Global prediction`, autoregressively generates residual `+/-GENE` shift tokens (`temperature=0.7`), and maps back to continuous expression via an assay-specific `ExpressionDecoder`.
2. **Arc STATE (`arc-state`)**: Embeds individual cells (`SE`) and applies bidirectional set-attention across sets of cells (`ST`) to predict population-level distribution transitions (`X_hvg` or full space).
3. **Tahoe-x1 (`tahoebio/Tahoe-x1`, 3B)**: Masked-language-modeling transformer trained on 266M profiles (Tahoe-100M, CELLxGENE, scBaseCount) producing dense cell (`adata.obsm`) and gene (`adata.varm`) embeddings via MosaicML Composer + FlashAttention.

**Central Benchmark Question:**
When targeted oncology drugs eradicate 90–95% of sensitive cells while selecting for a rare (less than 5–10%) **drug-tolerant persister (DTP)** subpopulation—or when transferring from *in vitro* split-pool cell lines to *in vivo* 10x Genomics clinical tumor biopsies—do pseudobulked gene-sentence models collapse onto the dying population average and fail cross-assay decoding, and can **subcluster-conditioned cell-sentence ensembles**, **few-shot decoder alignment**, or **set-transformers** recover actionable surfaceome and resistance escape signals?

---

## 2. Repository Layout & Environment Isolation
Because `CellGemma` (Gemma 4 / `transformers`), `Arc STATE` (`uv` / Hydra / PyTorch Lightning), and `Tahoe-x1` (`mosaicml-composer` / `llm-foundry` / `flash-attn` on CUDA 12.1+) have conflicting dependency trees, runners MUST remain isolated via dedicated `uv` environments or containers, communicating strictly through standardized `.h5ad` and `.parquet` artifacts.

```text
persister-bench/
├── AGENTS.md                        # Always-on Antigravity workspace guardrails
├── SPEC.md                          # Master technical & scientific specification
├── pyproject.toml                   # Core harness ONLY (scanpy, anndata, polars, duckdb, cell-eval, pytest)
├── configs/
│   ├── datasets.yaml                # Tier 1–3 accession manifests & leakage tags
│   ├── gene_panels.yaml             # Curated Surfaceome (SURFY/HPA), ABC efflux & bypass modules
│   └── splits/                      # Deterministic JSON/TOML train/calibration/test splits
├── fixtures/
│   └── mock_50cells_200genes.h5ad   # Synthetic unit-test AnnData (ONLY file agents may load locally)
├── src/persister_bench/
│   ├── schema.py                    # AnnData & Parquet contract validator
│   ├── harmonize.py                 # HGNC symbol mapping, protein-coding filter, malignant isolation
│   ├── baselines/                   # Identity, Global Mean-Shift, and Ridge/Morgan-FP baselines
│   ├── adapters/
│   │   ├── cellgemma_prep.py        # Prompt formatter & subcluster-mixture builder (Apache-2.0)
│   │   └── tahoex1_heads.py         # Ridge & Conditional Flow-Matching / OT heads over Tx1 embeddings
│   └── metrics/
│       ├── wrapper_celleval.py      # Arc cell-eval noise-corrected DE & Pearson-delta wrapper
│       ├── distributional.py        # Energy distance, MMD, Wasserstein-2 & bimodal tail recall
│       └── pharmacology.py          # Surfaceome@K, ABC-efflux sensitivity, bypass enrichment
├── runners/                         # Isolated per-model execution environments
│   ├── cellgemma/                   # pyproject.toml (transformers, accelerate) + modal/TRC scripts
│   ├── tahoex1/                     # Dockerfile (ghcr.io/tahoebio/tahoe-x1:latest) + predict_embeddings
│   └── plugin_arc_state/            # ISOLATED optional plugin (non-commercial license boundary)
└── tests/                           # Fast pytest suite running strictly against fixtures/
```

---

## 3. Canonical Data Contract (`AnnData` Schema)
Every dataset entering `data/processed/*.h5ad` MUST pass `src/persister_bench/schema.py` validation before any baseline or model runs:

* **`adata.X`**: Raw integer UMI counts (`scipy.sparse.csr_matrix`, `int32` or `float32` holding non-negative integers). Never store pre-logged values in `.X`.
* **`adata.layers["log1p_norm"]`**: Library-size normalized (`target_sum=1e4`) and `log1p`-transformed float32 counts.
* **`adata.var`** (indexed by uppercase **HGNC approved symbol**):
  * `ensembl_id` (`str`), `is_protein_coding` (`bool`), `in_cellgemma_vocab` (`bool`), `is_surfaceome` (`bool`), `is_efflux_or_bypass` (`bool`).
* **`adata.obs`**:
  * `dataset_id` (`str`), `tier` (`"tier1_dtp" | "tier2_tahoe_holdout" | "tier3_clinical_biopsy"`).
  * `leakage_status` (`"strict_unseen_accession" | "unseen_drug_cell_combo" | "seen_calibration_only"`).
  * `sample_id` (`str`), `patient_or_line_id` (`str`), `assay_chemistry` (`"parse_evercode" | "10x_3p_v3" | "10x_5p" | "smartseq2"`).
  * `is_malignant_confirmed` (`bool` — mandatory `True` for Tier 3 clinical tumor cells via `CopyKAT`/`inferCNV` aneuploidy filtering so microenvironment shifts do not masquerade as tumor transcriptional response).
  * `perturbation_type` (`"control" | "small_molecule" | "genetic" | "clinical_regimen" | "combination"`).
  * `drug_name` (`str`), `drug_smiles` (`str` canonical RDKit isomeric SMILES, or `""` if non-chemical), `concentration_um` (`float`, `0.0` for control), `duration_hours` (`float`).
  * `baseline_subcluster` (`str` — Leiden cluster ID assigned on matched untreated controls for subcluster-conditioned rollouts).

---

## 4. Three-Tier Dataset Architecture & Leakage Audit Protocol
Before finalizing `configs/datasets.yaml`, cross-check every accession against the training manifests of `CellGemma` (>564M cells), `Arc STATE` (167M+ observational + perturbation cells), and `Tahoe-x1` (266M cells: CELLxGENE, scBaseCount, Tahoe-100M).

1. **Tier 1 — Clonal & Bimodal Persister Time-Courses (*In Vitro*):**
   * *Purpose:* Test whether models capture rare (<5–10%) surviving persisters vs. collapsing onto the 90% dying bulk.
   * *Targets:* Lineage-barcoded or time-resolved scRNA-seq across untreated baseline, acute stress (24–72h), and DTP window (Day 7–14), such as osimertinib-treated *EGFR*-mutant NSCLC (PC9 barcoded time courses) and targeted-therapy melanoma/TNBC persister trajectories.
2. **Tier 2 — Stratified Chemical & Dose Holdouts (*In Vitro*):**
   * *Purpose:* Test dose-dependent surfaceome induction and efflux upregulation across diverse SMILES structures.
   * *Targets:* Strict compound-holdout and cell-line-holdout splits from `Tahoe-100M` + post-cutoff 2025/2026 chemical perturbation screens.
3. **Tier 3 — Paired Pre- vs. On-Treatment Clinical Biopsies (*In Vivo*):**
   * *Purpose:* Quantify the *in vitro*-to-patient domain and chemistry cliff (`Parse Evercode` $\to$ `10x` / `Smart-seq2`), comparing zero-shot vs. few-shot `ExpressionDecoder` alignment.
   * *Targets:* Confirmed malignant epithelial subsets from paired residual-disease human biopsies (e.g., *EGFR*-TKI NSCLC residual disease vs. progression, targeted/chemo breast & GI paired biopsies, audited for training-manifest overlap).

---

## 5. Exact Model Implementation Specifications

### 5.1 Mandatory Null & Linear Baselines (`src/persister_bench/baselines/`)
Every evaluation table MUST report these three baselines first:
1. **Identity (`No-Change`):** $\hat{Y} = X_{\text{control}}$.
2. **Global Mean-Shift:** $\hat{Y} = \max(0, X_{\text{control}} + \bar{\Delta}_{\text{pert}})$ computed strictly on training splits.
3. **Linear / Ridge Context Probe:** Ridge regression predicting $\Delta X$ from `[control PCA (128d) || RDKit Morgan FP (2048d, r=2) || log10(concentration_uM)]`.

### 5.2 `google/cellgemma-e4b` Runner (`runners/cellgemma/`)
Follow the model card invariants strictly to prevent silent prediction collapse:
* **Preprocessing:** Subset to `is_protein_coding == True` with uppercase HGNC symbols. Compute pseudobulk raw counts (either whole-sample in Mode A, or per `baseline_subcluster` in Mode B), library-size normalize, and `log1p`.
* **Ranking:** `Source:` = top 1,000 genes with expression greater than 0, ordered highest to lowest. `Mean Global prediction:` = top 1,000 genes of `max(0, control + mean_delta_global)` using the `mean_delta_global.json` paired with the active `ExpressionDecoder`.
* **Exact Prompt Formatting:**
  * Non-conversational Gemma 4 turn wrapper: `<|turn>user\n{prompt}\n<|turn>model\n`.
  * Tokenize with `add_special_tokens=False` (avoid duplicate `<bos>`).
  * Never inject a system prompt, `<|think|>` tag, or conversational instructions.
  * Strict section order: `preamble` (verbatim from `google/cellgemma-e4b` reference) $\to$ perturbation fields (`Drug name: ...`, `Drug SMILES: ...`, `Concentration: X uM`; or `Gene knockdown:` + `kg_sentences.json` entry) $\to$ `Source:` $\to$ `Mean Global prediction:` $\to$ `Target:`.
* **Sampling:** `do_sample=True`, `temperature=0.7`, `max_new_tokens=8192`. Run $N=16$ stochastic rollouts per condition/subcluster to estimate posterior distribution variance.
* **Experimental Arms:**
  * `CellGemma-Pseudobulk-ZeroShot`: Standard whole-sample pseudobulk + stock `tahoe` decoder.
  * `CellGemma-Subcluster-Mixture`: Separate prompts per Leiden baseline subcluster + Monte Carlo sampling to reconstruct bimodal survivor tails.
  * `CellGemma-FewShot-Aligned`: Retrain/calibrate only the lightweight `ExpressionDecoder` on 3–5 held-in 10x Genomics clinical control/treated pairs while keeping the 8B (`E4B`) transformer frozen.

### 5.3 `ArcInstitute/state` Optional Plugin (`runners/plugin_arc_state/`)
* **License Boundary:** Non-commercial academic weights. Isolate all `arc-state` imports inside `runners/plugin_arc_state/` behind a CLI/file boundary; core repo remains `Apache-2.0`.
* **Execution:** Install via `uv tool install arc-state`. Run `state tx preprocess_train --num_hvgs 2000` (storing `obsm["X_hvg"]`, plus a matched all-surfaceome gene union configuration) and `state tx infer` sampling sets of 256–512 baseline cells to evaluate set-level heterogeneity preservation.

### 5.4 `tahoebio/Tahoe-x1` Runner (`runners/tahoex1/`)
* **Hardware Requirement:** NVIDIA Ampere (`A100` / `L40S`) or Hopper (`H100`) GPU with CUDA 12.1+ inside `ghcr.io/tahoebio/tahoe-x1:latest`.
* **Execution:** Load `ComposerTX.from_hf(repo_id="tahoebio/Tahoe-x1", model_size="3b")` and extract cell/gene embeddings via `get_batch_embeddings(..., return_gene_embeddings=True)`.
* **Transition Heads:** Benchmark (a) Ridge transition head and (b) Conditional Flow-Matching (Optimal Transport) head mapping `(z_cell_control, drug_fp, dose) -> z_cell_treated -> decoded log1p expression`.

---

## 6. Evaluation Pillars & Decision Metrics
Output standardized `.parquet` leaderboards with bootstrap 95% confidence intervals across biological replicates/donors:
1. **Global Replicate-Calibrated Accuracy (`cell-eval`):** Noise-corrected Pearson $\Delta$, MSE, and directional differentially expressed gene (DEG) recall normalized by inter-replicate ceiling.
2. **Subclonal & Persister Tail Fidelity (`distributional.py`):**
   * *MMD (RBF kernel)* and *sliced Wasserstein-2 distance* in top-50 PC + DTP-signature space between predicted and true single-cell distributions.
   * *Persister Recall@5%:* Fraction of true DTP marker upregulation (diapause, EMT, slow-cycling checkpoints) recovered when persisted cells constitute $\le 10\%$ of the population.
3. **Translational Pharmacology Utility (`pharmacology.py`):**
   * *Surfaceome Precision@K ($K \in \{10, 25, 50\}$):* Precision in nominating true drug-upregulated surface antigens (for sequential ADC/bispecific design).
   * *Resistance Escape AUROC:* Binary classification accuracy on clinically actionable ABC efflux (*ABCB1*, *ABCG2*, *ABCC1*) and RTK/MAPK bypass induction.

---

## 7. Phased Milestone Verification
* **M1 (Foundation & Fixtures):** `schema.py`, `mock_50cells_200genes.h5ad` generator, unit-tested null baselines, and `CellGemma` prompt-string unit tests verifying exact token boundaries (`add_special_tokens=False`).
* **M2 (Data & Leakage Audit):** Verified `configs/datasets.yaml` with accession cross-checks + reproducible download/harmonization scripts writing validated `.h5ad` files to object storage (R2/GCS).
* **M3 (Isolated Cloud Runners):** Containerized/Modal/SkyPilot runners for `CellGemma-E4B`, `STATE`, and `Tahoe-x1-3B` verified end-to-end on one Tier-2 shard.
* **M4 (Full Sweep & Methods Ablations):** Execute Tier 1–3 zero-shot sweeps + `CellGemma-Subcluster-Mixture` and `FewShot-Decoder` ablations; emit final paper figures and Hugging Face benchmark dataset card.