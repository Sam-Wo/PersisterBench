---
license: apache-2.0
task_categories:
  - tabular-regression
  - feature-extraction
  - zero-shot-classification
tags:
  - biology
  - single-cell
  - scrna-seq
  - pharmacology
  - drug-tolerant-persisters
  - oncology
  - perturbation-prediction
  - virtual-cell
pretty_name: "PersisterBench: Single-Cell Pharmacology & Clinical Escape Benchmark"
size_categories:
  - 1M<n<10M
configs:
  - config_name: leaderboards
    data_files:
      - split: test
        path: "leaderboards/*.parquet"
  - config_name: tier1_dtp
    data_files:
      - split: test
        path: "processed/tier1_*.h5ad"
  - config_name: tier2_tahoe_holdout
    data_files:
      - split: test
        path: "processed/tier2_*.h5ad"
  - config_name: tier3_clinical_biopsy
    data_files:
      - split: test
        path: "processed/tier3_*.h5ad"
---

# PersisterBench: Single-Cell Pharmacology & Clinical Escape Benchmark

**PersisterBench** evaluates whether modern virtual-cell foundation models accurately recover rare ($\le 5\text{--}10\%$) **drug-tolerant persister (DTP)** survivor subpopulations, cross-assay clinical tumor transitions (`Parse Evercode` $\to$ `10x Genomics` / `Smart-seq2`), and actionable pharmacology targets (drug-upregulated surfaceome antigens for sequential ADC/bispecific therapy and ABC-efflux / RTK-bypass escape programs).

---

## 1. Motivation & Core Scientific Finding

When targeted oncology drugs eradicate 90–95% of sensitive tumor cells while selecting for a rare persister subclone, standard pseudobulk correlation metrics (`Pearson` $\Delta$ / `R²`) suffer from two severe failure modes:

1. **The Systemic Stress Paradox:** Generic cytotoxic/stress responses shared across unrelated training compounds allow a non-chemical `Global Mean-Shift` baseline to score $>0.85\text{--}0.91$ `Pearson` $\Delta$ on unseen drugs without predicting compound-specific biology.
2. **Pseudobulk Variance Collapse & Hyperspherical Drift:** Autoregressive gene-sentence models (`google/cellgemma-e4b`) achieve low average reconstruction error (`MSE`) on whole-sample pseudobulk, yet collapse single-cell dispersion onto centroid point masses (`Persister Recall@5% = 0.00` in standard Mode A on clonal osimertinib DTPs). Meanwhile, unprojected Euclidean ODE integration over L2-normalized foundation-model embeddings (`tahoebio/Tahoe-x1`, $\|\mathbf{z}\|_2 = 1$) drifts radially off the unit hypersphere during multi-drug extrapolation. Conditioning prompts on zero-leakage control subclusters (`CellGemma-Subcluster-Mixture`), calibrating lightweight cross-assay decoders on disjoint clinical pairs (`CellGemma-FewShot-Aligned`), and projecting Optimal Transport flow-matching velocities onto the hyperspherical tangent bundle with geodesic retraction (`Tahoe-x1-3B-Spherical-OT-CFM`) resolve these complementary failure modes.

---

## 2. Three-Tier Architecture & Foundation-Model Leakage Audit

Every accession in `configs/datasets.yaml` (17 cohorts across 3 tiers) was audited against the published pretraining and perturbation fine-tuning manifests of **`google/cellgemma-e4b`** (>564M cells + 10 perturbation decoders), **`ArcInstitute/state`** (`SE-167M-Human` + `ST` perturbation), and **`tahoebio/Tahoe-x1`** (266M profiles: `Tahoe-100M`, `Arc scBaseCount` 2025-02-25 NCBI SRA 10x freeze, and `CZ CELLxGENE`).

> **Zero Silent Leakage Rule:** Any accession whose raw 10x Genomics FASTQs appeared in public NCBI SRA prior to `2025-02-25` (`scBaseCount` crawl cutoff) or in `CZ CELLxGENE` / `TISCH2` is **never** tagged `strict_unseen_accession`—even if absent from supervised perturbation splits—and is strictly quarantined as `seen_calibration_only` (excluded from primary zero-shot/holdout leaderboards).

| Tier | Biological Regime | Primary `strict_unseen` / `unseen_combo` Cohorts | Quarantined `seen_calibration_only` Cohorts |
| :--- | :--- | :--- | :--- |
| **Tier 1 (`tier1_dtp`)** | Clonal & bimodal *in vitro* DTP time-courses (`10x_3p_v3`) | `GSE324655` (BRAF melanoma ClonMapper, 2026), `GSE302284` (EGFR NSCLC osimertinib TROP2 DTPs, 2025), `GSE291678` (TNBC ClonMapper doxorubicin, 2025), `GSE299589` (melanoma DTP states, 2025) | `GSE150949` (PC9 Watermelon, 2021), `GSE233622` (WM989 FateMap, 2023) |
| **Tier 2 (`tier2_tahoe_holdout`)** | Stratified chemical & dose holdouts (`parse_evercode`, `10x_3p_v3`) | `GSE229617` (Reh B-ALL Parse Evercode oncology screen), `figshare:10298696` (MIX-seq chemical arm), `GSE288761` (`Tahoe-100M` 5-line & quarantined SMILES OOD intersections) | `GSE223779` (ALK LUAD organoid TKI, 2024) |
| **Tier 3 (`tier3_clinical_biopsy`)** | Malignant-gated paired pre/on-treatment human tumor biopsies (`10x_3p_v3`, `10x_5p`, `smartseq2`) | `GSE266919` (44-pt TNBC paired biopsies, 2025), `SCP2079` (23-pt BRAF-CRC Day 0/15 paired biopsies, dbGaP-restricted), `GSE116237` (Smart-seq2 human melanoma BRAF/MEK MRD trajectory) | `EGAS00001004809` (BioKey 10x 3'), `GSE246613` (Shiao TNBC 10x 5'), `PRJNA591860` (Maynard NSCLC Smart-seq2) |

---

## 3. Canonical Data Schema (`AnnData` & `Parquet`)

All processed single-cell shards (`processed/*.h5ad`) pass `persister_bench.schema.validate_anndata`:

- **`adata.X`**: Raw non-negative integer UMI/read counts (`scipy.sparse.csr_matrix`, `int32`).
- **`adata.layers["log1p_norm"]`**: Library-size normalized (`target_sum=1e4`) and `log1p`-transformed `float32` counts.
- **`adata.var`** *(indexed by uppercase approved HGNC symbol)*:
  - `ensembl_id` (`str`), `is_protein_coding` (`bool`), `in_cellgemma_vocab` (`bool`), `is_surfaceome` (`bool`), `is_efflux_or_bypass` (`bool`).
- **`adata.obs`**:
  - `dataset_id`, `tier`, `leakage_status`, `sample_id`, `patient_or_line_id`, `assay_chemistry`, `is_malignant_confirmed` (enforced `True` for all Tier 3 tumor evaluations via `CopyKAT`/`inferCNV` gating), `perturbation_type`, `drug_name`, `drug_smiles` (canonical RDKit isomeric SMILES), `concentration_um`, `duration_hours`, `baseline_subcluster` (zero-leakage control-PCA cluster ID).

All benchmark leaderboards (`leaderboards/*.parquet`) pass `persister_bench.schema.validate_leaderboard_parquet` with columns:
`dataset_id`, `tier`, `leakage_status`, `model_name`, `metric_name`, `metric_value`, `ci95_low`, `ci95_high`.

---

## 4. Evaluation Pillars & Mandatory Baselines

Every leaderboard table computes and displays **three mandatory baselines first** on the exact same cell splits:
1. **`Identity (No-Change)`**: $\hat{Y} = X_{\text{control}}$
2. **`Global Mean-Shift`**: $\hat{Y} = \max(0, X_{\text{control}} + \bar{\Delta}_{\text{train}})$
3. **`Linear Ridge`**: Ridge probe over `[Control PCA (128d) || RDKit Morgan FP (2048d, r=2) || log10(concentration_uM)]`

Models are scored across **11 metrics spanning 3 pillars** (with bootstrap 95% confidence intervals):
- **Pillar 1 — Replicate-Calibrated Mean Shift:** `pearson_delta`, `noise_corrected_pearson_delta`, `mse`, `directional_deg_recall`.
- **Pillar 2 — Subclonal & Persister Tail Fidelity:** `rbf_mmd` and `sliced_wasserstein2` in top-50 PC + DTP-marker subspace, plus `persister_recall_at_5pct`.
- **Pillar 3 — Translational Pharmacology Utility:** `surfaceome_precision_at_{10,25,50}` (SURFY/HPA surface antigens) and `resistance_escape_auroc` (ABC efflux & RTK/MAPK bypass induction).

---

## 5. Licensing & Dependency Firewall

- **Core Harness & Apache-2.0 Runners (`Apache-2.0`):** `src/persister_bench/`, `runners/cellgemma/` (`google/cellgemma-e4b`, Apache-2.0), `runners/tahoex1/` (`tahoebio/Tahoe-x1`, Apache-2.0), `configs/`, `scripts/`, and all benchmark evaluation code are licensed under **Apache-2.0**.
- **Isolated Non-Commercial Plugin Boundary:** `ArcInstitute/state` weights carry a non-commercial academic license. Zero `arc_state` code or dependencies exist in `persister_bench`; optional `STATE` runs are isolated inside `runners/plugin_arc_state/` across a strict `.h5ad` / `.npy` disk firewall.

<!-- M4_EMPIRICAL_RESULTS_START -->
## 6. Empirical Milestone 4 Multi-Tier Benchmark Results

Evaluated across **5 strictly unseen (`strict_unseen_accession`) cohorts and 10 perturbation conditions** spanning all **3 biological tiers**, **3 single-cell chemistries** (`10x_3p_v3`, `parse_evercode`, `smartseq2`), and **10 models/baselines**, with zero calibration-to-test cell, sample, or donor leakage:
- **Tier 1 (`tier1_dtp`, `10x_3p_v3`, 3 conditions across 2 cohorts):**
  - `GSE302284`: EGFR-mutant NSCLC osimertinib DTPs (`DFCI282` calibration $\to$ `PC9` unseen test line).
  - `GSE291678`: ClonMapper barcoded MDA-MB-231 TNBC multi-week survived doxorubicin persister clones (`250 nM` low-dose & `400 nM` high-dose survived persisters; disjoint `550 nM` 30h acute-stress calibration).
- **Tier 2 (`tier2_tahoe_holdout`, `parse_evercode` & `10x_3p_v3`, 5 conditions across 2 cohorts):**
  - `GSE229617` (`parse_evercode`): Reh B-ALL unseen compound holdouts (`fludarabine`, `imatinib`, `XRP44X`; disjoint `dexamethasone` calibration).
  - `figshare:10298696` (`MIX-seq`, `10x_3p_v3`): Pan-cancer 24-cell-line village unseen small-molecule holdouts (`trametinib` MEK inhibitor & `idasanutlin` MDM2 inhibitor at 24h; disjoint `navitoclax` + `bortezomib` calibration).
- **Tier 3 (`tier3_clinical_biopsy`, `smartseq2`, `is_malignant_confirmed == True`, 2 conditions):**
  - `GSE116237`: Human BRAF-V600E melanoma Minimal Residual Disease NCSC/SMC persisters (`T0` $\to$ `T28`) and on-treatment progression (`T0` $\to$ `Tres`; disjoint `T4` acute calibration).

### 6.1 Overall Macro-Average Across All 10 Unseen Conditions (5 Cohorts, Tiers 1–3)

| Model | `Pearson` $\Delta$ $\uparrow$ | `Noise-Corr` $r$ $\uparrow$ | `MSE` $\downarrow$ | `DEG Recall` $\uparrow$ | `RBF-MMD` $\downarrow$ | `Sliced W2` $\downarrow$ | `Persister@5%` $\uparrow$ | `Surf P@10` $\uparrow$ | `Escape AUROC` $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Identity (No-Change)** | `0.000` | `0.000` | `0.0080` | `0.000` | **`0.308`** | **`2.056`** | `0.633` | `0.000` | `0.500` |
| **Global Mean-Shift** | `0.420` | `0.435` | **`0.0062`** | `0.235` | `0.378` | `2.153` | `0.613` | `0.200` | `0.939` |
| **Linear Ridge** *(Morgan FP)* | `0.259` | `0.272` | `0.0083` | `0.180` | `0.335` | `2.143` | **`0.664`** | **`0.210`** | `0.946` |
| **CellGemma-Pseudobulk-ZeroShot** *(Mode A)* | `0.425` | `0.442` | `0.0074` | `0.205` | `0.675` | `3.532` | `0.104` | `0.160` | `0.932` |
| **CellGemma-Subcluster-Mixture** *(Mode B)* | `0.434` | `0.451` | `0.0070` | `0.245` | `0.601` | `2.978` | `0.179` | `0.170` | `0.932` |
| **CellGemma-FewShot-Aligned** *(Mode C)* | `0.466` | `0.486` | `0.0074` | `0.235` | `0.638` | `3.577` | `0.089` | `0.190` | `0.939` |
| **CellGemma-Subcluster-FewShot** *(Mode B+C)* | `0.473` | `0.493` | `0.0073` | **`0.260`** | `0.572` | `3.000` | `0.162` | `0.200` | `0.939` |
| **Tahoe-x1-3B-Ridge** | `0.495` | `0.518` | `0.0076` | `0.210` | `0.674` | `3.606` | `0.073` | `0.150` | **`0.986`** |
| **Tahoe-x1-3B-OT-CFM** *(Euclidean)* | `-0.021` | `-0.016` | `0.4038` | `0.150` | `0.512` | `10.320` | `0.532` | `0.140` | **`0.986`** |
| **Tahoe-x1-3B-Spherical-OT-CFM** *(Tangent)* | **`0.506`** | **`0.530`** | `0.0071` | `0.250` | `0.504` | `2.572` | `0.219` | `0.170` | **`0.986`** |

### 6.2 Per-Tier Highlights & Methods Ablation Findings
1. **Spherical Tangent Projection Fixes Multi-Drug Flow Matching on $\mathbb{S}^{2559}$ (`Tahoe-x1-3B-Spherical-OT-CFM`):**
   - Projecting ODE velocity vectors onto the tangent hyperplane ($\mathbf{v}_{\perp} = \mathbf{v} - (\mathbf{v}^\top \hat{\mathbf{u}})\hat{\mathbf{u}}$) and retracting onto $\|\mathbf{z}\|_2 = 1$ at each RK2 substep flipped Tier-2 `Pearson` $\Delta$ from **`-0.476` to `+0.570`** (`noise-corrected = 0.594`), slashed Tier-2 `MSE` **133$\times$** (`0.7985` $\to$ **`0.00598`**, the **#1 lowest Tier-2 `MSE` across all models and baselines**), cut `Sliced W2` **8.2$\times$** (`17.82` $\to$ `2.160`), and achieved the **#1 single-cell distributional fidelity across all models and baselines on `fludarabine`** (`RBF-MMD = 0.444` vs. `0.510` best baseline; `Sliced W2 = 3.215` vs. `3.791` best baseline).
2. **Orthogonal-Mechanism Chemical Holdouts (`MIX-seq` Pan-Cancer Cell Village, `10x_3p_v3`):**
   - When calibration drugs (`navitoclax`, `bortezomib`) act via orthogonal pathways to held-out test drugs (`trametinib` MEK inhibitor, `idasanutlin` MDM2 inhibitor), `Global Mean-Shift` and `Linear Ridge` collapse to **`Pearson` $\Delta \approx 0.00`** (`-0.001` / `+0.003` and `+0.011` / `-0.055`), whereas **`Tahoe-x1-3B-Spherical-OT-CFM`** (`+0.329` / `+0.292`) and **`CellGemma-Subcluster-FewShot`** (`+0.322` / `+0.250`) transfer genuine pathway-specific responses.
3. **Acute Cytotoxic Shock vs. Multi-Week Clonal Persister Relaxation (`GSE302284` & `GSE291678` Tier 1):**
   - On `GSE302284` EGFR-NSCLC osimertinib DTPs (`DFCI282` $\to$ `PC9`), `CellGemma-Subcluster-FewShot` (`Mode B+C`) jumped `Persister Recall@5%` from `0.000` (`Mode A`) to **`0.500`**, lifted `Surfaceome P@10` from `0.20` to **`0.30`**, and cut `RBF-MMD` from `0.699` to **`0.559`**.
   - On `GSE291678` ClonMapper TNBC doxorubicin persisters, multi-week survived clones (`250 nM`, `400 nM`) relax back toward a quiescent baseline-like transcriptome (`Identity MSE = 0.00076–0.00349`) largely orthogonal to 30h `550 nM` acute apoptotic shock; `CellGemma-Subcluster-Mixture` and `Tahoe-x1-3B-Spherical-OT-CFM` both recovered **`0.500` `Persister Recall@5%`** on `400 nM` survived persisters (vs. `0.250` for `CellGemma` Mode A and `Tahoe-x1-3B-Ridge`).
4. **Tier 3 Clinical Melanoma Minimal Residual Disease & Relapse (`GSE116237`, `smartseq2`):**
   - **`Tahoe-x1-3B-Spherical-OT-CFM`** swept **#1 on Tier 3** across `Pearson` $\Delta$ (**`0.706`**, noise-corrected **`0.760`**), `MSE` (**`0.00454`**), `DEG Recall` (**`0.475`**, tied #1), and clinical `Resistance Escape AUROC` (**`0.9865`**).
   - **`CellGemma-Subcluster-FewShot`** bridged the `Parse Evercode` $\to$ `Smart-seq2` assay cliff, boosting `CellGemma` `Pearson` $\Delta$ from `0.541` to **`0.580`** (surpassing `Global Mean-Shift`'s `0.560`), cutting `MSE` by **`17.8%`** (`0.00844` $\to$ `0.00694`), raising `Surf P@10` from `0.35` to **`0.45`**, and increasing `Persister Recall@5%` from `0.25` to **`0.35`**.
<!-- M4_EMPIRICAL_RESULTS_END -->
