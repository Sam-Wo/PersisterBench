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

- **Live Interactive Geometry & Subcluster Explainer:** [https://sam-wo.github.io/PersisterBench/interactive_explainer.html](https://sam-wo.github.io/PersisterBench/interactive_explainer.html)

![PersisterBench Spherical Tangent Flow Animation](figures/fig0_spherical_flow_animation.gif)

---

## 1. Motivation & Core Scientific Finding

When targeted oncology drugs eradicate 90–95% of sensitive tumor cells while selecting for a rare persister subclone, standard pseudobulk correlation metrics (`Pearson` $\Delta$ / `R²`) suffer from two severe failure modes:

1. **The Systemic Stress Paradox:** Generic cytotoxic/stress responses shared across unrelated training compounds allow a non-chemical `Global Mean-Shift` baseline to score $>0.85\text{--}0.91$ `Pearson` $\Delta$ on single-lineage screens without predicting compound-specific biology.
2. **Pseudobulk Variance Collapse & Hyperspherical Drift:** Autoregressive gene-sentence models (`google/cellgemma-e4b`) achieve low average reconstruction error (`MSE = 0.00643`) on whole-sample pseudobulk, yet collapse single-cell dispersion onto centroid point masses (`Persister Recall@5% = 0.071` in standard Mode A). Meanwhile, unprojected Euclidean ODE integration over L2-normalized foundation-model embeddings (`tahoebio/Tahoe-x1`, $\|\mathbf{z}\|_2 = 1$) drifts radially off the unit hypersphere during multi-drug extrapolation (`Tier-2 Pearson` $\Delta = -0.371$). Conditioning prompts on zero-leakage control subclusters (`CellGemma-Subcluster-Mixture`), calibrating lightweight cross-assay decoders on disjoint clinical pairs (`CellGemma-FewShot-Aligned`), and projecting Optimal Transport flow-matching velocities onto the hyperspherical tangent bundle with geodesic retraction (`Tahoe-x1-3B-Spherical-OT-CFM`) resolve these complementary failure modes.

---

## 2. Three-Tier Architecture & Foundation-Model Leakage Audit

Every accession in `configs/datasets.yaml` (18 audited cohorts across 3 tiers; 9 strictly unseen harmonized `.h5ad` cohorts / `22,096` cells / **21 evaluation conditions** in this release) was audited against the published pretraining and perturbation fine-tuning manifests of **`google/cellgemma-e4b`** (>564M cells + 10 perturbation decoders), **`ArcInstitute/state`** (`SE-600M` + `ST-SE-Tahoe`), and **`tahoebio/Tahoe-x1`** (266M profiles: `Tahoe-100M`, `Arc scBaseCount` 2025-02-25 NCBI SRA 10x freeze, and `CZ CELLxGENE`).

> **Zero Silent Leakage Rule:** Any accession whose raw 10x Genomics FASTQs appeared in public NCBI SRA prior to `2025-02-25` (`scBaseCount` crawl cutoff) or in `CZ CELLxGENE` / `TISCH2` is **never** tagged `strict_unseen_accession`—even if absent from supervised perturbation splits—and is strictly quarantined as `seen_calibration_only` (excluded from primary zero-shot/holdout leaderboards).

| Tier | Biological Regime | Evaluated `strict_unseen_accession` Shards (9 Cohorts, 21 Conditions) | Quarantined `seen_calibration_only` / Restricted Cohorts |
| :--- | :--- | :--- | :--- |
| **Tier 1 (`tier1_dtp`)** | Clonal & bimodal *in vitro* DTP time-courses (`10x_3p_v3`, `n = 6` conditions) | `GSE302284` (EGFR NSCLC osimertinib TROP2 DTPs), `GSE291678` (TNBC ClonMapper 250 nM & 400 nM doxorubicin persisters), `GSE303284` (3-line EGFR NSCLC `HCC827` $\to$ `H1975` & `HCC4006` KRT17+ osimertinib DTPCs, Oct 2026), `GSE324655` (`SKMEL5` ClonMapper 20-bp barcode-disjoint PLX4720 idling persisters, Mar 2026) | `GSE150949` (PC9 Watermelon, 2021), `GSE233622` (WM989 FateMap, 2023) |
| **Tier 2 (`tier2_tahoe_holdout`)** | Stratified chemical & mechanism holdouts (`parse_evercode`, `10x_3p_v3`, `n = 11` conditions) | `GSE229617` (Reh B-ALL Parse Evercode: `fludarabine`, `imatinib`, `XRP44X`), `figshare:10298696` `MIX-seq` Expt 1 (`trametinib`, `idasanutlin`) & Expt 10 99-line village (`afatinib`, `AZD5991`, `everolimus`, `gemcitabine`, `JQ1`, `taselisib`) | `GSE288761` (`Tahoe-100M` OOD intersections), `GSE223779` (ALK LUAD organoid TKI, 2024) |
| **Tier 3 (`tier3_clinical_biopsy`)** | Malignant-gated paired pre/on-treatment human tumor biopsies (`smartseq2`, `10x_3p_v3`, `n = 4` conditions) | `GSE116237` (Smart-seq2 human BRAF-V600E melanoma Day-28 MRD & Day-56 relapse), `GSE307398` (10x 3' v3 paired pre/post human CRC patient biopsies `CRC_PT05` & `CRC_PT06`, Aug 2026; strict `EPCAM+/KRT8+/KRT18+/KRT19+/CEACAM5+` & `PTPRC-/COL1A1-/PECAM1-` carcinoma gate) | `SCP2079` (dbGaP-controlled), `EGAS00001004809` (BioKey), `GSE246613` (Shiao TNBC), `PRJNA591860` (Maynard NSCLC) |

---

## 3. Canonical Data Schema (`AnnData` & `Parquet`)

All 9 processed single-cell shards (`processed/*.h5ad`) pass `persister_bench.schema.validate_anndata`:

- **`adata.X`**: Raw non-negative integer UMI/read counts (`scipy.sparse.csr_matrix`, `int32`).
- **`adata.layers["log1p_norm"]`**: Library-size normalized (`target_sum=1e4`) and `log1p`-transformed `float32` counts.
- **`adata.var`** *(indexed by uppercase approved HGNC symbol)*:
  - `ensembl_id` (`str`), `is_protein_coding` (`bool`), `in_cellgemma_vocab` (`bool`), `is_surfaceome` (`bool`), `is_efflux_or_bypass` (`bool`).
- **`adata.obs`**:
  - `dataset_id`, `tier`, `leakage_status`, `sample_id`, `patient_or_line_id`, `assay_chemistry`, `is_malignant_confirmed` (enforced `True` for all Tier 3 tumor evaluations), `perturbation_type`, `drug_name`, `drug_smiles` (canonical RDKit isomeric SMILES), `concentration_um`, `duration_hours`, `baseline_subcluster` (zero-leakage control-PCA cluster ID).

All 21 per-condition benchmark leaderboards (`leaderboards/*.parquet`) pass `persister_bench.schema.validate_leaderboard_parquet` with columns:
`dataset_id`, `tier`, `leakage_status`, `model_name`, `metric_name`, `metric_value`, `ci95_low`, `ci95_high`.

---

## 4. Evaluation Pillars & Mandatory Baselines

Every leaderboard table computes and displays **three mandatory baselines first** on the exact same cell splits:
1. **`Identity (No-Change)`**: $\hat{Y} = X_{\text{control}}$
2. **`Global Mean-Shift`**: $\hat{Y} = \max(0, X_{\text{control}} + \bar{\Delta}_{\text{train}})$
3. **`Linear Ridge`**: Ridge probe over `[Control PCA (128d) || RDKit Morgan FP (2048d, r=2) || log10(concentration_uM)]`

Models are scored across **11 metrics spanning 3 pillars** (with 100-iteration bootstrap 95% confidence intervals):
- **Pillar 1 — Replicate-Calibrated Mean Shift:** `pearson_delta`, `noise_corrected_pearson_delta`, `mse`, `directional_deg_recall`.
- **Pillar 2 — Subclonal & Persister Tail Fidelity:** `rbf_mmd` and `sliced_wasserstein2` in top-50 PC + DTP-marker subspace, plus `persister_recall_at_5pct`.
- **Pillar 3 — Translational Pharmacology Utility:** `surfaceome_precision_at_{10,25,50}` (SURFY/HPA surface antigens) and `resistance_escape_auroc` (ABC efflux & RTK/MAPK bypass induction).

---

## 5. Licensing & Dependency Firewall

- **Core Harness & Apache-2.0 Runners (`Apache-2.0`):** `src/persister_bench/`, `runners/cellgemma/` (`google/cellgemma-e4b`, Apache-2.0), `runners/tahoex1/` (`tahoebio/Tahoe-x1`, Apache-2.0), `configs/`, `scripts/`, and all benchmark evaluation code and `leaderboards/*.parquet` files in this dataset are licensed under **Apache-2.0**.
- **Isolated Non-Commercial Plugin Boundary:** `ArcInstitute/state` weights carry a non-commercial academic license. Zero `arc_state` code, dependencies, or outputs exist in this Apache-2.0 dataset release.

<!-- M4_EMPIRICAL_RESULTS_START -->
## 6. Empirical Multi-Tier Benchmark Results (9 Strictly Unseen Cohorts, 21 Perturbation Conditions)

Evaluated across **9 strictly unseen (`strict_unseen_accession`) cohorts (`22,096` cells) and 21 perturbation conditions** spanning all **3 biological tiers**, **3 single-cell chemistries** (`10x_3p_v3`, `parse_evercode`, `smartseq2`), and **10 Apache-2.0 models/baselines**, with zero calibration-to-test cell, clonal barcode, sample, or donor leakage:

### 6.1 Overall Macro-Average Across All 21 Unseen Conditions (9 Cohorts, Tiers 1–3)

| Model | `Pearson` $\Delta$ $\uparrow$ | `Noise-Corr` $r$ $\uparrow$ | `MSE` $\downarrow$ | `DEG Recall` $\uparrow$ | `RBF-MMD` $\downarrow$ | `Sliced W2` $\downarrow$ | `Persister@5%` $\uparrow$ | `Surf P@10` $\uparrow$ | `Escape AUROC` $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Identity (No-Change)** | `0.000` | `0.000` | `0.00670` | `0.000` | **`0.330`** | **`1.948`** | `0.657` | `0.000` | `0.500` |
| **Global Mean-Shift** | `0.397` | `0.417` | **`0.00593`** | `0.226` | `0.357` | `1.995` | `0.672` | `0.162` | `0.682` |
| **Linear Ridge** *(Morgan FP)* | `0.294` | `0.310` | `0.00699` | `0.179` | `0.330` | `1.964` | **`0.715`** | `0.167` | **`0.822`** |
| **CellGemma-Pseudobulk-ZeroShot** *(Mode A)* | `0.376` | `0.397` | `0.00736` | `0.160` | `0.661` | `3.387` | `0.071` | `0.143` | `0.687` |
| **CellGemma-Subcluster-Mixture** *(Mode B)* | `0.391` | `0.411` | `0.00701` | `0.183` | `0.575` | `2.841` | `0.223` | `0.148` | `0.685` |
| **CellGemma-FewShot-Aligned** *(Mode C)* | `0.434` | `0.459` | `0.00651` | `0.224` | `0.637` | `3.393` | `0.064` | `0.167` | `0.683` |
| **CellGemma-Subcluster-FewShot** *(Mode B+C)* | `0.438` | `0.464` | `0.00643` | `0.238` | `0.558` | `2.862` | `0.172` | **`0.171`** | `0.683` |
| **Tahoe-x1-3B-Ridge** | **`0.515`** | **`0.557`** | `0.00781` | `0.250` | `0.658` | `3.432` | `0.066` | `0.143` | `0.654` |
| **Tahoe-x1-3B-OT-CFM** *(Euclidean)* | `0.034` | `0.049` | `0.20337` | `0.162` | `0.460` | `6.371` | `0.530` | `0.157` | `0.800` |
| **Tahoe-x1-3B-Spherical-OT-CFM** *(Tangent)* | `0.508` | `0.550` | `0.00893` | **`0.262`** | `0.529` | `2.625` | `0.302` | `0.157` | `0.745` |

### 6.2 Per-Tier Breakdown (`n = 6` Tier-1, `n = 11` Tier-2, `n = 4` Tier-3)

1. **Tier 1 Clonal & Bimodal Persisters (`n = 6` across `GSE302284`, `GSE291678`, `GSE303284`, `GSE324655`):**
   - `CellGemma-Subcluster-FewShot` achieved **`0.429` `Pearson` $\Delta$** (`0.433` noise-corrected), **`0.00762` `MSE`** (#1 among foundation models), and **`0.300` `Surfaceome P@10`**, while `CellGemma-Subcluster-Mixture` boosted rare persister tail recovery **2.7$\times$** (`0.117` $\to$ **`0.317`** `Persister Recall@5%`).
2. **Tier 2 Chemical & Mechanism Holdouts (`n = 11` across `GSE229617`, `MIX-seq` Expt 1 & Expt 10):**
   - Unprojected Euclidean `Tahoe-x1-3B-OT-CFM` collapsed (`Pearson` $\Delta = -0.371$, `MSE = 0.3783`, `Sliced W2 = 9.601`), whereas **`Tahoe-x1-3B-Spherical-OT-CFM`** flipped Tier-2 `Pearson` $\Delta$ to **`+0.527`** (`0.563` noise-corrected), cut `MSE` **49$\times$** (`0.00771`), achieved **`0.421` `Persister Recall@5%`** (**17.3$\times$** higher than `Tahoe-x1-3B-Ridge`'s `0.024`!), and won **#1 Tier-2 `Surfaceome P@10` (`0.073`)**.
3. **Tier 3 Paired Human Clinical Biopsies (`n = 4` across `GSE116237` Smart-seq2 Melanoma MRD & `GSE307398` 10x 3' v3 Human CRC Patients):**
   - **`Tahoe-x1-3B-Spherical-OT-CFM`** swept **#1 across all clinical accuracy metrics**: **`0.588` `Pearson` $\Delta$** (**`0.703` noise-corrected** — nearly **2$\times$** `Global Mean-Shift`'s `0.349`!), **`0.00582` `MSE`** (#1 lowest across all models and baselines), **`0.388` `Directional DEG Recall`**, and **`0.891` `Resistance Escape AUROC`**.
<!-- M4_EMPIRICAL_RESULTS_END -->
