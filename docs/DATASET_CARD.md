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
pretty_name: "PersisterBench: Single-Cell Pharmacology & Clinical Escape Benchmark (v0.1)"
size_categories:
  - 10K<n<100K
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

# PersisterBench: Single-Cell Pharmacology & Clinical Escape Benchmark (v0.1)

PersisterBench evaluates whether virtual-cell foundation models and frozen-embedding perturbation probes recover rare ($\le 5\text{--}10\%$) drug-tolerant persister (DTP) survivor subpopulations, cross-assay clinical tumor transitions (`Parse Evercode` to `10x Genomics` / `Smart-seq2`), and drug-induced cell-surface or resistance-escape programs across **9 unseen post-cutoff / non-SRA oncology cohorts** (`22,096` cells, **21 evaluation conditions**).

- Interactive Manifold & Subcluster Explainer: [https://sam-wo.github.io/PersisterBench/interactive_explainer.html](https://sam-wo.github.io/PersisterBench/interactive_explainer.html)

![PersisterBench Hypersphere ODE Hygiene](figures/fig0_spherical_flow_animation.gif)

---

## 1. Motivation & Core Empirical Result

When targeted oncology drugs eliminate the majority of sensitive tumor cells while selecting for a rare persister subpopulation, pseudobulk correlation metrics (`Pearson Δ` / $R^2$) decouple from single-cell distributional fidelity:

1. **Systemic Stress Baseline Inflation:** Shared cytotoxic and cell-cycle arrest programs across unrelated compounds allow a non-chemical `Global Mean-Shift` baseline to achieve substantial pseudobulk `Pearson Δ` (`0.397` macro-average across 21 conditions; `0.430` across $N = 9$ cohorts) without compound-specific reasoning.
2. **Mean-Direction Gain vs. Single-Cell Variance Collapse:** Across our 21 unseen conditions, frozen foundation-model embedding probes (`Tahoe-x1-3B-Ridge`, `Pearson Δ = 0.515`; `Tahoe-x1-3B-Spherical-OT-CFM`, `0.508`) and calibrated residual gene-sentence generation (`CellGemma-Subcluster-FewShot`, `0.438`) outperform `Global Mean-Shift` (`0.397`) and `Morgan-FP Linear Ridge` (`0.294`) on pseudobulk perturbation direction. However, **all evaluated foundation-model readouts suffer severe single-cell variance collapse and underperform the zero-perturbation `Identity (No-Change)` baseline on single-cell distributional distance (`RBF-MMD = 0.529–0.661` vs. `Identity = 0.330`) and rare persister-tail recovery (`Persister Recall@5% = 0.064–0.302` vs. `Identity = 0.657`)**, while showing statistical parity with simple baselines on `Surfaceome Precision@10` (`0.171` vs. `0.167`).

---

## 2. Three-Tier Architecture & Foundation-Model Leakage Audit

Every accession in `configs/datasets.yaml` (18 audited cohorts across 3 tiers; 9 strictly unseen harmonized `.h5ad` shards / `22,096` cells / **21 evaluation conditions** in `v0.1`) was audited against the published pretraining and perturbation fine-tuning manifests of `google/cellgemma-e4b` (>564M cells + 10 perturbation decoders), `ArcInstitute/state` (`SE-600M` + `ST-SE-Tahoe`), and `tahoebio/Tahoe-x1` (266M profiles: `Tahoe-100M`, `Arc scBaseCount` `2025-02-25` NCBI SRA 10x freeze, and `CZ CELLxGENE`).

> **Zero Silent Leakage Rule:** Any accession whose raw 10x Genomics FASTQs appeared in public NCBI SRA prior to `2025-02-25` (`scBaseCount` crawl cutoff) or in `CZ CELLxGENE` / `TISCH2` is never tagged `strict_unseen_accession`—even if absent from supervised perturbation splits—and is quarantined as `seen_calibration_only` (excluded from primary evaluation tables).

| Tier | Biological Regime | Evaluated `strict_unseen_accession` Shards (9 Cohorts, 21 Conditions) | Quarantined `seen_calibration_only` / Restricted Cohorts |
| :--- | :--- | :--- | :--- |
| **Tier 1 (`tier1_dtp`)** | Clonal & bimodal *in vitro* DTP time-courses (`10x_3p_v3`, `n = 6` conditions) | `GSE302284` (EGFR NSCLC osimertinib TROP2 DTPs), `GSE291678` (TNBC ClonMapper 250 nM & 400 nM doxorubicin persisters), `GSE303284` (3-line EGFR NSCLC `HCC827` $\to$ `H1975` & `HCC4006` KRT17+ osimertinib DTPCs, Oct 2026), `GSE324655` (`SKMEL5` ClonMapper 20-bp barcode-disjoint PLX4720 idling persisters, Mar 2026) | `GSE150949` (PC9 Watermelon, 2021), `GSE233622` (WM989 FateMap, 2023) |
| **Tier 2 (`tier2_tahoe_holdout`)** | Stratified chemical & mechanism holdouts (`parse_evercode`, `10x_3p_v3`, `n = 11` conditions) | `GSE229617` (Reh B-ALL Parse Evercode: `fludarabine`, `imatinib`, `XRP44X`), `figshare:10298696` `MIX-seq` Expt 1 (`trametinib`, `idasanutlin`) & Expt 10 99-line village (`afatinib`, `AZD5991`, `everolimus`, `gemcitabine`, `JQ1`, `taselisib`) | `GSE288761` (`Tahoe-100M` OOD intersections), `GSE223779` (ALK LUAD organoid TKI, 2024) |
| **Tier 3 (`tier3_clinical_biopsy`)** | Malignant-gated paired pre/on-treatment human tumor biopsies (`smartseq2`, `10x_3p_v3`, `n = 4` conditions) | `GSE116237` (Smart-seq2 human BRAF-V600E melanoma Day-28 MRD & Day-56 relapse), `GSE307398` (10x 3' v3 paired pre/post human CRC patient biopsies `CRC_PT05` & `CRC_PT06`, Aug 2026; canonical `EPCAM+/KRT8+/KRT18+/KRT19+/CEACAM5+` & `PTPRC-/COL1A1-/PECAM1-` carcinoma marker gate) | `SCP2079` (dbGaP-controlled), `EGAS00001004809` (BioKey), `GSE246613` (Shiao TNBC), `PRJNA591860` (Maynard NSCLC) |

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

## 4. Evaluation Pillars, Null Calibration & Mandatory Baselines

Every leaderboard table computes **three mandatory baselines first** on identical cell splits:
1. **`Identity (No-Change)`**: $\hat{Y} = X_{\text{control}}$
2. **`Global Mean-Shift`**: $\hat{Y} = \max(0, X_{\text{control}} + \bar{\Delta}_{\text{train}})$
3. **`Linear Ridge`**: Ridge probe over `[Control PCA (128d) || RDKit Morgan FP (2048d, r=2) || log10(concentration_uM)]`

Models are evaluated across three pillars:
- **Pillar 1 — Replicate-Calibrated Mean Shift:** `pearson_delta`, `noise_corrected_pearson_delta`, `mse`, `directional_deg_recall`.
- **Pillar 2 — Single-Cell Distributional & Null-Calibrated Persister Tail Fidelity:** `rbf_mmd`, `sliced_wasserstein2`, raw `persister_recall_at_5pct`, and null-calibrated `excess_persister_recall_at_5pct` (`Recall(Model) - Recall(Identity)`, where `Identity == 0.000`). Because untreated controls already contain heterogeneous cells that project into the upper tail relative to the control mean (`Identity = 0.657` across 21 conditions), raw `Persister Recall@5%` values below `0.657` indicate net compression of single-cell tail dispersion.
- **Pillar 3 — Translational Pharmacology:** `surfaceome_precision_at_{10,25,50}` (SURFY/HPA surface antigens) and `resistance_escape_auroc` (ABC efflux & RTK/MAPK bypass induction).

---

## 5. Licensing & Scope Limitations (`v0.1`)

- **Apache-2.0 Release Boundary:** `src/persister_bench/`, `runners/cellgemma/` (`google/cellgemma-e4b`, Apache-2.0), `runners/tahoex1/` (`tahoebio/Tahoe-x1`, Apache-2.0), `configs/`, `scripts/`, and all `leaderboards/*.parquet` files in this dataset are licensed under **Apache-2.0**. Zero `ArcInstitute/state` (Non-Commercial) code, weights, or outputs are included in this bundle.
- **Key `v0.1` Limitations:** (i) Shards are subsampled to `400–600` cells per perturbation condition (`~20–30` cells in a 5% tail); (ii) `Tahoe-x1-3B` is an encoder evaluated via frozen-embedding perturbation probes (`Ridge` / `Spherical OT-CFM`) decoded through a linear `Ridge(alpha=10)` `log1p` projection rather than a native generative count decoder; (iii) `GSE307398` uses canonical epithelial/stromal marker gating rather than `CopyKAT`/`inferCNV`; and (iv) the 21 conditions cluster within $N = 9$ independent cohorts, so both condition-level and cohort-clustered statistics should be consulted.

<!-- M4_EMPIRICAL_RESULTS_START -->
## 6. Empirical Multi-Tier Benchmark Results (9 Unseen Cohorts, 21 Conditions)

### 6.1 Condition-Level Macro-Average ($n = 21$ Conditions) & Null-Calibrated Excess Tail Recall

| Apache-2.0 Arm | Architecture Role | `Pearson Δ` $\uparrow$ | `Noise-Corr r` $\uparrow$ | `MSE` $\downarrow$ | `DEG Recall` $\uparrow$ | `RBF-MMD` $\downarrow$ | `Sliced W2` $\downarrow$ | `Persister@5%` $\uparrow$ | `Excess@5% (vs Id)` $\uparrow$ | `Surf P@10` $\uparrow$ | `Escape AUROC` $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Identity (No-Change)` | Zero-shift baseline | `0.000` | `0.000` | `0.00670` | `0.000` | `0.330` | `1.948` | `0.657` | `+0.000` | `0.000` | `0.500` |
| `Global Mean-Shift` | Train-mean baseline | `0.397` | `0.417` | `0.00593` | `0.226` | `0.357` | `1.995` | `0.672` | `+0.014` | `0.162` | `0.682` |
| `Linear Ridge` | Morgan-FP baseline | `0.294` | `0.310` | `0.00699` | `0.179` | `0.330` | `1.964` | `0.715` | `+0.057` | `0.167` | `0.822` |
| `CellGemma-Pseudobulk-ZeroShot` | Native LLM (Mode A) | `0.376` | `0.397` | `0.00736` | `0.160` | `0.661` | `3.387` | `0.071` | `-0.587` | `0.143` | `0.687` |
| `CellGemma-Subcluster-Mixture` | Native LLM (Mode B) | `0.391` | `0.411` | `0.00701` | `0.183` | `0.575` | `2.841` | `0.223` | `-0.435` | `0.148` | `0.685` |
| `CellGemma-FewShot-Aligned` | Native LLM (Mode C) | `0.434` | `0.459` | `0.00651` | `0.224` | `0.637` | `3.393` | `0.064` | `-0.593` | `0.167` | `0.683` |
| `CellGemma-Subcluster-FewShot` | Native LLM (Mode B+C) | `0.438` | `0.464` | `0.00643` | `0.238` | `0.558` | `2.862` | `0.172` | `-0.486` | `0.171` | `0.683` |
| `Tahoe-x1-3B-Ridge` | Frozen-emb linear probe | `0.515` | `0.557` | `0.00781` | `0.250` | `0.658` | `3.432` | `0.066` | `-0.591` | `0.143` | `0.654` |
| `Tahoe-x1-3B-OT-CFM` | Frozen-emb Euclidean ODE | `0.034` | `0.049` | `0.20337` | `0.162` | `0.460` | `6.371` | `0.530` | `-0.128` | `0.157` | `0.800` |
| `Tahoe-x1-3B-Spherical-OT-CFM` | Frozen-emb tangent ODE | `0.508` | `0.550` | `0.00893` | `0.262` | `0.529` | `2.625` | `0.302` | `-0.355` | `0.157` | `0.745` |

### 6.2 Cohort-Clustered Macro-Average ($N = 9$ Independent Biological Cohorts) & Paired Wilcoxon Summary

Weighting each of the $N = 9$ independent cohorts equally (preventing the 6-drug `MIX-seq Expt 10` cohort from dominating macro-averages):
- **Mean Direction (`Pearson Δ` vs. `Global Mean-Shift = 0.430`):** `Tahoe-x1-3B-Spherical-OT-CFM` averages `0.540` (mean cohort difference `+0.110`, 95% cluster-bootstrap CI `[+0.019, +0.210]`, condition Wilcoxon $p = 0.0029$, BH $q = 0.0086$, `18–3` condition wins; cohort Wilcoxon $p = 0.098$). `Tahoe-x1-3B-Ridge` averages `0.527` (`+0.097`, 95% CI `[+0.015, +0.183]`, condition $p = 0.0019$, BH $q = 0.0084$, `17–4` wins; cohort $p = 0.098$). `CellGemma-Subcluster-FewShot` averages `0.475` (`+0.045`, 95% CI `[+0.001, +0.112]`, condition $p = 0.096$, `14–7` wins; cohort $p = 0.164$).
- **Single-Cell Variance Collapse (`Excess Persister Recall@5%` & `RBF-MMD` vs. `Identity`):** Across $N = 9$ cohorts, `Identity` averages `0.629` raw `Persister Recall@5%` (`0.349` `RBF-MMD`), whereas `Tahoe-x1-3B-Spherical-OT-CFM` averages `0.235` (`Excess = -0.395`, 95% CI `[-0.509, -0.292]`, cohort Wilcoxon $p = 0.0039$, BH $q = 0.0059$) and `CellGemma-Subcluster-Mixture` averages `0.233` (`Excess = -0.396`, 95% CI `[-0.485, -0.300]`, cohort Wilcoxon $p = 0.0039$, BH $q = 0.0059$).
<!-- M4_EMPIRICAL_RESULTS_END -->
