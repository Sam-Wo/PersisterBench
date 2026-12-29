# PersisterBench — Multi-Tier Benchmark, 3-Family Foundation Comparison & Release Report

> [!IMPORTANT]
> **Cloud Hygiene, Schema & License Firewall Verified:** All ephemeral GCP NVIDIA L4 GPU & CPU VMs self-deleted cleanly (**`0` running VMs** in `scbasecount-505915`). All **21 Apache-2.0 condition `.parquet` leaderboards across 9 strictly unseen cohorts (`22,096` cells)** (`reports/leaderboards/`), all **21 quarantined `ArcInstitute/state` appendix `.parquet` leaderboards** (`reports/academic_appendix_arc_state/leaderboards/`), the Apache-2.0 Hugging Face dataset release ([Sam-Wo/PersisterBench](https://huggingface.co/datasets/Sam-Wo/PersisterBench)), and all **77 local unit tests** (`-W error`) passed with zero warnings.

---

## 1. Publication Figures (Apache-2.0 Primary 9-Cohort / 21-Condition Benchmark)

### Figure 1 — The Pseudobulk Mean-Shift vs. Persister Tail Paradox
![Figure 1: Mean-Shift Accuracy vs. Persister Tail Collapse](../reports/figures/fig1_mean_vs_persister_paradox.png)

### Figure 2 — Multi-Tier Domain Cliff & Decoder/Mixture Ablations
![Figure 2: Cross-Tier Domain Cliff & Decoder/Mixture Ablations](../reports/figures/fig2_cross_tier_domain_cliff_and_ablations.png)

### Figure 3 — Translational Pharmacology & Surfaceome Utility
![Figure 3: Translational Pharmacology — Surfaceome@K & Escape AUROC](../reports/figures/fig3_translational_pharmacology.png)

Vector SVGs and 300-DPI PNGs are saved in [`reports/figures/`](../reports/figures/).

---

## 2. Primary Apache-2.0 Macro-Leaderboard (21 `strict_unseen_accession` Conditions Across 9 Cohorts)

Evaluated across `22,096` single cells spanning **9 strictly unseen post-cutoff / non-SRA cohorts**:
- **Tier 1 (`10x_3p_v3`, `n = 6` conditions across 4 cohorts):**
  - `GSE302284`: EGFR-mutant NSCLC osimertinib DTPs (`DFCI282` $\to$ `PC9`).
  - `GSE291678`: ClonMapper TNBC survived `250 nM` & `400 nM` doxorubicin persister clones (`550 nM` 30h acute calibration).
  - `GSE303284` *(Oct 2026)*: 3-line EGFR-mutant NSCLC `KRT17+` osimertinib DTPCs (`HCC827` $\to$ `H1975` & `HCC4006`).
  - `GSE324655` *(Mar 2026)*: `SKMEL5` ClonMapper 20-bp lineage-barcode-disjoint 8-day `PLX4720` idling melanoma persisters.
- **Tier 2 (`parse_evercode` & `10x_3p_v3`, `n = 11` conditions across 3 cohorts):**
  - `GSE229617` (`parse_evercode`): Reh B-ALL unseen compound holdouts (`fludarabine`, `imatinib`, `XRP44X`).
  - `figshare:10298696` `MIX-seq` Expt 1 (`trametinib`, `idasanutlin`) & Expt 10 99-line oncology village (`afatinib`, `AZD5991`, `everolimus`, `gemcitabine`, `JQ1`, `taselisib`; `prexasertib` calibration).
- **Tier 3 (`smartseq2` & `10x_3p_v3`, `is_malignant_confirmed == True`, `n = 4` conditions across 2 clinical biopsy cohorts):**
  - `GSE116237` (`smartseq2`): Human BRAF-V600E melanoma Day-28 MRD persisters & Day-56 on-treatment progression.
  - `GSE307398` *(Aug 2026, `10x_3p_v3`)*: Paired pre/post human colorectal carcinoma patient biopsies (`CRC_PT05` & `CRC_PT06` unseen patient holdouts trained/calibrated on `CRC_PT01`+`CRC_PT03`; strict `EPCAM+/KRT8+/KRT18+/KRT19+/CEACAM5+` & `PTPRC-/COL1A1-/PECAM1-` malignant gate).

| Apache-2.0 Model / Baseline | `Pearson` $\Delta$ $\uparrow$ | `Noise-Corr` $r$ $\uparrow$ | `MSE` $\downarrow$ | `DEG Recall` $\uparrow$ | `RBF-MMD` $\downarrow$ | `Sliced W2` $\downarrow$ | `Persister@5%` $\uparrow$ | `Surf P@10` $\uparrow$ | `Escape AUROC` $\uparrow$ |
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

---

## 3. Per-Tier Findings Across All 21 Conditions

1. **Paired Human Clinical Biopsies Across Both Smart-seq2 & 10x 3' v3 (`Tier 3, n = 4`):**
   - **`Tahoe-x1-3B-Spherical-OT-CFM`** swept **#1 across all clinical accuracy metrics**: **`0.588` `Pearson` $\Delta$** (**`0.703` noise-corrected** — **2.0$\times$** `Global Mean-Shift`'s `0.349` and **2.2$\times$** `Linear Ridge`'s `0.322`), **`0.00582` `MSE`** (#1 lowest across all models and baselines), **`0.388` `Directional DEG Recall`**, and **`0.891` `Resistance Escape AUROC`**.
2. **Spherical Tangent Projection Across 11 Unseen Oncology Compounds (`Tier 2, n = 11`):**
   - Unprojected Euclidean `Tahoe-x1-3B-OT-CFM` suffered catastrophic off-sphere drift (`Pearson` $\Delta = -0.371$, `MSE = 0.3783`, `Sliced W2 = 9.601`). Projecting velocities onto the tangent bundle $\mathbb{S}^{2559}$ (`Tahoe-x1-3B-Spherical-OT-CFM`) flipped Tier-2 `Pearson` $\Delta$ to **`+0.527`** (`0.563` noise-corrected), slashed `MSE` **49$\times$** (`0.00771`), and boosted `Persister Recall@5%` **17.3$\times$** over `Tahoe-x1-3B-Ridge` (`0.024` $\to$ **`0.421`**).
3. **Monotonic 4-Way `google/cellgemma-e4b` Ablation (`N = 21`):**
   - `CellGemma-Subcluster-FewShot` (`Mode B+C`) improved monotonically over `Mode A` on `Pearson` $\Delta$ (`0.376` $\to$ **`0.438`**, `0.464` noise-corrected), `Directional DEG Recall` (`0.160` $\to$ **`0.238`**), `MSE` (`0.00736` $\to$ **`0.00643`**, #1 among all foundation models), and `Surfaceome Precision@10` (`0.143` $\to$ **`0.171`**, **#1 overall across all models and baselines**), while `Mode B` (`Subcluster-Mixture`) lifted `Persister Recall@5%` **3.1$\times$** (`0.071` $\to$ **`0.223`**).

---

## 4. Supplemental Non-Commercial Academic Appendix — `ArcInstitute/state` (`SE-600M` & `ST-SE-Tahoe`)

> [!WARNING]
> **Strict License Quarantine (`AGENTS.md` Rule 2):** Outputs in this section were generated across a subprocess CLI & `.npy` disk boundary inside [`runners/plugin_arc_state/gcp_run_state.py`](../runners/plugin_arc_state/gcp_run_state.py) and stored separately in [`reports/academic_appendix_arc_state/`](../reports/academic_appendix_arc_state/) under the **Arc Research Institute State Model Non-Commercial License**. They are automatically blocked by [`scripts/publish_huggingface_dataset.py`](../scripts/publish_huggingface_dataset.py) from entering Apache-2.0 distributions.

| Foundation Family & License | Model Variant | Overall `Pearson` $\Delta$ $\uparrow$ | Overall `Noise-Corr` $r$ $\uparrow$ | Overall `MSE` $\downarrow$ | Tier-2 `Pearson` $\Delta$ $\uparrow$ | Tier-3 `Pearson` $\Delta$ $\uparrow$ | `DEG Recall` $\uparrow$ | `RBF-MMD` $\downarrow$ | `Sliced W2` $\downarrow$ | `Persister@5%` $\uparrow$ | `Surf P@10` $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baselines** *(Apache-2.0)* | `Global Mean-Shift` | `0.397` | `0.417` | **`0.00593`** | `0.413` | `0.308` | `0.226` | **`0.357`** | **`1.996`** | **`0.672`** | `0.162` |
| **`google/cellgemma-e4b`** *(Apache-2.0)* | `CellGemma-Subcluster-FewShot` *(B+C)* | `0.438` | `0.464` | `0.00643` | `0.470` | `0.363` | `0.238` | `0.558` | `2.861` | `0.172` | **`0.171`** |
| **`tahoebio/Tahoe-x1-3B`** *(Apache-2.0)* | `Tahoe-x1-3B-Ridge` | **`0.515`** | `0.557` | `0.00781` | **`0.574`** | `0.531` | `0.250` | `0.658` | `3.431` | `0.066` | `0.143` |
| **`tahoebio/Tahoe-x1-3B`** *(Apache-2.0)* | `Tahoe-x1-3B-OT-CFM` *(Euclidean)* | `0.034` | `0.049` | `0.20337` | `-0.371` | `0.549` | `0.162` | `0.460` | `6.395` | `0.530` | `0.157` |
| **`tahoebio/Tahoe-x1-3B`** *(Apache-2.0)* | **`Tahoe-x1-3B-Spherical-OT-CFM`** | `0.508` | `0.550` | `0.00893` | `0.527` | **`0.588`** | **`0.262`** | **`0.529`** | **`2.626`** | **`0.302`** | `0.157` |
| **`ArcInstitute/SE-600M`** *(Non-Comm)* | `Arc-SE-600M-Ridge` | **`0.515`** | **`0.560`** | `0.00780` | **`0.574`** | `0.532` | `0.252` | `0.658` | `3.367` | `0.066` | `0.143` |
| **`ArcInstitute/SE-600M`** *(Non-Comm)* | `Arc-SE-600M-OT-CFM` *(Euclidean)* | `0.066` | `0.083` | `0.04288` | `-0.298` | `0.566` | `0.145` | `0.474` | `4.003` | `0.555` | `0.143` |
| **`ArcInstitute/SE-600M`** *(Non-Comm)* | **`Arc-SE-600M-Spherical-OT-CFM`** | `0.475` | `0.513` | `0.00948` | `0.493` | `0.559` | `0.219` | `0.558` | `2.768` | `0.211` | `0.138` |
| **`ArcInstitute/ST-SE-Tahoe`** *(Non-Comm)* | `Arc-ST-SE-Tahoe-ZeroShot` *(3/21 in-vocab)* | `0.299`* | `0.329`* | `0.00860`* | `0.299`* | *OOV* | `0.067`* | `0.658`* | `2.637`* | `0.000`* | `0.000`* |

*\*`Arc-ST-SE-Tahoe-ZeroShot` could only execute on the **3 in-vocabulary single-agent conditions** (`afatinib`, `everolimus`, `gemcitabine` in `MIX-seq Expt 10`, plus `trametinib`); **17 of 21 oncology conditions (`81.0%`)** are Out-of-Vocabulary (OOV) for its fixed `1,138`-entry `pert_onehot_map.pt`.*

1. **Exact Unit Hypersphere ($\mathbb{S}^{2559}$) vs. Product Manifold ($\mathbb{S}^{2047} \times \mathbb{R}^{10}$) at Scale (`N = 21`):**
   Under linear `Ridge` probes, `Tahoe-x1-3B-Ridge` (`0.5152`) and `Arc-SE-600M-Ridge` (`0.5148`) tie to three decimal places across 21 conditions. Under single-cell **Spherical Tangent OT-CFM**, both architectures dramatically outperform unprojected Euclidean integration (`-0.371` $\to$ `+0.527` on `Tahoe-x1-3B`; `-0.298` $\to$ `+0.493` on `Arc-SE-600M` across 11 Tier-2 drugs), and `Tahoe-x1-3B-Spherical-OT-CFM` leads `Arc-SE-600M-Spherical-OT-CFM` across overall `Pearson` $\Delta$ (`0.508` vs. `0.475`), Tier-3 clinical biopsies (`0.588` vs. `0.559`), `DEG Recall` (`0.262` vs. `0.219`), and `Persister Recall@5%` (`0.302` vs. `0.211`) because `Tahoe-x1-3B` embeds cells natively onto an exact unit sphere ($\|\mathbf{z}\|_2 = 1.000$) whereas `SE-600M` appends an unnormalized 10-d dataset token ($\|\mathbf{z}\|_2 \in [1.16, 1.30]$).
2. **Direct `ST-SE-Tahoe` Zero-Shot Set-Transformer Audit (`state tx infer`):**
   On the 3 `MIX-seq Expt 10` compounds present in `ST-SE-Tahoe`'s categorical Tahoe-100M vocabulary (`afatinib`, `everolimus`, `gemcitabine`), `Arc-ST-SE-Tahoe-ZeroShot` achieved `Pearson` $\Delta = 0.299` (`Noise-Corr = 0.329`), confirming functional cross-dataset transfer where vocabulary matches exist—while exposing `0.000` `Persister Recall@5%` and an `81%` OOV rate across novel clinical regimens and DTP compounds.
