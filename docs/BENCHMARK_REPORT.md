# PersisterBench — Multi-Tier Benchmark, 3-Family Foundation Comparison & Release Report

> [!IMPORTANT]
> **Cloud Hygiene, Schema & License Firewall Verified:** All ephemeral GCP NVIDIA L4 GPU VMs self-deleted cleanly (**`0` running VMs** in `scbasecount-505915`). All **10 Apache-2.0 condition `.parquet` leaderboards** (`reports/leaderboards/`), all **10 quarantined `ArcInstitute/state` appendix `.parquet` leaderboards** (`reports/academic_appendix_arc_state/leaderboards/`), the 34-file Apache-2.0 Hugging Face dataset release ([Sam-Wo/PersisterBench](https://huggingface.co/datasets/Sam-Wo/PersisterBench)), and all **76 local unit tests** (`-W error`) passed with zero warnings.

---

## 1. Publication Figures (Apache-2.0 Primary 5-Cohort / 10-Condition Benchmark)

### Figure 1 — The Pseudobulk Mean-Shift vs. Persister Tail Paradox
![Figure 1: Mean-Shift Accuracy vs. Persister Tail Collapse](../reports/figures/fig1_mean_vs_persister_paradox.png)

### Figure 2 — Multi-Tier Domain Cliff & Decoder/Mixture Ablations
![Figure 2: Cross-Tier Domain Cliff & Decoder/Mixture Ablations](../reports/figures/fig2_cross_tier_domain_cliff_and_ablations.png)

### Figure 3 — Translational Pharmacology & Surfaceome Utility
![Figure 3: Translational Pharmacology — Surfaceome@K & Escape AUROC](../reports/figures/fig3_translational_pharmacology.png)

Vector SVGs and 300-DPI PNGs are saved in [`reports/figures/`](../reports/figures/).

---

## 2. Primary Apache-2.0 Macro-Leaderboard (10 `strict_unseen_accession` Conditions Across 5 Cohorts)

Evaluated across:
- **Tier 1 (`10x_3p_v3`, 3 conditions):** `GSE302284` EGFR-NSCLC osimertinib DTPs (`DFCI282` $\to$ `PC9`) + `GSE291678` ClonMapper TNBC survived `250 nM` / `400 nM` doxorubicin persister clones (`550 nM` 30h acute calibration).
- **Tier 2 (`parse_evercode` & `10x_3p_v3`, 5 conditions):** `GSE229617` Parse Evercode Reh B-ALL unseen compound holdouts (`fludarabine`, `imatinib`, `XRP44X`) + `figshare:10298696` `MIX-seq` 24-line cell-village holdouts (`trametinib`, `idasanutlin` 24h).
- **Tier 3 (`smartseq2`, `is_malignant_confirmed == True`, 2 conditions):** `GSE116237` human BRAF-V600E melanoma Day-28 MRD persisters & Day-56 on-treatment progression.

| Apache-2.0 Model / Baseline | `Pearson` $\Delta$ $\uparrow$ | `Noise-Corr` $r$ $\uparrow$ | `MSE` $\downarrow$ | `DEG Recall` $\uparrow$ | `RBF-MMD` $\downarrow$ | `Sliced W2` $\downarrow$ | `Persister@5%` $\uparrow$ | `Surf P@10` $\uparrow$ | `Escape AUROC` $\uparrow$ |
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

---

## 3. Per-Tier Findings (Apache-2.0 Primary Suite)

### 3.1 Spherical Tangent Projection Solves Hyperspherical Flow-Matching Drift (`Tahoe-x1-3B-Spherical-OT-CFM`)
Because `Tahoe-x1-3B` L2-normalizes cell embeddings onto the unit hypersphere $\mathbb{S}^{2559}$ ($\|\mathbf{z}\|_2 = 1$), unprojected Euclidean RK2 integration in `Tahoe-x1-3B-OT-CFM` drifted radially off the sphere during multi-scaffold chemical interpolation on Tier 2 (`MSE = 0.7985`, `Pearson` $\Delta = -0.476$). Projecting each RK2 velocity onto the local tangent space $\mathbf{v}_{\perp} = \mathbf{v} - (\mathbf{v}^\top \hat{\mathbf{u}})\hat{\mathbf{u}}$ and retracting onto $\mathbb{S}^{2559}$ ([`src/persister_bench/adapters/tahoex1_heads.py`](../src/persister_bench/adapters/tahoex1_heads.py)) cut Tier-2 `MSE` **133$\times$** (`0.7985` $\to$ **`0.00598`**, #1 lowest across all models and baselines), flipped Tier-2 `Pearson` $\Delta$ to **`+0.570`**, and achieved **#1 single-cell distributional fidelity on `fludarabine`** (`RBF-MMD = 0.444`, `Sliced W2 = 3.215`).

### 3.2 Orthogonal-Mechanism Chemical Generalization (`MIX-seq` Pan-Cancer Cell Village, `figshare:10298696`)
When calibration drugs (`bortezomib`, `navitoclax`) act via mechanisms orthogonal to held-out test drugs (`trametinib` MEK inhibitor, `idasanutlin` MDM2 stabilizer) across 24 pooled cancer cell lines, `Global Mean-Shift` (`-0.001` / `+0.003`) and Morgan-FP `Linear Ridge` (`+0.011` / `-0.055`) collapse to zero correlation, whereas **`Tahoe-x1-3B-Spherical-OT-CFM`** (`+0.329` / `+0.292`) and **`CellGemma-Subcluster-FewShot`** (`+0.322` / `+0.250`) transfer genuine pathway-specific responses.

### 3.3 Clonal Osimertinib Persisters (`GSE302284`) & Clinical Melanoma MRD (`GSE116237`)
- **Tier 1 (`GSE302284`, `10x_3p_v3`):** Standard `CellGemma` Mode A collapsed `Persister Recall@5%` to `0.000`. **`CellGemma-Subcluster-FewShot`** (`Mode B+C`) restored `Persister Recall@5%` to **`0.500`**, lifted `Surfaceome P@10` from `0.20` to **`0.30`** (`+50%` relative), and cut `RBF-MMD` (`0.699` $\to$ **`0.559`**).
- **Tier 3 (`GSE116237`, `smartseq2`):** **`Tahoe-x1-3B-Spherical-OT-CFM`** swept #1 on Tier 3 (`Pearson` $\Delta = 0.706$, `Noise-Corr` $r = 0.760$, `MSE = 0.00454`, `DEG Recall = 0.475`, `Escape AUROC = 0.9865`), while **`CellGemma-Subcluster-FewShot`** bridged the `Parse Evercode` $\to$ `Smart-seq2` assay cliff (`MSE` `-17.8%`, `Surf P@10` `0.35` $\to$ **`0.45`**, `Persister@5%` `0.25` $\to$ **`0.35`**).

---

## 4. Supplemental Non-Commercial Academic Appendix — `ArcInstitute/state` (`SE-600M` & `ST-SE-Tahoe`)

> [!WARNING]
> **Strict License Quarantine (`AGENTS.md` Rule 2):** Outputs in this section were generated across a subprocess CLI & `.npy` disk boundary inside [`runners/plugin_arc_state/gcp_run_state.py`](../runners/plugin_arc_state/gcp_run_state.py) and stored separately in [`reports/academic_appendix_arc_state/`](../reports/academic_appendix_arc_state/) under the **Arc Research Institute State Model Non-Commercial License**. They are automatically blocked by [`scripts/publish_huggingface_dataset.py`](../scripts/publish_huggingface_dataset.py) from entering Apache-2.0 distributions.

| Foundation Family & License | Model Variant | Overall `Pearson` $\Delta$ $\uparrow$ | Overall `Noise-Corr` $r$ $\uparrow$ | Overall `MSE` $\downarrow$ | Tier-2 `Pearson` $\Delta$ $\uparrow$ | Tier-3 `Pearson` $\Delta$ $\uparrow$ | `RBF-MMD` $\downarrow$ | `Sliced W2` $\downarrow$ | `Persister@5%` $\uparrow$ | `Surf P@10` $\uparrow$ | `Escape AUROC` $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baselines** *(Apache-2.0)* | `Global Mean-Shift` | `0.420` | `0.435` | **`0.00621`** | `0.468` | `0.560` | **`0.378`** | **`2.154`** | **`0.613`** | **`0.200`** | `0.939` |
| **`google/cellgemma-e4b`** *(Apache-2.0)* | `CellGemma-Subcluster-FewShot` *(B+C)* | `0.473` | `0.493` | `0.00732` | `0.567` | `0.580` | `0.572` | `2.999` | `0.162` | **`0.200`** | `0.939` |
| **`tahoebio/Tahoe-x1-3B`** *(Apache-2.0)* | `Tahoe-x1-3B-Ridge` | `0.495` | `0.518` | `0.00764` | `0.584` | `0.693` | `0.674` | `3.604` | `0.073` | `0.150` | **`0.986`** |
| **`tahoebio/Tahoe-x1-3B`** *(Apache-2.0)* | `Tahoe-x1-3B-OT-CFM` *(Euclidean)* | `-0.021` | `-0.016` | `0.40382` | `-0.476` | `0.697` | `0.512` | `10.369` | `0.532` | `0.140` | **`0.986`** |
| **`tahoebio/Tahoe-x1-3B`** *(Apache-2.0)* | **`Tahoe-x1-3B-Spherical-OT-CFM`** | `0.506` | `0.530` | `0.00706` | `0.570` | **`0.706`** | **`0.504`** | **`2.575`** | **`0.219`** | `0.170` | **`0.986`** |
| **`ArcInstitute/SE-600M`** *(Non-Comm)* | `Arc-SE-600M-Ridge` | `0.494` | `0.516` | `0.00760` | `0.583` | `0.694` | `0.673` | `3.517` | `0.073` | `0.150` | **`0.986`** |
| **`ArcInstitute/SE-600M`** *(Non-Comm)* | `Arc-SE-600M-OT-CFM` *(Euclidean)* | `0.016` | `0.024` | `0.05744` | `-0.393` | `0.683` | `0.501` | `4.472` | `0.496` | `0.130` | **`0.986`** |
| **`ArcInstitute/SE-600M`** *(Non-Comm)* | **`Arc-SE-600M-Spherical-OT-CFM`** | **`0.520`** | **`0.544`** | `0.00691` | **`0.610`** | `0.689` | `0.554` | `2.762` | `0.157` | `0.140` | **`0.986`** |

1. **Cross-Architecture Validation of Spherical Tangent Flow Matching:** `SE-600M` (`X_state`, `2,058` dims) embeds cells onto $\mathbb{S}^{2047} \times \mathbb{R}^{10}$ (empirical L2 norms `1.16–1.30`). Unprojected `Arc-SE-600M-OT-CFM` suffered the same Tier-2 radial drift (`-0.393`), whereas **`Arc-SE-600M-Spherical-OT-CFM`** flipped Tier-2 `Pearson` $\Delta$ to **`+0.610`** (`0.921` on `fludarabine` with `0.0044` `MSE` and `2.879` `Sliced W2`; `0.332` on `MIX-seq` `trametinib`) and reached **`0.520` overall `Pearson` $\Delta`**.
2. **Categorical Perturbation Vocabulary Bottleneck (`ST-SE-Tahoe`):** Auditing `ST-SE-Tahoe`'s `1,138`-entry `pert_onehot_map.pt` confirmed that **9 of 10 oncology conditions (`90%`) are Out-of-Vocabulary (OOV)** (`osimertinib`, `doxorubicin`, `fludarabine`, `imatinib`, `XRP44X`, `idasanutlin`, and both `dabrafenib+trametinib` clinical MRD combinations), demonstrating why continuous chemical conditioning (RDKit Morgan FP / SMILES) is required for translational oncology benchmarks.
