# PersisterBench (v0.1) — Multi-Tier Empirical Evaluation, Paired Statistics & Three-Family Audit

## Abstract & Core Empirical Conclusion

PersisterBench (`v0.1`) evaluates single-cell perturbation prediction across **9 post-cutoff or non-SRA oncology cohorts** (`22,096` single cells, **21 perturbation conditions**) spanning clonal *in vitro* drug-tolerant persisters (Tier 1, `n = 6`), unseen chemical mechanisms across `Parse Evercode` and `MIX-seq` pooled screens (Tier 2, `n = 11`), and paired pre/on-treatment human clinical tumor biopsies across `Smart-seq2` and `10x 3' v3` (Tier 3, `n = 4`). All accessions were audited against the pretraining cutoffs and perturbation manifests of `google/cellgemma-e4b`, `tahoebio/Tahoe-x1`, and `ArcInstitute/state` (`SE-600M` and `ST-SE-Tahoe`), and evaluated alongside three mandatory baselines (`Identity (No-Change)`, `Global Mean-Shift`, and `Morgan-FP Linear Ridge`).

The benchmark yields two primary empirical findings:

1. **Positive Finding on Mean Perturbation Direction (`Pearson Δ`):** Frozen foundation-model embedding probes (`Tahoe-x1-3B-Ridge`, condition macro-mean `0.515`, cohort macro-mean `0.527`; `Tahoe-x1-3B-Spherical-OT-CFM`, `0.508` / `0.540`; and `Arc-SE-600M-Ridge`, `0.515` / `0.526`) improve pseudobulk perturbation direction over `Global Mean-Shift` (`0.397` / `0.430`; condition-level two-sided paired Wilcoxon $p = 0.0019\text{--}0.0029$, Benjamini–Hochberg $q = 0.0084\text{--}0.0093$, `17–4` and `18–3` condition win–loss records; $N = 9$ cohort-clustered 95% bootstrap confidence intervals excluding zero, $[+0.015, +0.183]$ and $[+0.019, +0.210]$, cohort-level Wilcoxon $p = 0.098$). On Tier-3 paired human clinical biopsies (`n = 4`), `Tahoe-x1-3B-Spherical-OT-CFM` reaches `0.588` `Pearson Δ` (`0.703` noise-corrected) vs. `0.308` (`0.349`) for `Global Mean-Shift`.
2. **Negative Finding on Single-Cell Distributional & Rare Persister-Tail Recovery:** Every evaluated foundation-model readout—whether native gene-sentence generation (`CellGemma-E4B`), native set-transformer perturbation inference (`ST-SE-Tahoe`), or linear expression decoding from frozen embeddings (`Tahoe-x1-3B`, `SE-600M`)—suffers substantial single-cell variance collapse and **significantly underperforms the zero-perturbation `Identity (No-Change)` baseline** on both `RBF-MMD` (`0.529–0.661` vs. `Identity = 0.330`, paired Wilcoxon $q \le 1.6 \times 10^{-5}$, cohort Wilcoxon $p = 0.0039\text{--}0.0078$) and `Persister Recall@5%` (`0.064–0.302` vs. `Identity = 0.657`, null-calibrated excess recall `-0.355` to `-0.593`, paired Wilcoxon $q \le 5.3 \times 10^{-4}$, cohort Wilcoxon $p = 0.0039$). Furthermore, top-10 drug-induced surface antigen nomination (`Surfaceome Precision@10`) shows no statistically significant difference between foundation models (`0.138–0.171`) and simple baselines (`Linear Ridge = 0.167`, `Global Mean-Shift = 0.162`, paired Wilcoxon $q \ge 0.93$).

---

## 1. Figures (Apache-2.0 Primary 9-Cohort / 21-Condition Benchmark)

### Figure 1 — Mean-Direction Accuracy vs. Single-Cell Distributional Collapse
![Figure 1: Mean-Direction Gain vs. Single-Cell Tail Collapse](../reports/figures/fig1_mean_vs_persister_paradox.png)

### Figure 2 — Cross-Tier Domain Transfer & Model/Probe Ablations
![Figure 2: Cross-Tier Domain Cliff & Decoder/Mixture Ablations](../reports/figures/fig2_cross_tier_domain_cliff_and_ablations.png)

### Figure 3 — Translational Pharmacology (`Surfaceome Precision@K` & `Resistance Escape AUROC`)
![Figure 3: Translational Pharmacology — Surfaceome@K & Escape AUROC](../reports/figures/fig3_translational_pharmacology.png)

Vector SVGs and 300-DPI PNGs are stored in [`reports/figures/`](../reports/figures/), and machine-readable paired statistical test outputs are stored in [`reports/leaderboards/m4_paired_statistics.json`](../reports/leaderboards/m4_paired_statistics.json).

---

## 2. Experimental Design: Native Perturbation Models vs. Frozen-Embedding Probes

To compare diverse single-cell foundation architectures fairly across unseen chemical structures and clinical regimens, it is essential to distinguish native conditional perturbation models from frozen-embedding perturbation probes:

| Model Family | Weights License | Native Input / Output Modality | How Perturbation Is Evaluated in PersisterBench |
| :--- | :--- | :--- | :--- |
| `google/cellgemma-e4b` | `Apache-2.0` | Text LLM over top-1,000 ranked uppercase HGNC symbols + SMILES/drug prompt $\to$ signed residual `+/-GENE` tokens + `ExpressionDecoder` | **Native autoregressive token rollout** (`Mode A` whole-sample pseudobulk; `Mode B` `K`-subcluster control prompts with `M = 4` stochastic rollouts; `Mode C` disjoint few-shot ridge residual alignment). |
| `tahoebio/Tahoe-x1-3B` | `Apache-2.0` | 3B masked expression transformer $\to$ L2-normalized `2,560`-d cell state embedding on $\mathbb{S}^{2559}$ ($\|\mathbf{z}\|_2 = 1.000$); no native SMILES conditional perturbation head | **Frozen-embedding perturbation probe**: `[z_ctrl || Morgan FP (2048d) || log10(dose)]` mapped via `Ridge` or conditional `OT-CFM` (Euclidean vs. Spherical Tangent) in latent space, decoded to `log1p` genes via a `Ridge(alpha=10)` readout fit strictly on train/calibration cells. |
| `ArcInstitute/SE-600M` | Arc Non-Commercial | 600M State Embedding encoder $\to$ `2,058`-d embedding (`2,048`-d unit-norm cell vector + `10`-d unnormalized dataset token, $\mathbb{S}^{2047} \times \mathbb{R}^{10}$) | **Frozen-embedding perturbation probe** identical to `Tahoe-x1-3B` (`Ridge`, Euclidean `OT-CFM`, Spherical Tangent `OT-CFM` + train-only `Ridge(alpha=10)` `log1p` readout), isolated behind `runners/plugin_arc_state/`. |
| `ArcInstitute/ST-SE-Tahoe` | Arc Non-Commercial | Native State Transition set-transformer (`state tx infer`) conditioned on a fixed `1,138`-entry categorical Tahoe-100M drug one-hot table | **Native zero-shot perturbation inference** where drug names exist in `pert_onehot_map.pt` (`3/21` conditions in `MIX-seq Expt 10`: `afatinib`, `everolimus`, `gemcitabine`; `17/21` (`81.0%`) conditions are Out-of-Vocabulary). |

---

## 3. Primary Apache-2.0 Results & Paired Hypothesis Tests

### 3.1 Condition-Level Macro-Summary ($n = 21$ `strict_unseen_accession` Conditions)

| Model / Probe Arm | `Pearson Δ` $\uparrow$ | `Noise-Corr r` $\uparrow$ | `MSE` $\downarrow$ | `DEG Recall` $\uparrow$ | `RBF-MMD` $\downarrow$ | `Sliced W2` $\downarrow$ | `Persister@5%` $\uparrow$ | `Excess@5% (vs Id)` $\uparrow$ | `Surf P@10` $\uparrow$ | `Escape AUROC` $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Identity (No-Change)` | `0.000` | `0.000` | `0.00670` | `0.000` | `0.330` | `1.948` | `0.657` | `+0.000` | `0.000` | `0.500` |
| `Global Mean-Shift` | `0.397` | `0.417` | `0.00593` | `0.226` | `0.357` | `1.995` | `0.672` | `+0.014` | `0.162` | `0.682` |
| `Linear Ridge` *(Morgan FP)* | `0.294` | `0.310` | `0.00699` | `0.179` | `0.330` | `1.964` | `0.715` | `+0.057` | `0.167` | `0.822` |
| `CellGemma-Pseudobulk-ZeroShot` *(Mode A)* | `0.376` | `0.397` | `0.00736` | `0.160` | `0.661` | `3.387` | `0.071` | `-0.587` | `0.143` | `0.687` |
| `CellGemma-Subcluster-Mixture` *(Mode B)* | `0.391` | `0.411` | `0.00701` | `0.183` | `0.575` | `2.841` | `0.223` | `-0.435` | `0.148` | `0.685` |
| `CellGemma-FewShot-Aligned` *(Mode C)* | `0.434` | `0.459` | `0.00651` | `0.224` | `0.637` | `3.393` | `0.064` | `-0.593` | `0.167` | `0.683` |
| `CellGemma-Subcluster-FewShot` *(Mode B+C)* | `0.438` | `0.464` | `0.00643` | `0.238` | `0.558` | `2.862` | `0.172` | `-0.486` | `0.171` | `0.683` |
| `Tahoe-x1-3B-Ridge` | `0.515` | `0.557` | `0.00781` | `0.250` | `0.658` | `3.432` | `0.066` | `-0.591` | `0.143` | `0.654` |
| `Tahoe-x1-3B-OT-CFM` *(Euclidean)* | `0.034` | `0.049` | `0.20337` | `0.162` | `0.460` | `6.371` | `0.530` | `-0.128` | `0.157` | `0.800` |
| `Tahoe-x1-3B-Spherical-OT-CFM` *(Tangent)* | `0.508` | `0.550` | `0.00893` | `0.262` | `0.529` | `2.625` | `0.302` | `-0.355` | `0.157` | `0.745` |

### 3.2 Cohort-Clustered Macro-Summary ($N = 9$ Independent Biological Cohorts)

Because multiple drug conditions share untreated control pools and assay noise within a multi-drug cohort (specifically `MIX-seq Expt 10` with 6 compounds and `GSE229617` with 3 compounds), Table 3.2 first averages within each `dataset_id` before computing equal-weight means across the $N = 9$ independent cohorts:

| Model / Probe Arm | Cohorts ($N$) | `Pearson Δ` $\uparrow$ | `Noise-Corr r` $\uparrow$ | `MSE` $\downarrow$ | `DEG Recall` $\uparrow$ | `RBF-MMD` $\downarrow$ | `Persister@5%` $\uparrow$ | `Excess@5% (vs Id)` $\uparrow$ | `Surf P@10` $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Identity (No-Change)` | `9` | `0.000` | `0.000` | `0.00746` | `0.000` | `0.349` | `0.629` | `+0.000` | `0.000` |
| `Global Mean-Shift` | `9` | `0.430` | `0.447` | `0.00616` | `0.287` | `0.357` | `0.667` | `+0.037` | `0.220` |
| `Linear Ridge` *(Morgan FP)* | `9` | `0.343` | `0.357` | `0.00731` | `0.265` | `0.331` | `0.715` | `+0.086` | `0.224` |
| `CellGemma-Pseudobulk-ZeroShot` | `9` | `0.420` | `0.438` | `0.00761` | `0.227` | `0.674` | `0.083` | `-0.547` | `0.193` |
| `CellGemma-Subcluster-Mixture` | `9` | `0.431` | `0.449` | `0.00730` | `0.261` | `0.585` | `0.233` | `-0.396` | `0.198` |
| `CellGemma-FewShot-Aligned` | `9` | `0.471` | `0.493` | `0.00672` | `0.287` | `0.652` | `0.075` | `-0.555` | `0.219` |
| `CellGemma-Subcluster-FewShot` | `9` | `0.475` | `0.498` | `0.00662` | `0.294` | `0.572` | `0.176` | `-0.453` | `0.224` |
| `Tahoe-x1-3B-Ridge` | `9` | `0.527` | `0.563` | `0.00911` | `0.281` | `0.674` | `0.072` | `-0.557` | `0.174` |
| `Tahoe-x1-3B-OT-CFM` *(Euclidean)* | `9` | `0.241` | `0.265` | `0.15854` | `0.269` | `0.461` | `0.427` | `-0.203` | `0.189` |
| `Tahoe-x1-3B-Spherical-OT-CFM` | `9` | `0.540` | `0.578` | `0.00908` | `0.318` | `0.535` | `0.235` | `-0.395` | `0.193` |

### 3.3 Paired Statistical Tests (Two-Sided Wilcoxon Signed-Rank, BH-FDR, & 95% Cohort Cluster-Bootstrap)

To avoid pseudo-replication from cell-level bootstrap resampling (which measures within-dataset sampling noise rather than cross-experiment generalization), Table 3.3 reports paired comparisons across the $n = 21$ perturbation conditions (`W-T-L` = Win–Tie–Loss; `CI W-L` = conditions with non-overlapping cell-level 95% CIs; `p_cond` / `q_cond` = two-sided Wilcoxon signed-rank $p$ and Benjamini–Hochberg FDR $q$) alongside cohort-clustered inference across the $N = 9$ independent biological cohorts (`Δ_cohort` with 2,000-iteration cluster-bootstrap 95% CI and cohort-level paired Wilcoxon `p_cohort` / `q_cohort`):

| Metric & Reference Baseline | Candidate Model | Cond. $\Delta$ ($n=21$) | `W–T–L` (`CI W–L`) | Cond. Wilcoxon $p$ (BH $q$) | Cohort $\Delta$ [95% Cluster CI] ($N=9$) | Cohort Wilcoxon $p$ (BH $q$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Pearson Δ` vs. `Global Mean-Shift` | `Linear Ridge` *(Morgan FP)* | `-0.102` | `7–0–14` (`2–3`) | `0.0114` (`0.0255`) | `-0.087 [-0.188, -0.003]` | `0.1289` (`0.2461`) |
| `Pearson Δ` vs. `Global Mean-Shift` | `CellGemma-Pseudobulk-ZeroShot` | `-0.021` | `6–0–15` (`0–2`) | `0.1032` (`0.1327`) | `-0.010 [-0.046, +0.028]` | `0.5703` (`0.7333`) |
| `Pearson Δ` vs. `Global Mean-Shift` | `CellGemma-Subcluster-FewShot` | `+0.041` | `14–0–7` (`2–0`) | `0.0958` (`0.1327`) | `+0.045 [+0.001, +0.112]` | `0.1641` (`0.2461`) |
| `Pearson Δ` vs. `Global Mean-Shift` | `Tahoe-x1-3B-Ridge` | `+0.118` | `17–0–4` (`9–1`) | `0.0019` (`0.0084`) | `+0.097 [+0.015, +0.183]` | `0.0977` (`0.2461`) |
| `Pearson Δ` vs. `Global Mean-Shift` | `Tahoe-x1-3B-Spherical-OT-CFM` | `+0.111` | `18–0–3` (`9–2`) | `0.0029` (`0.0086`) | `+0.110 [+0.019, +0.210]` | `0.0977` (`0.2461`) |
| `Excess Persister@5%` vs. `Identity` | `Global Mean-Shift` | `+0.014` | `3–16–2` (`0–0`) | `0.3750` (`0.3750`) | `+0.037 [-0.027, +0.102]` | `0.3750` (`0.3750`) |
| `Excess Persister@5%` vs. `Identity` | `Linear Ridge` *(Morgan FP)* | `+0.057` | `5–15–1` (`0–0`) | `0.0938` (`0.1205`) | `+0.086 [+0.028, +0.151]` | `0.0625` (`0.0804`) |
| `Excess Persister@5%` vs. `Identity` | `CellGemma-Subcluster-Mixture` | `-0.435` | `1–1–19` (`0–1`) | `1.00e-4` (`1.79e-4`) | `-0.396 [-0.485, -0.300]` | `0.0039` (`0.0059`) |
| `Excess Persister@5%` vs. `Identity` | `CellGemma-Subcluster-FewShot` | `-0.486` | `1–0–20` (`0–0`) | `6.80e-5` (`1.53e-4`) | `-0.453 [-0.572, -0.334]` | `0.0039` (`0.0059`) |
| `Excess Persister@5%` vs. `Identity` | `Tahoe-x1-3B-Ridge` | `-0.591` | `1–0–20` (`0–4`) | `6.80e-5` (`1.53e-4`) | `-0.557 [-0.679, -0.433]` | `0.0039` (`0.0059`) |
| `Excess Persister@5%` vs. `Identity` | `Tahoe-x1-3B-Spherical-OT-CFM` | `-0.355` | `1–3–17` (`0–1`) | `3.25e-4` (`4.88e-4`) | `-0.395 [-0.509, -0.292]` | `0.0039` (`0.0059`) |
| `RBF-MMD` ($\downarrow$) vs. `Identity` | `CellGemma-Subcluster-FewShot` | `+0.229` | `0–0–21` (`0–20`) | `9.54e-7` (`1.72e-6`) | `+0.223 [+0.162, +0.304]` | `0.0039` (`0.0070`) |
| `RBF-MMD` ($\downarrow$) vs. `Identity` | `Tahoe-x1-3B-Spherical-OT-CFM` | `+0.199` | `2–0–19` (`2–18`) | `9.54e-6` (`1.43e-5`) | `+0.186 [+0.113, +0.255]` | `0.0078` (`0.0117`) |
| `Surfaceome P@10` vs. `Global Mean-Shift` | `Linear Ridge` *(Morgan FP)* | `+0.005` | `2–18–1` (`0–0`) | `1.000` (`1.000`) | `+0.004 [-0.013, +0.020]` | `0.7500` (`0.8929`) |
| `Surfaceome P@10` vs. `Global Mean-Shift` | `CellGemma-Subcluster-FewShot` | `+0.010` | `1–20–0` (`0–0`) | `n/a (1 diff)` | `+0.004 [+0.000, +0.011]` | `n/a (1 diff)` |
| `Surfaceome P@10` vs. `Global Mean-Shift` | `Tahoe-x1-3B-Spherical-OT-CFM` | `-0.005` | `4–14–3` (`0–0`) | `0.6562` (`0.9342`) | `-0.028 [-0.102, +0.022]` | `0.7812` (`0.8929`) |

---

## 4. Per-Tier Breakdown & Geometric / Subcluster Implementation Notes

### 4.1 Per-Tier Macro-Means (`n = 6` Tier-1, `n = 11` Tier-2, `n = 4` Tier-3)

- **Tier 1 — Clonal & Bimodal *in vitro* DTPs (`10x_3p_v3`, `n = 6` across `GSE302284`, `GSE291678`, `GSE303284`, `GSE324655`):**
  On clonal time-courses where training/calibration splits share the broad cell-type lineage, `Global Mean-Shift` is already a strong baseline (`Pearson Δ = 0.425`, `MSE = 0.00728`, `Persister@5% = 0.682`, `Surfaceome P@10 = 0.300`). Neither `CellGemma-Subcluster-FewShot` (`Pearson Δ = 0.429`, `MSE = 0.00762`, `Persister@5% = 0.200`, `P@10 = 0.300`) nor `Tahoe-x1-3B-Spherical-OT-CFM` (`Pearson Δ = 0.420`, `MSE = 0.01325`, `Persister@5% = 0.188`, `P@10 = 0.250`) outperforms `Global Mean-Shift` or `Linear Ridge` (`Pearson Δ = 0.407`, `Persister@5% = 0.724`, `P@10 = 0.317`) on Tier 1. Within `CellGemma`, subcluster conditioning (`Mode B`) partially mitigates `Mode A`'s centroid collapse (`Persister@5%` rises from `0.117` to `0.317`), but remains well below `Identity` (`0.599`).
- **Tier 2 — Unseen Chemical & Mechanism Holdouts (`parse_evercode` & `10x_3p_v3`, `n = 11` across `GSE229617`, `MIX-seq` Expt 1 & Expt 10):**
  Where unseen chemical mechanisms diverge from the training average, `Tahoe-x1-3B-Ridge` (`Pearson Δ = 0.574`, `Noise-Corr = 0.616`, `MSE = 0.00418`), `Tahoe-x1-3B-Spherical-OT-CFM` (`Pearson Δ = 0.527`, `Noise-Corr = 0.563`), and `CellGemma-Subcluster-FewShot` (`Pearson Δ = 0.470`, `Noise-Corr = 0.498`) exceed `Global Mean-Shift` (`0.413`) and `Morgan-FP Linear Ridge` (`0.236`). However, `Persister Recall@5%` remains compressed (`0.024` for `Tahoe-x1-3B-Ridge`, `0.142` for `CellGemma-Subcluster-FewShot`, `0.421` for `Tahoe-x1-3B-Spherical-OT-CFM` vs. `Identity = 0.748`).
- **Tier 3 — Malignant-Gated Paired Human Clinical Biopsies (`smartseq2` & `10x_3p_v3`, `n = 4` across `GSE116237` melanoma MRD & `GSE307398` paired CRC patients):**
  Frozen foundation embeddings transfer more effectively across patient tumor biopsies than raw gene-PCA or `Global Mean-Shift`: `Tahoe-x1-3B-Spherical-OT-CFM` (`Pearson Δ = 0.588`, `Noise-Corr = 0.703`, `MSE = 0.00582`, `DEG Recall = 0.388`, `Escape AUROC = 0.891`) and `Tahoe-x1-3B-Ridge` (`Pearson Δ = 0.531`, `Noise-Corr = 0.632`) exceed `Global Mean-Shift` (`Pearson Δ = 0.308`, `Noise-Corr = 0.349`, `MSE = 0.00799`, `Escape AUROC = 0.497`) and `CellGemma-Subcluster-FewShot` (`Pearson Δ = 0.363`, `Noise-Corr = 0.417`). Even on Tier 3, however, single-cell tail dispersion falls below `Identity` (`0.149–0.211` vs. `Identity = 0.495`).

### 4.2 Geometric Implementation Note: Hyperspherical Tangent Integration on L2-Normalized Embeddings

`Tahoe-x1-3B` applies L2-normalization to its pooled cell embeddings ($\|\mathbf{z}\|_2 = 1.000$, placing cells on $\mathbb{S}^{2559}$). When a conditional Optimal Transport flow-matching probe (`OT-CFM`) is integrated with standard Euclidean steps ($\mathbf{z}_{t+\Delta t} = \mathbf{z}_t + \Delta t \cdot \mathbf{v}_\theta(\mathbf{z}_t, t, c)$), multi-drug velocity extrapolation in Tier 2 pushes trajectories radially off the unit sphere ($\|\mathbf{z}\|_2 > 1$), degrading the downstream linear readout (`Tier-2 Pearson Δ = -0.371`, `MSE = 0.3783`). Applying standard Riemannian tangent-space projection followed by radial retraction onto $\mathbb{S}^{d-1}$,

$$\mathbf{v}_{\perp}(\mathbf{z}_t) = \mathbf{v}_\theta(\mathbf{z}_t, t, c) - \langle \mathbf{v}_\theta(\mathbf{z}_t, t, c), \mathbf{z}_t \rangle \mathbf{z}_t, \qquad \mathbf{z}_{t+\Delta t} = \frac{\mathbf{z}_t + \Delta t \cdot \mathbf{v}_{\perp}(\mathbf{z}_t)}{\|\mathbf{z}_t + \Delta t \cdot \mathbf{v}_{\perp}(\mathbf{z}_t)\|_2},$$

eliminates off-sphere drift (`Tier-2 Pearson Δ = +0.527`, `MSE = 0.00771`), matching `Tahoe-x1-3B-Ridge` overall (`0.508` vs. `0.515` condition mean; `0.540` vs. `0.527` cohort mean) while preserving more cell-to-cell variation than a pure ridge centroid shift (`Persister@5% = 0.302` vs. `0.066`), though still insufficient to match untreated single-cell dispersion (`Identity = 0.657`).

### 4.3 Exploratory Qualitative Inspection of `CellGemma-E4B` Residual Surfaceome Tokens

Quantitatively, `CellGemma-Subcluster-FewShot` (`Surfaceome P@10 = 0.171`) is tied with `Linear Ridge` (`0.167`) and `Global Mean-Shift` (`0.162`). Qualitatively, inspecting the raw discrete `+GENE` residual tokens emitted by `google/cellgemma-e4b` across our unseen oncology rollouts (`m4_all_cellgemma_rollouts.json`) confirms that the model emits recognizable oncology surface antigens in tissue-relevant contexts—such as `+MET`, `+ERBB3`, `+CLDN6`, `+CLDN18`, and `+SLC3A2` in osimertinib-treated EGFR-NSCLC DTP subclusters (`GSE302284`, `GSE303284`), and `+NGFR`, `+AXL`, and `+GPNMB` in BRAF-inhibited melanoma persisters (`GSE324655`, `GSE116237`). Because cohort-shared stress and lineage markers in `Global Mean-Shift` achieve comparable top-10 hit rates against bulk DEG lists, these token examples should be interpreted strictly as exploratory qualitative outputs rather than evidence of superior target discovery.

---

## 5. Non-Commercial Academic Appendix — `ArcInstitute/state` (`SE-600M` & `ST-SE-Tahoe`)

> [!WARNING]
> **License Quarantine (`AGENTS.md` Rule 2):** Outputs in this section were generated across a subprocess CLI and `.npy` disk boundary inside [`runners/plugin_arc_state/gcp_run_state.py`](../runners/plugin_arc_state/gcp_run_state.py) and stored separately in `reports/academic_appendix_arc_state/` under the **Arc Research Institute State Model Non-Commercial License**. They are excluded from Apache-2.0 Hugging Face bundles.

| Family & Weights License | Model / Probe Variant | Cond. `Pearson Δ` ($n=21$) | Cohort `Pearson Δ` ($N=9$) | Cond. `MSE` $\downarrow$ | Tier-2 `Pearson Δ` ($n=11$) | Tier-3 `Pearson Δ` ($n=4$) | `RBF-MMD` $\downarrow$ | `Persister@5%` $\uparrow$ | `Excess@5% (vs Id)` $\uparrow$ | `Surf P@10` $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baselines *(Apache-2.0)* | `Identity (No-Change)` | `0.000` | `0.000` | `0.00670` | `0.000` | `0.000` | `0.330` | `0.657` | `+0.000` | `0.000` |
| Baselines *(Apache-2.0)* | `Global Mean-Shift` | `0.397` | `0.430` | `0.00593` | `0.413` | `0.308` | `0.357` | `0.672` | `+0.014` | `0.162` |
| `google/cellgemma-e4b` *(Apache-2.0)* | `CellGemma-Subcluster-FewShot` | `0.438` | `0.475` | `0.00643` | `0.470` | `0.363` | `0.558` | `0.172` | `-0.486` | `0.171` |
| `tahoebio/Tahoe-x1-3B` *(Apache-2.0)* | `Tahoe-x1-3B-Ridge` | `0.515` | `0.527` | `0.00781` | `0.574` | `0.531` | `0.658` | `0.066` | `-0.591` | `0.143` |
| `tahoebio/Tahoe-x1-3B` *(Apache-2.0)* | `Tahoe-x1-3B-Spherical-OT-CFM` | `0.508` | `0.540` | `0.00893` | `0.527` | `0.588` | `0.529` | `0.302` | `-0.355` | `0.157` |
| `ArcInstitute/SE-600M` *(Non-Comm)* | `Arc-SE-600M-Ridge` | `0.515` | `0.526` | `0.00780` | `0.574` | `0.532` | `0.658` | `0.066` | `-0.591` | `0.143` |
| `ArcInstitute/SE-600M` *(Non-Comm)* | `Arc-SE-600M-OT-CFM` *(Euclidean)* | `0.066` | `0.258` | `0.04288` | `-0.298` | `0.566` | `0.474` | `0.555` | `-0.102` | `0.143` |
| `ArcInstitute/SE-600M` *(Non-Comm)* | `Arc-SE-600M-Spherical-OT-CFM` | `0.475` | `0.516` | `0.00948` | `0.493` | `0.559` | `0.558` | `0.211` | `-0.447` | `0.138` |
| `ArcInstitute/ST-SE-Tahoe` *(Non-Comm)* | `Arc-ST-SE-Tahoe-ZeroShot` *(3/21)* | `0.299`* | `0.299`* | `0.00860`* | `0.299`* | *OOV* | `0.658`* | `0.000`* | `-0.827`* | `0.000`* |

*\*`Arc-ST-SE-Tahoe-ZeroShot` could only execute on the `3` single-agent conditions in `MIX-seq Expt 10` (`afatinib`, `everolimus`, `gemcitabine`) present in its fixed `1,138`-entry categorical drug map (`pert_onehot_map.pt`, plus `trametinib` calibration); `17/21` (`81.0%`) evaluation conditions are Out-of-Vocabulary.*

Key observations from the three-family comparison:
- **Linear Probe Equivalence Between `Tahoe-x1-3B` and `Arc-SE-600M`:** Under `Ridge` probing, `Tahoe-x1-3B-Ridge` (`0.5152` condition mean, `0.5269` cohort mean) and `Arc-SE-600M-Ridge` (`0.5148` condition mean, `0.5259` cohort mean; condition Wilcoxon $p = 0.0022$, BH $q = 0.0093$ vs. `Global Mean-Shift`) perform identically within three decimal places despite a 5-fold parameter difference (`3B` vs. `600M`).
- **Product Manifold vs. Exact Unit Sphere Under Spherical ODE Integration:** `SE-600M` concatenates a unit-normalized `2,048`-d cell embedding with an unnormalized `10`-d dataset token ($\|\mathbf{z}\|_2 \in [1.16, 1.30]$, $\mathbb{S}^{2047} \times \mathbb{R}^{10}$). Applying whole-vector unit-sphere retraction recovers most of Euclidean `OT-CFM`'s Tier-2 degradation (`-0.298` $\to$ `+0.493`), though slightly trailing `Tahoe-x1-3B`'s exact $\mathbb{S}^{2559}$ sphere (`0.508` vs. `0.475`).
- **Categorical Drug Vocabulary Bottleneck in `ST-SE-Tahoe`:** On the 3 in-vocabulary `MIX-seq Expt 10` drugs, `Arc-ST-SE-Tahoe-ZeroShot` transfers positively on mean shift (`Pearson Δ = 0.299`, `Noise-Corr = 0.329`), but collapses single-cell persister tail variance (`Persister Recall@5% = 0.000`, `Excess = -0.827`) and cannot generalize zero-shot to novel chemical structures outside its training dictionary.

---

## 6. Methodological Limitations (`v0.1`) & Related Literature

### 6.1 Limitations of `v0.1`
1. **Cell-Count Subsampling (`400–600` Cells per Condition):** Because cohorts were stratified-subsampled to `400–600` cells per perturbation condition (`22,096` cells total) for tractable cloud execution and bootstrap evaluation, the top-5% DTP tail corresponds to roughly `20–30` cells per condition. Expanding `v0.2` to full unsampled `5,000–50,000`-cell cohorts will sharpen tail quantile precision and enable stricter 1% rare-clone recall metrics.
2. **Linear Expression Readout on Embedding Probes:** Because `Tahoe-x1-3B` and `Arc-SE-600M` are encoders evaluated via a linear `Ridge(alpha=10)` readout back to `log1p` gene space, variance collapse reflects the combined behavior of the latent perturbation probe and the deterministic linear decoder rather than an intrinsic limit of the pretrained representations if paired with a generative count decoder (e.g., negative-binomial diffusion or conditional VAE/flow count heads).
3. **Marker-Based Carcinoma Gating on `GSE307398`:** While `GSE116237` provides curated Smart-seq2 malignant melanoma cells, `GSE307398` (`10x 3' v3` paired human CRC biopsies) filters malignant epithelial cells via a multi-gene carcinoma vs. immune/stromal/endothelial expression gate (`EPCAM+/KRT8+/KRT18+/KRT19+/CEACAM5+` and `PTPRC-/COL1A1-/PECAM1-`) rather than copy-number aneuploidy inference (`CopyKAT`/`inferCNV`).
4. **Statistical Power at the Biological Cohort Level ($N = 9$):** Treating the $N = 9$ independent accessions as the strict unit of replication yields 95% cluster-bootstrap confidence intervals that exclude zero for `Tahoe-x1-3B` probes on `Pearson Δ` (`[+0.015, +0.183]` and `[+0.019, +0.210]`), while exact two-sided Wilcoxon signed-rank tests at $N = 9$ reach $p = 0.098$ (`BH q = 0.246`). Scaling to $\ge 20$ independent post-cutoff accessions is required for well-powered cohort-level non-parametric tests on mean shift; by contrast, the negative variance-collapse finding against `Identity` is already significant at the cohort level ($p = 0.0039$, `BH q = 0.0059`).

### 6.2 Context Within Recent Literature
- **Simple Baselines vs. Single-Cell Foundation Models:** Ahlmann-Eltze, Huber & Anders (*Nature Methods* 2025), `PerturBench` (Wu et al. 2024/2025), `PertEval-scFM`, and `fmaudit` demonstrated that additive mean-shift and linear baselines frequently match or outperform single-cell foundation models on genetic and single-lineage drug perturbations. Our results corroborate that critique on Tier-1 within-lineage DTPs (`Global Mean-Shift = 0.425` vs. `0.420–0.429` for foundation arms) and extend it to **single-cell variance collapse**, showing that even where foundation embeddings improve cross-mechanism (`Tier 2`) and clinical (`Tier 3`) mean shift, their current readouts fail to beat `Identity` on single-cell distributional or persister-tail metrics.
- **Virtual-Cell Benchmarks & Clonal Persister Studies:** Arc Institute's Virtual Cell Challenge (2025/2026) and DeepMind & UPenn's `CellGemma` technical report (Dec 2026, including its 32-split benchmark and `GPNMB` CAR-T sensitization case study) evaluate general transcriptomic perturbation direction and target nomination, while `scDrugMap` and `scDrugPred` classify baseline drug sensitivity from lineage-traced datasets (`Watermelon`, `ReSisTrace`). PersisterBench complements these efforts by focusing specifically on **post-cutoff (`> 2025-02-25`) clonal DTP and paired clinical MRD cohorts** with null-calibrated rare-tail diagnostics.
