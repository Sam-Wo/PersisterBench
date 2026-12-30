# PersisterBench: Single-Cell Pharmacology & Clinical Escape Benchmark (v0.1)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Sam--Wo%2FPersisterBench-FFD21E.svg)](https://huggingface.co/datasets/Sam-Wo/PersisterBench)

PersisterBench is a leakage-audited, three-tier single-cell perturbation benchmark evaluating whether virtual-cell foundation models and frozen-embedding perturbation probes recover rare ($\le 5\text{--}10\%$) drug-tolerant persister (DTP) survivor subpopulations, cross-assay clinical tumor transitions (`Parse Evercode` to `10x Genomics` and `Smart-seq2`), and drug-induced cell-surface or resistance-escape programs across 9 unseen post-cutoff / non-SRA oncology cohorts (`22,096` cells, `21` evaluation conditions).

- Empirical Report & Statistical Tables: [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)
- Dataset Card & Leakage Audit: [docs/DATASET_CARD.md](docs/DATASET_CARD.md)
- Cloud Runbook (GCP / Modal / SkyPilot): [docs/REMOTE_EXECUTION_GUIDE.md](docs/REMOTE_EXECUTION_GUIDE.md)
- Technical Specification: [SPEC.md](SPEC.md)
- Interactive Manifold & Subcluster Explainer: [https://sam-wo.github.io/PersisterBench/interactive_explainer.html](https://sam-wo.github.io/PersisterBench/interactive_explainer.html) *(source: [docs/interactive_explainer.html](docs/interactive_explainer.html))*
- Non-Commercial Academic Plugin (`ArcInstitute/state`): [runners/plugin_arc_state/README.md](runners/plugin_arc_state/README.md)

![PersisterBench Architecture Overview](reports/figures/fig0_virtual_cell_architecture_explainer.png)

---

## Summary of Empirical Findings (v0.1: 9 Unseen Cohorts, 21 Conditions, 22,096 Cells)

Evaluating all models side-by-side against three mandatory baselines (`Identity (No-Change)`, `Global Mean-Shift`, and `Linear Ridge` on `[Control PCA || RDKit Morgan FP || log10(dose)]`) yields a clear two-part result:

1. **Mean Perturbation Direction Improves Over Simple Baselines (`Pearson Δ`):**
   Across the 21 `strict_unseen_accession` conditions, frozen foundation-model embedding probes (`Tahoe-x1-3B-Ridge`, `Pearson Δ = 0.515`; `Tahoe-x1-3B-Spherical-OT-CFM`, `0.508`; and `Arc-SE-600M-Ridge`, `0.515` in the non-commercial appendix) improve pseudobulk perturbation direction over `Global Mean-Shift` (`0.397`; condition-level paired Wilcoxon $p = 0.0019\text{--}0.0029$, Benjamini–Hochberg $q = 0.0084\text{--}0.0086$, `17–4` and `18–3` win–loss splits; cohort-clustered mean difference across $N = 9$ independent cohorts $+0.097\text{ to }+0.110$, 95% cluster-bootstrap CI $[+0.015, +0.210]$, cohort Wilcoxon $p = 0.098$). Native residual gene-sentence generation (`google/cellgemma-e4b` with subcluster conditioning and disjoint few-shot calibration, `CellGemma-Subcluster-FewShot`) reaches `Pearson Δ = 0.438` (`14–7` condition wins over `Global Mean-Shift`, $p = 0.096$, cohort mean difference $+0.045$, 95% CI $[+0.001, +0.112]$).
2. **All Evaluated Foundation Readouts Collapse Single-Cell Dispersion Below the `Identity` Baseline:**
   Despite improved mean-shift direction, every evaluated foundation-model readout exhibits substantial single-cell variance collapse and performs worse than the zero-perturbation `Identity (No-Change)` baseline on single-cell distributional distance (`RBF-MMD = 0.529–0.661` vs. `Identity = 0.330`, `0–21` or `2–19` wins, paired Wilcoxon $q \le 1.6 \times 10^{-5}$; cohort Wilcoxon $p = 0.0039\text{--}0.0078$) and rare persister-tail recovery (`Persister Recall@5% = 0.064–0.302` vs. `Identity = 0.657`, null-calibrated excess recall `-0.355` to `-0.593`, paired Wilcoxon $q \le 5.3 \times 10^{-4}$; cohort Wilcoxon $p = 0.0039$). Simple additive baselines preserve untreated inter-cell dispersion by construction (`Global Mean-Shift = 0.672`, `Linear Ridge = 0.715`).
3. **Translational Surfaceome Nomination Shows Parity With Simple Baselines:**
   Quantitative top-$K$ cell-surface antigen precision (`Surfaceome Precision@10`) shows no statistically significant advantage for any foundation model over `Linear Ridge` (`0.167`) or `Global Mean-Shift` (`0.162`): `CellGemma-Subcluster-FewShot` scores `0.171` (`1` win, `20` ties, `0` losses vs. `Global Mean-Shift`), while `Tahoe-x1-3B` and `Arc-SE-600M` probes score `0.138–0.157`.
4. **Manifold Hygiene and Vocabulary Coverage Notes:**
   - *Frozen-Embedding Probes vs. Native Perturbation Inference:* `google/cellgemma-e4b` (`Apache-2.0`) and `ArcInstitute/ST-SE-Tahoe` (Non-Commercial) execute native perturbation decoders; however, `ST-SE-Tahoe`'s fixed `1,138`-drug categorical vocabulary is out-of-vocabulary on `17/21` (`81%`) oncology conditions (`Pearson Δ = 0.299`, `Persister Recall@5% = 0.000` on the `3` in-vocabulary `MIX-seq` drugs). Because `tahoebio/Tahoe-x1-3B` (`Apache-2.0`) and `ArcInstitute/SE-600M` (Non-Commercial) are cell-state encoders without native chemical-SMILES conditional decoders, we evaluate them via lightweight perturbation probes (`[Control Embedding || Morgan FP || log10(dose)]` mapped via `Ridge` or conditional `OT-CFM` into a linear `Ridge(alpha=10)` `log1p` expression readout fit strictly on training/calibration splits).
   - *Hyperspherical ODE Integration:* Because `Tahoe-x1-3B` L2-normalizes cell embeddings onto $\mathbb{S}^{2559}$ ($\|\mathbf{z}\|_2 = 1$), unconstrained Euclidean Euler/RK2 integration leaves the unit sphere during multi-drug extrapolation (Tier-2 `Pearson Δ = -0.371`, `MSE = 0.378`). Standard Riemannian tangent projection with radial retraction ($\mathbf{v}_{\perp} = \mathbf{v} - (\mathbf{v}^\top \hat{\mathbf{u}})\hat{\mathbf{u}}$) prevents off-sphere divergence, restoring `Pearson Δ` parity with `Tahoe-x1-3B-Ridge` (`0.508` vs. `0.515`) while retaining partial inter-cell spread (`Persister Recall@5% = 0.302` vs. `0.066`, though still below `Identity = 0.657`).

![PersisterBench Hypersphere ODE Hygiene](reports/figures/fig0_spherical_flow_animation.gif)

---

## Scope & Methodological Limitations (v0.1)

- **Subsampled Tail Sample Sizes:** To bound cloud preprocessing and bootstrapping memory across 21 conditions, cohorts were stratified-subsampled to `400–600` cells per perturbation condition (`22,096` cells total). At a 5% tail threshold, each condition contains roughly `20–30` persister-tail cells, limiting statistical power for subtle tail shifts.
- **Condition Multiplicity Across 9 Cohorts:** The 21 evaluation conditions are nested within $N = 9$ independent biological cohorts (e.g., 6 oncology drugs in `MIX-seq Expt 10`). Both condition-level ($n = 21$) and cohort-clustered ($N = 9$) paired Wilcoxon tests and cluster-bootstrap confidence intervals are reported in [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) and [`reports/leaderboards/m4_paired_statistics.json`](reports/leaderboards/m4_paired_statistics.json).
- **Linear Readout Bottleneck on Embedding Probes:** Both `Tahoe-x1-3B` and `Arc-SE-600M` perturbation probes decode predicted embeddings back to `log1p` gene space through a deterministic `Ridge(alpha=10)` projection, which acts as a conditional-expectation bottleneck that shrinks single-cell variance toward subpopulation centroids.
- **Marker-Based Malignant Gating in `GSE307398`:** While `GSE116237` (Smart-seq2 melanoma MRD) uses curated malignant annotations, `GSE307398` (paired human CRC biopsies) uses a strict canonical carcinoma marker gate (`EPCAM+/KRT8+/KRT18+/KRT19+/CEACAM5+` and `PTPRC-/COL1A1-/PECAM1-`) rather than full chromosomal aneuploidy calling (`CopyKAT`/`inferCNV`).

---

## Prior Art & Positioning

PersisterBench builds directly on recent critiques showing that simple mean-shift and linear baselines match or outperform current single-cell foundation models on standard genetic and chemical perturbation tasks (Ahlmann-Eltze, Huber & Anders, *Nature Methods* 2025; `PerturBench`; `PertEval-scFM`; `fmaudit`), as well as recent virtual-cell benchmarks (Arc Institute's Virtual Cell Challenge; DeepMind & UPenn's `CellGemma` technical report) and clonal DTP classifiers (`scDrugMap`, `scDrugPred`). Rather than proposing a new foundation model, PersisterBench isolates **post-cutoff oncology persister and clinical residual-disease cohorts** under an explicit pretraining-cutoff leakage audit (`Arc scBaseCount` `2025-02-25` SRA freeze, `Tahoe-100M`, `CZ CELLxGENE`) and pairs mean-direction metrics with null-calibrated persister-tail and variance-collapse diagnostics.

---

## Repository Layout & License Isolation

```text
persister_bench/
├── configs/
│   ├── datasets.yaml               # 18 leakage-audited GEO/SRA/Figshare accessions (Tiers 1–3)
│   ├── gene_panels.yaml            # SURFY/HPA surfaceome, DTP markers, efflux/RTK escape panels
│   └── splits/                     # Donor-, clonal-barcode-, chemical-, and patient-holdout splits
├── docs/
│   ├── BENCHMARK_REPORT.md         # Full 9-cohort / 21-condition report, paired Wilcoxon tests & limitations
│   ├── DATASET_CARD.md             # Hugging Face dataset card & schema documentation
│   └── REMOTE_EXECUTION_GUIDE.md   # Ephemeral GCP L4, Modal, and SkyPilot runbooks
├── fixtures/
│   └── mock_50cells_200genes.h5ad  # Deterministic 50x200 synthetic fixture for fast local CI
├── reports/
│   ├── figures/                    # 300-DPI PNG + vector SVG Figures 0–3
│   └── leaderboards/               # 21 Apache-2.0 .parquet leaderboards + m4_paired_statistics.json
├── runners/
│   ├── cellgemma/                  # Apache-2.0 runner for google/cellgemma-e4b
│   ├── tahoex1/                    # Apache-2.0 runner for tahoebio/Tahoe-x1-3B
│   └── plugin_arc_state/           # Isolated Non-Commercial plugin (ArcInstitute/state)
├── scripts/
│   ├── compute_paired_statistics.py   # Paired Wilcoxon, BH-FDR, and N=9 cohort cluster-bootstrap stats
│   ├── gcp_m4_multitier_sweep.py      # 9-cohort / 21-condition cloud evaluation worker
│   ├── generate_m4_figures.py         # Paper figure renderer (reads summary Parquets only)
│   └── publish_huggingface_dataset.py # Apache-2.0 Hugging Face Hub bundler & license firewall check
├── src/persister_bench/            # Core Apache-2.0 schema, baselines, adapters, metrics, statistics
└── tests/                          # Local unit & AST license-firewall tests (<10s, zero real .h5ad RAM)
```

> **License Firewall:** `src/persister_bench/`, `runners/cellgemma/` (`google/cellgemma-e4b`, Apache-2.0), `runners/tahoex1/` (`tahoebio/Tahoe-x1`, Apache-2.0), and all primary artifacts under `reports/leaderboards/` are licensed under **Apache-2.0**. `ArcInstitute/state` (`SE-600M`, `ST-SE-Tahoe`) carries the Arc Research Institute State Model Non-Commercial License; its runner lives exclusively inside `runners/plugin_arc_state/` (with gitignored outputs under `reports/academic_appendix_arc_state/`) and is blocked by `scripts/publish_huggingface_dataset.py` from entering Apache-2.0 distributions.

---

## Local Verification

All local dependency management uses [`uv`](https://docs.astral.sh/uv/) and executes tests exclusively against the 120-KiB synthetic fixture (`fixtures/mock_50cells_200genes.h5ad`):

```powershell
uv sync
uv run pytest tests/ -q -W error
uv run ruff check .
uv run ruff format --check .

# Recompute paired Wilcoxon / BH-FDR / N=9 cohort-clustered statistics
uv run python scripts/compute_paired_statistics.py

# Re-render Figures 1–3 from the 21 standardized .parquet leaderboards
uv run python scripts/generate_m4_figures.py `
  --parquet (Get-ChildItem reports/leaderboards/tier*.parquet).FullName `
  --out-dir reports/figures
```
