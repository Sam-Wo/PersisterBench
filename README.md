# PersisterBench: Single-Cell Pharmacology & Clinical Escape Benchmark

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Sam--Wo%2FPersisterBench-FFD21E.svg)](https://huggingface.co/datasets/Sam-Wo/PersisterBench)

**PersisterBench** is a leakage-audited, multi-tier single-cell perturbation benchmark testing whether modern virtual-cell foundation models accurately predict **rare ($\le 5\text{--}10\%$) drug-tolerant persister (DTP)** survivor subpopulations, **cross-assay clinical tumor transitions** (`Parse Evercode` $\to$ `10x Genomics` / `Smart-seq2`), and **translational oncology targets** (drug-upregulated cell-surface antigens for sequential ADC/bispecific therapy and ABC-efflux / RTK-bypass escape programs).

- **Full Empirical Write-Up & 3-Family Comparison (with Figures):** [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)
- **Benchmark Dataset Card:** [docs/DATASET_CARD.md](docs/DATASET_CARD.md)
- **Cloud Execution Guide (GCP / Modal / SkyPilot):** [docs/REMOTE_EXECUTION_GUIDE.md](docs/REMOTE_EXECUTION_GUIDE.md)
- **Technical Specification:** [SPEC.md](SPEC.md)
- **Interactive Spherical Flow & Subcluster Animation (Live Web Demo):** [https://sam-wo.github.io/PersisterBench/interactive_explainer.html](https://sam-wo.github.io/PersisterBench/interactive_explainer.html) *(source: [docs/interactive_explainer.html](docs/interactive_explainer.html))*
- **Optional Non-Commercial Academic Plugin (`ArcInstitute/state`):** [runners/plugin_arc_state/README.md](runners/plugin_arc_state/README.md)

![PersisterBench Spherical Tangent Flow Animation](reports/figures/fig0_spherical_flow_animation.gif)

![PersisterBench Visual Explainer](reports/figures/fig0_virtual_cell_architecture_explainer.png)

---

## Core Scientific Takeaways (9 Strictly Unseen Cohorts, `22,096` Cells, 21 Perturbation Conditions)

1. **Spherical Tangent Flow Matching Wins Single-Cell & Clinical Biopsy Transfer (`Tahoe-x1-3B-Spherical-OT-CFM`):**
   `tahoebio/Tahoe-x1` L2-normalizes cell embeddings onto $\mathbb{S}^{2559}$ ($\|\mathbf{z}\|_2 = 1$). Projecting RK2 Optimal Transport flow-matching velocities onto the local tangent space ($\mathbf{v}_{\perp} = \mathbf{v} - (\mathbf{v}^\top \hat{\mathbf{u}})\hat{\mathbf{u}}$) with geodesic retraction flips Tier-2 (`n = 11` compounds) `Pearson` $\Delta$ from `-0.371` to **`+0.527`**, slashes Tier-2 `MSE` **49$\times$** (`0.3783` $\to$ **`0.00771`**), boosts Tier-2 `Persister Recall@5%` **17.3$\times$** over `Ridge` (`0.024` $\to$ **`0.421`**), leads overall `Directional DEG Recall` (**`0.262`**), and sweeps **#1 on Tier-3 paired human clinical biopsies (`n = 4` across `Smart-seq2` melanoma MRD & `10x 3' v3` paired human CRC patients)** with **`0.588` `Pearson` $\Delta$** (**`0.703` noise-corrected**, 2$\times$ `Global Mean-Shift`), **`0.00582` `MSE`**, and **`0.891` `Resistance Escape AUROC`**.
2. **Subcluster-Conditioned Prompting + Few-Shot Decoder Alignment (`google/cellgemma-e4b`):**
   Standard pseudobulk prompting (`CellGemma-Pseudobulk-ZeroShot`) collapses single-cell variance onto centroid point masses (`Persister Recall@5% = 0.071`). Conditioning prompts on zero-leakage control subclusters plus disjoint cross-assay ridge calibration (`CellGemma-Subcluster-FewShot`) achieves the **#1 lowest `MSE` (`0.00643`) among all 11 foundation-model variants** and **#1 `Surfaceome Precision@10` (`0.171`) across all models and baselines**, while `Mode B` (`Subcluster-Mixture`) lifts rare persister recovery **3.1$\times$** (`0.071` $\to$ **`0.223`**; `0.500` on `GSE302284` EGFR-NSCLC osimertinib DTPs).
3. **3-Family Foundation Comparison (`CellGemma-E4B`, `Tahoe-x1-3B`, `ArcInstitute/state` `SE-600M` & `ST-SE-Tahoe`):**
   Under linear `Ridge` heads, `Tahoe-x1-3B-Ridge` (`0.5152`) and `Arc-SE-600M-Ridge` (`0.5148`) tie to three decimal places across 21 conditions. Under single-cell Spherical Tangent OT-CFM, `Tahoe-x1-3B`'s exact unit sphere ($\mathbb{S}^{2559}$) outperforms `SE-600M`'s product manifold ($\mathbb{S}^{2047} \times \mathbb{R}^{10}$) on both overall (`0.508` vs. `0.475`) and clinical Tier-3 (`0.588` vs. `0.559`) accuracy under a permissive **Apache-2.0** license, while `ST-SE-Tahoe`'s fixed `1,138`-entry categorical vocabulary is Out-of-Vocabulary on **17 of 21 (`81%`)** oncology conditions (`0.299` zero-shot `Pearson` $\Delta$ on the 3 in-vocab `MIX-seq` compounds).

---

## Repository Layout & Strict License Firewall

```text
persister_bench/
├── configs/
│   ├── datasets.yaml               # 18 leakage-audited GEO/SRA/Figshare accessions (Tiers 1–3)
│   ├── gene_panels.yaml            # SURFY/HPA surfaceome, DTP markers, efflux/RTK escape panels
│   └── splits/                     # Deterministic donor-, clonal-, chemical-, and patient-holdout splits
├── docs/
│   ├── BENCHMARK_REPORT.md         # Full 9-cohort / 21-condition write-up, tables & 3-family audit
│   ├── DATASET_CARD.md             # Hugging Face benchmark dataset card & multi-tier tables
│   └── REMOTE_EXECUTION_GUIDE.md   # Ephemeral GCP L4, Modal, and SkyPilot cloud runbooks
├── fixtures/
│   └── mock_50cells_200genes.h5ad  # Deterministic 50x200 synthetic fixture for fast local CI
├── reports/
│   ├── figures/                    # 300-DPI PNG + vector SVG publication Figures 1–3
│   └── leaderboards/               # 21 schema-validated Apache-2.0 .parquet & .json leaderboards
├── runners/
│   ├── cellgemma/                  # Isolated Apache-2.0 runner for google/cellgemma-e4b
│   ├── tahoex1/                    # Isolated Apache-2.0 runner for tahoebio/Tahoe-x1-3B
│   └── plugin_arc_state/           # STRICTLY ISOLATED Non-Commercial plugin (ArcInstitute/state)
├── scripts/
│   ├── gcp_m4_multitier_sweep.py   # End-to-end 9-cohort / 21-condition cloud sweep worker
│   ├── generate_m4_figures.py      # Publication figure renderer (reads summary Parquets only)
│   └── publish_huggingface_dataset.py # Apache-2.0 Hugging Face Hub bundler & uploader
├── src/persister_bench/            # Core Apache-2.0 schema, baselines, adapters, metrics, ablations
└── tests/                          # 77 local unit & AST firewall tests (<10s, zero real .h5ad RAM)
```

> **Apache-2.0 vs. Non-Commercial Firewall:** `src/persister_bench/`, `runners/cellgemma/`, `runners/tahoex1/`, and all primary artifacts under `reports/leaderboards/` are licensed under **Apache-2.0**. `ArcInstitute/state` weights and outputs carry a non-commercial academic license, live exclusively inside `runners/plugin_arc_state/` (with supplemental gitignored outputs under `reports/academic_appendix_arc_state/`), and are automatically blocked by `scripts/publish_huggingface_dataset.py` from entering Apache-2.0 Hugging Face bundles.

---

## Local Quickstart & Verification

All local package management uses [`uv`](https://docs.astral.sh/uv/) and runs tests strictly against the 120-KiB synthetic fixture (`fixtures/mock_50cells_200genes.h5ad`):

```powershell
# Sync isolated root environment (no torch/transformers/composer/arc-state bloat)
uv sync

# Run full test suite with warnings-as-errors + lint/format checks
uv run pytest tests/ -q -W error
uv run ruff check .
uv run ruff format --check .

# Re-render Figures 1–3 from the 21 standardized .parquet leaderboards
uv run python scripts/generate_m4_figures.py `
  --parquet (Get-ChildItem reports/leaderboards/tier*.parquet).FullName `
  --out-dir reports/figures
```
