# PersisterBench: Single-Cell Pharmacology & Clinical Escape Benchmark

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Sam--Wo%2FPersisterBench-FFD21E.svg)](https://huggingface.co/datasets/Sam-Wo/PersisterBench)

**PersisterBench** is a leakage-audited, multi-tier single-cell perturbation benchmark testing whether modern virtual-cell foundation models accurately predict **rare ($\le 5\text{--}10\%$) drug-tolerant persister (DTP)** survivor subpopulations, **cross-assay clinical tumor transitions** (`Parse Evercode` $\to$ `10x Genomics` / `Smart-seq2`), and **translational oncology targets** (drug-upregulated cell-surface antigens for sequential ADC/bispecific therapy and ABC-efflux / RTK-bypass escape programs).

- **Full Empirical Write-Up & 3-Family Comparison (with Figures):** [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)
- **Benchmark Dataset Card:** [docs/DATASET_CARD.md](docs/DATASET_CARD.md)
- **Cloud Execution Guide (GCP / Modal / SkyPilot):** [docs/REMOTE_EXECUTION_GUIDE.md](docs/REMOTE_EXECUTION_GUIDE.md)
- **Technical Specification:** [SPEC.md](SPEC.md)
- **Optional Non-Commercial Academic Plugin (`ArcInstitute/state`):** [runners/plugin_arc_state/README.md](runners/plugin_arc_state/README.md)

---

## Core Scientific Takeaways (5 Strictly Unseen Cohorts, 10 Perturbation Conditions)

1. **Spherical Tangent Flow Matching Fixes Hyperspherical Drift (`Tahoe-x1-3B-Spherical-OT-CFM`):**
   `tahoebio/Tahoe-x1` L2-normalizes cell embeddings onto $\mathbb{S}^{2559}$ ($\|\mathbf{z}\|_2 = 1$). Projecting RK2 Optimal Transport flow-matching velocities onto the local tangent space ($\mathbf{v}_{\perp} = \mathbf{v} - (\mathbf{v}^\top \hat{\mathbf{u}})\hat{\mathbf{u}}$) with geodesic retraction flips Tier-2 `Pearson` $\Delta$ from `-0.476` to **`+0.570`**, cuts Tier-2 `MSE` **133$\times$** (`0.7985` $\to$ **`0.00598`**, #1 lowest across all models and baselines), and achieves **`0.506` overall macro `Pearson` $\Delta$** (`0.530` noise-corrected) and **`0.9865` clinical `Resistance Escape AUROC`**.
2. **Subcluster-Conditioned Prompting + Few-Shot Decoder Alignment (`google/cellgemma-e4b`):**
   Standard pseudobulk prompting (`CellGemma-Pseudobulk-ZeroShot`) collapses single-cell variance onto centroid point masses (`Persister Recall@5% = 0.000` on `GSE302284` EGFR-NSCLC osimertinib DTPs). Conditioning prompts on zero-leakage control subclusters plus disjoint cross-assay ridge calibration (`CellGemma-Subcluster-FewShot`) restores `Persister Recall@5%` to **`0.500`**, lifts `Surfaceome P@10` by `+50%` relative (`0.20` $\to$ **`0.30`**), and leads overall `Directional DEG Recall` (**`0.260`**).
3. **Breaking the `Global Mean-Shift` Shortcut (`MIX-seq` Pan-Cancer Cell Village):**
   On single-lineage lymphoid screens (`GSE229617`), shared apoptotic stress allows a non-chemical `Global Mean-Shift` baseline to score high `Pearson` $\Delta$. On `MIX-seq` (`figshare:10298696`), where held-out test mechanisms (`trametinib` MEK, `idasanutlin` MDM2) are orthogonal to calibration drugs (`bortezomib`, `navitoclax`), `Global Mean-Shift` collapses to `~0.00` while `Tahoe-x1-3B-Spherical-OT-CFM` (`0.329` / `0.292`) and `CellGemma-Subcluster-FewShot` (`0.322` / `0.250`) recover genuine pathway signal.

---

## Repository Layout & Strict License Firewall

```text
persister_bench/
├── configs/
│   ├── datasets.yaml               # 17 leakage-audited GEO/SRA/Figshare accessions (Tiers 1–3)
│   ├── gene_panels.yaml            # SURFY/HPA surfaceome, DTP markers, efflux/RTK escape panels
│   └── splits/                     # Deterministic donor-, chemical-, and patient-holdout splits
├── docs/
│   ├── DATASET_CARD.md             # Hugging Face benchmark dataset card & multi-tier tables
│   └── REMOTE_EXECUTION_GUIDE.md   # Ephemeral GCP L4, Modal, and SkyPilot cloud runbooks
├── fixtures/
│   └── mock_50cells_200genes.h5ad  # Deterministic 50x200 synthetic fixture for fast local CI
├── reports/
│   ├── figures/                    # 300-DPI PNG + vector SVG publication Figures 1–3
│   └── leaderboards/               # Schema-validated Apache-2.0 .parquet & .json leaderboards
├── runners/
│   ├── cellgemma/                  # Isolated Apache-2.0 runner for google/cellgemma-e4b
│   ├── tahoex1/                    # Isolated Apache-2.0 runner for tahoebio/Tahoe-x1-3B
│   └── plugin_arc_state/           # STRICTLY ISOLATED Non-Commercial plugin (ArcInstitute/state)
├── scripts/
│   ├── gcp_m4_multitier_sweep.py   # End-to-end 5-cohort / 10-condition cloud sweep worker
│   ├── generate_m4_figures.py      # Publication figure renderer (reads summary Parquets only)
│   └── publish_huggingface_dataset.py # Apache-2.0 Hugging Face Hub bundler & uploader
├── src/persister_bench/            # Core Apache-2.0 schema, baselines, adapters, metrics, ablations
└── tests/                          # 74+ local unit & AST firewall tests (<10s, zero real .h5ad RAM)
```

> **Apache-2.0 vs. Non-Commercial Firewall:** `src/persister_bench/`, `runners/cellgemma/`, `runners/tahoex1/`, and all primary artifacts under `reports/leaderboards/` are licensed under **Apache-2.0**. `ArcInstitute/state` weights and outputs carry a non-commercial academic license, live exclusively inside `runners/plugin_arc_state/` (with supplemental outputs under `reports/academic_appendix_arc_state/`), and are automatically blocked by `scripts/publish_huggingface_dataset.py` from entering Apache-2.0 Hugging Face bundles.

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

# Re-render Figures 1–3 from the 10 standardized .parquet leaderboards
uv run python scripts/generate_m4_figures.py `
  --parquet (Get-ChildItem reports/leaderboards/tier*.parquet).FullName `
  --out-dir reports/figures
```

---

## Publishing to Hugging Face Hub (Private-First)

1. Create a free Hugging Face account and generate a **Write** token (`hf_...`) at `https://huggingface.co/settings/tokens`.
2. **Dry-run local bundle validation** (verifies YAML frontmatter, Parquet schemas, SHA-256 manifest, and Apache-2.0 firewall without network access):
   ```powershell
   uv run python scripts/publish_huggingface_dataset.py --dry-run
   ```
3. **Lightweight upload (~10s locally, <2 MB — dataset card, 11 `.parquet` leaderboards, figures, and split configs):**
   ```powershell
   uv pip install "huggingface_hub>=0.27.0"
   $env:HF_TOKEN = "hf_your_write_token_here"
   uv run python scripts/publish_huggingface_dataset.py `
     --repo-id "<your-hf-username>/PersisterBench" `
     --mode lightweight
   ```
   *(Creates the dataset with `private=True` by default; pass `--public` only when ready to publish publicly. To stream all 5 harmonized `.h5ad` cohorts directly from GCS without downloading to local RAM, launch an ephemeral GCP CPU worker with `scripts/gcp_hf_upload_startup.sh`.)*
