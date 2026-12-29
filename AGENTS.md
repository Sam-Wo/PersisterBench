---
description: Core bio-ML engineering, memory-safety, model-prompting, and licensing rules for the PersisterBench repository.
---

# Workspace Rules — PersisterBench

## 1. Local Memory & Large-File Protection (CRITICAL)
- **NEVER load real `.h5ad`, `.mtx`, `.bam`, or multi-megabyte `.parquet` datasets in local agent shell commands or tests.** Real single-cell shards exceed 10–50 GB and will trigger host OOM freezes.
- Run all local unit tests, schema checks, and shape validations exclusively against `fixtures/mock_50cells_200genes.h5ad`.
- When inspecting remote or downloaded production `.h5ad` metadata on disk, open strictly in backed read-only mode (`anndata.read_h5ad(path, backed="r")`) and slice `.obs.head(5)` or `.var.head(5)`—never materialize `adata.X[:]` into local RAM.
- Heavy preprocessing, `CopyKAT`/`inferCNV` filtering, and GPU inference MUST be dispatched through remote CLI jobs (`modal run ...`, `sky launch ...`, or TPU SSH scripts), never executed synchronously on the local IDE host.

## 2. Dependency & License Isolation
- Use `uv` for all Python package and virtual environment management (`uv sync`, `uv run pytest`). Do not mix raw `pip install` or `conda` into the root environment.
- **Strict License Firewall:** The core `persister_bench` package, `runners/cellgemma/`, and `runners/tahoex1/` are licensed under **Apache-2.0**. `ArcInstitute/state` weights carry a **non-commercial** license: NEVER import `arc_state` or `state` inside `src/persister_bench/`. All `STATE` interaction must live inside `runners/plugin_arc_state/` and exchange data solely via `.h5ad` / `.npy` files on disk.
- Do not install `mosaicml-composer`, `flash-attn`, or `transformers` into the root `pyproject.toml`; keep model-specific dependencies isolated inside their respective `runners/<model>/` projects or Dockerfiles.

## 3. Scientific & Model-Specific Invariants
- **No Silent Data Leakage:** Every dataset split config MUST carry an explicit `leakage_status` tag audited against the published training manifests of `CellGemma`, `Arc STATE`, and `Tahoe-100M`. Never compute `mean_delta_global`, HVG lists, PCA projections, or Ridge weights across test cells or test donors.
- **Clinical Biopsy Purity (Tier 3):** Never run perturbation metrics on unseparated whole-biopsy pseudobulk. Tier 3 evaluation scripts must assert `adata.obs["is_malignant_confirmed"].all()` unless explicitly testing microenvironment shift controls.
- **`CellGemma` Prompt Integrity (`google/cellgemma-e4b`):**
  - Never alter the exact Gemma 4 turn template (`<|turn>user\n{prompt}\n<|turn>model\n`), section ordering (`preamble` -> perturbation -> `Source:` -> `Mean Global prediction:` -> `Target:`), or `add_special_tokens=False`.
  - Never inject system prompts, `<|think|>` tokens, or lowercase/Ensembl gene IDs into `CellGemma` inputs (uppercase protein-coding HGNC symbols only).
  - Always match `mean_delta_global.json` to the exact `ExpressionDecoder` loaded.
- **Mandatory Baselines:** Any PR or script generating model benchmark tables must simultaneously compute and display the `Identity (No-Change)`, `Global Mean-Shift`, and `Linear Ridge` baselines on the exact same cell splits.

## 4. Coding Style, Verification & Cloud Cost Hygiene
- Target Python 3.11+, strict type hints on public functions, `polars` / `duckdb` over `pandas` for large tabular joins, and `ruff` formatting.
- Before marking any implementation task complete, run `uv run pytest tests/ -q` against the synthetic fixture and verify zero warnings or schema violations.
- Any cloud GPU script (`SkyPilot` YAML or `Modal` app) MUST enforce explicit timeout ceilings (`timeout=3600` or `--autodown`) and write intermediate embeddings/predictions incrementally to persistent storage (Cloudflare R2 / GCS / Volume) so spot preemptions never lose completed shards.