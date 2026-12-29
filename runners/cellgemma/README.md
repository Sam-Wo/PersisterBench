# Isolated CellGemma Runner (`runners/cellgemma/`)

**License:** Apache-2.0
**Model:** `google/cellgemma-e4b` (8B effective parameter Gemma 4 virtual-cell causal LM)
**Dependency Boundary:** `transformers`, `accelerate`, `torch`, and `safetensors` live strictly inside [`pyproject.toml`](pyproject.toml) / the Modal cloud image—never inside the root `persister_bench` environment.

---

## Enforced Scientific & Prompt Invariants (`SPEC.md` §5.2)

[`modal_infer.py`](modal_infer.py) validates every prompt shard before spinning up GPU weights:

1. **Exact Gemma 4 Non-Conversational Wrapper:** Prompts must start with `<bos><|turn>user\n` + verbatim `CELLGEMMA_PREAMBLE`, follow the strict monotonic order `preamble` → perturbation → `Source:` → `Mean Global prediction:` → `Target:`, and end with `\nTarget: <turn|>\n<|turn>model\n`.
2. **Zero Forbidden Tags or Non-HGNC Symbols:** System prompts (`<|turn>system`), reasoning tags (`<|think|>`), lowercase gene names, and Ensembl IDs (`ENSG...`) raise an immediate `ValueError`.
3. **Single `<bos>` Token Boundary:** Tokenizes with `add_special_tokens=False` and asserts `input_ids[0, 0] == tokenizer.bos_token_id` and `input_ids[0, 1] != tokenizer.bos_token_id`.
4. **Strict `ExpressionDecoder` Pairing:** Asserts `mean_delta_global.json["decoder_name"]` matches both the prompt bundle `decoder_name` and `--active-decoder-name` before running inference.
5. **Stochastic Posterior Sampling:** Runs $N = 16$ rollouts per condition/subcluster (`do_sample=True`, `temperature=0.7`, `max_new_tokens=8192`).
6. **Cloud Cost & Preemption Safety:** Hard `timeout=3600` (1 hour) ceiling + incremental atomic checkpointing to `/vol/persister_bench/checkpoints/cellgemma/` with `volume.commit()` after every subcluster.

---

## Experimental Modes

### 1. Mode A — `CellGemma-Pseudobulk-ZeroShot`
Whole-sample control pseudobulk (`subcluster_id="ALL"`) decoded with the stock `tahoe` `ExpressionDecoder`:

```powershell
modal run runners/cellgemma/modal_infer.py `
  --dataset-id tier2_gse229617_reh_evercode_drug_screen `
  --mode pseudobulk `
  --active-decoder-name tahoe `
  --gpu A100-80GB
```

### 2. Mode B — `CellGemma-Subcluster-Mixture`
Separate prompts per baseline Leiden control subcluster (`adata.obs["baseline_subcluster"]`), sampling $N = 16$ stochastic rollouts per subcluster and combining mixture slices proportionally to reconstruct bimodal surviving persister tails:

```powershell
modal run runners/cellgemma/modal_infer.py `
  --dataset-id tier2_gse229617_reh_evercode_drug_screen `
  --mode subcluster_mixture `
  --active-decoder-name tahoe `
  --gpu A100-80GB
```

### 3. Mode C — `CellGemma-FewShot-Aligned` (Tier 3 Cross-Assay Calibration)
Keeps the 8B `google/cellgemma-e4b` transformer completely frozen while applying lightweight `ExpressionDecoder` scale/bias parameters calibrated strictly on 3–5 held-in `seen_calibration_only` clinical control/treated biopsy pairs:

```powershell
modal run runners/cellgemma/modal_infer.py `
  --dataset-id tier3_gse266919_tnbc_chemo_ici_paired `
  --mode subcluster_mixture `
  --active-decoder-name tisch `
  --fewshot-calibration-relpath decoders/cellgemma/tisch_10x_3p_v3_calibrated.json `
  --hf-secret-name huggingface-secret
```
