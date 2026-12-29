# SPDX-License-Identifier: Apache-2.0
"""Isolated Modal cloud GPU runner for `google/cellgemma-e4b` (Milestone 3).

Consumes pre-formatted prompt bundles (JSON or Parquet) produced by
`persister_bench.adapters.cellgemma_prep` in both experimental modes:
  - Mode A (`pseudobulk` / `CellGemma-Pseudobulk-ZeroShot`)
  - Mode B (`subcluster_mixture` / `CellGemma-Subcluster-Mixture`)
plus optional calibrated decoder weights (`CellGemma-FewShot-Aligned`).

Enforces all SPEC.md Section 5.2 and AGENTS.md Rule 3 & Rule 4 invariants:
  1. Verifies `mean_delta_global.json` decoder metadata matches the active `ExpressionDecoder`
     before loading or running the 8B (`E4B`) transformer.
  2. Verifies exact Gemma 4 turn boundaries (`<bos><|turn>user\\n` ...
     `Target: <turn|>\\n<|turn>model\\n`), section ordering
     (`preamble` -> perturbation -> `Source:` -> `Mean Global prediction:` -> `Target:`),
     uppercase HGNC symbols only, and zero `<|think|>` or `<|turn>system` tags.
  3. Tokenizes strictly with `add_special_tokens=False` and verifies no duplicate leading `<bos>`
     tokens (`input_ids[0, 0] == tokenizer.bos_token_id` and
     `input_ids[0, 1] != tokenizer.bos_token_id`).
  4. Samples `N = 16` stochastic rollouts per condition/subcluster (`do_sample=True`,
     `temperature=0.7`, `max_new_tokens=8192`).
  5. Enforces a hard 1-hour cloud timeout (`timeout=3600`) and checkpoints every completed
     subcluster's 16 rollout strings + decoded `.npy` predictions incrementally to
     `/vol/persister_bench/checkpoints/cellgemma/` followed immediately by `volume.commit()`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import modal
except ModuleNotFoundError:  # pragma: no cover - root local .venv without modal installed
    modal = None  # type: ignore[assignment]

MODEL_REPO_ID: str = "google/cellgemma-e4b"
APP_NAME: str = "persister-bench-cellgemma-e4b"
VOLUME_NAME: str = "persister-bench-data"
VOLUME_MOUNT_PATH: str = "/vol/persister_bench"
CHECKPOINT_ROOT: str = f"{VOLUME_MOUNT_PATH}/checkpoints/cellgemma"
PREDICTION_ROOT: str = f"{VOLUME_MOUNT_PATH}/predictions/cellgemma"

DEFAULT_GPU: str = "A100-80GB"
SUPPORTED_GPUS: tuple[str, ...] = ("A100-80GB", "L40S", "H100")
TIMEOUT_SECONDS: int = 3600

# SPEC.md Section 5.2 mandatory sampling hyperparameters
DO_SAMPLE_DEFAULT: bool = True
TEMPERATURE_DEFAULT: float = 0.7
MAX_NEW_TOKENS_DEFAULT: int = 8192
N_ROLLOUTS_DEFAULT: int = 16
ROLLOUT_MICROBATCH_SIZE: int = 4

CELLGEMMA_PREAMBLE: str = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in "
    "'Mean Global prediction:' and you need to predict the residual from "
    "that mean to the true final expression."
)

PROMPT_PREFIX: str = "<bos><|turn>user\n"
PROMPT_TARGET_SUFFIX: str = "\nTarget: <turn|>\n<|turn>model\n"

_HGNC_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9-]*$")
_ENSEMBL_PREFIX_RE = re.compile(r"^ENSG\d")
_SYSTEM_LINE_RE = re.compile(r"(?:^|\n|<\|turn>)\s*system\s*(?:\n|$)", re.IGNORECASE)
_RESIDUAL_TOKEN_RE = re.compile(r"^([+-])([A-Z][A-Z0-9-]*)(?::([-+]?\d*\.?\d+))?$")

FORBIDDEN_THINK_TAGS: tuple[str, ...] = (
    "<|think|>",
    "<|think>",
    "<think|>",
    "<think>",
    "</think>",
    "<|thought|>",
    "<|thought>",
    "<thought|>",
    "<thought>",
    "</thought>",
)


class _LocalModalStubApp:
    """No-op decorator shim so pure-Python helpers remain importable without `modal` installed."""

    def function(self, *_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Any]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator

    def local_entrypoint(self, *_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Any]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator


class _LocalVolumeStub:
    """Fallback volume stub when `modal` is absent in root `.venv` unit tests."""

    def commit(self) -> None:
        return None

    def reload(self) -> None:
        return None


if modal is not None:
    app: Any = modal.App(APP_NAME)
    volume: Any = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    cellgemma_image: Any = modal.Image.debian_slim(python_version="3.11").pip_install(
        "accelerate>=1.2.0",
        "anndata>=0.10.8",
        "boto3>=1.35.0",
        "numpy>=1.26.0",
        "polars>=1.0.0",
        "safetensors>=0.4.5",
        "scipy>=1.13.0",
        "torch>=2.5.0",
        "transformers>=4.48.0",
    )
else:  # pragma: no cover
    app = _LocalModalStubApp()
    volume = _LocalVolumeStub()
    cellgemma_image = None


@dataclass(frozen=True)
class SubclusterTaskRecord:
    """Serializable subcluster prompt record consumed by the cloud runner."""

    condition_id: str
    mode: str
    decoder_name: str
    subcluster_id: str
    n_cells: int
    mixture_weight: float
    n_rollouts: int
    allocated_mixture_rollouts: int
    prompt: str
    source_genes: tuple[str, ...]
    mean_global_genes: tuple[str, ...]
    control_log1p: Mapping[str, float] | None = None


def assert_valid_hgnc_gene_token(symbol: str, *, context: str) -> None:
    """Assert `symbol` is an uppercase HGNC protein-coding gene token and never an Ensembl ID."""
    if not isinstance(symbol, str) or not symbol:
        raise ValueError(f"Empty or non-string gene symbol in {context}.")
    if _ENSEMBL_PREFIX_RE.match(symbol):
        raise ValueError(
            f"Ensembl gene ID {symbol!r} is forbidden in {context}; "
            "CellGemma requires uppercase protein-coding HGNC symbols."
        )
    if symbol != symbol.upper() or not _HGNC_SYMBOL_RE.match(symbol):
        raise ValueError(
            f"Invalid gene token {symbol!r} in {context}; expected uppercase HGNC symbol."
        )


def verify_cellgemma_prompt_invariants(prompt: str) -> None:
    """Enforce all `google/cellgemma-e4b` prompt template and ordering invariants before GPU use."""
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("CellGemma prompt must be a non-empty string.")

    lower_prompt = prompt.lower()
    if "<|turn>system" in lower_prompt or _SYSTEM_LINE_RE.search(prompt):
        raise ValueError("System prompts ('<|turn>system') are strictly forbidden in CellGemma.")
    for tag in FORBIDDEN_THINK_TAGS:
        if tag in lower_prompt:
            raise ValueError(f"Thinking tag {tag!r} is strictly forbidden in CellGemma prompts.")

    bos_count = prompt.count("<bos>")
    if bos_count != 1:
        raise ValueError(
            f"CellGemma prompt must contain exactly one '<bos>' token, found {bos_count}."
        )
    if not prompt.startswith(PROMPT_PREFIX):
        raise ValueError(f"CellGemma prompt must start with {PROMPT_PREFIX!r}.")
    if not prompt.endswith("Target: <turn|>\n<|turn>model\n") or not prompt.endswith(
        PROMPT_TARGET_SUFFIX
    ):
        raise ValueError(f"CellGemma prompt must end with {PROMPT_TARGET_SUFFIX!r}.")

    idx_preamble = prompt.find(CELLGEMMA_PREAMBLE)
    if idx_preamble != len(PROMPT_PREFIX):
        raise ValueError(
            "CellGemma prompt must place verbatim CELLGEMMA_PREAMBLE immediately after "
            "'<bos><|turn>user\\n'."
        )

    has_drug = "\nDrug name: " in prompt
    has_kd = "\nGene knockdown: " in prompt
    if has_drug == has_kd:
        raise ValueError(
            "CellGemma prompt must contain exactly one perturbation header "
            "('Drug name: ' or 'Gene knockdown: ')."
        )
    idx_pert = prompt.find("\nDrug name: " if has_drug else "\nGene knockdown: ")
    idx_source = prompt.find("\nSource: ")
    idx_mean = prompt.find("\nMean Global prediction: ")
    idx_target = prompt.find(PROMPT_TARGET_SUFFIX)

    if idx_source < 0 or idx_mean < 0 or idx_target < 0:
        raise ValueError(
            "CellGemma prompt is missing Source:, Mean Global prediction:, or Target:."
        )
    if not (0 < idx_preamble < idx_pert < idx_source < idx_mean < idx_target):
        raise ValueError(
            "CellGemma prompt violates strict section order: "
            "preamble -> perturbation -> Source: -> Mean Global prediction: -> Target:."
        )

    source_line = prompt[idx_source + len("\nSource: ") : idx_mean]
    mean_line = prompt[idx_mean + len("\nMean Global prediction: ") : idx_target]
    for section_label, line in (("Source:", source_line), ("Mean Global prediction:", mean_line)):
        if not line or "\n" in line or line != line.strip():
            raise ValueError(f"{section_label} must be a single stripped line of gene tokens.")
        genes = line.split(" ")
        if not (1 <= len(genes) <= 1000):
            raise ValueError(f"{section_label} must list 1..1000 genes, got {len(genes)}.")
        if len(set(genes)) != len(genes):
            raise ValueError(f"{section_label} contains duplicate gene symbols.")
        for gene in genes:
            assert_valid_hgnc_gene_token(gene, context=section_label)


def verify_decoder_and_mean_delta_pairing(
    mean_delta_payload: Mapping[str, Any],
    *,
    active_decoder_name: str,
    bundle_decoder_name: str,
) -> dict[str, float]:
    """Assert `mean_delta_global.json` matches the active `ExpressionDecoder` and prompt bundle."""
    if not active_decoder_name or not active_decoder_name.strip():
        raise ValueError("active_decoder_name must be a non-empty string.")
    if bundle_decoder_name != active_decoder_name:
        raise ValueError(
            f"Prompt bundle decoder ({bundle_decoder_name!r}) does not match active "
            f"ExpressionDecoder ({active_decoder_name!r})."
        )

    json_decoder = str(mean_delta_payload.get("decoder_name", "")).strip()
    if not json_decoder:
        raise ValueError(
            "mean_delta_global.json is missing required 'decoder_name' metadata field."
        )
    if json_decoder != active_decoder_name:
        raise ValueError(
            f"ExpressionDecoder mismatch: mean_delta_global.json was built for {json_decoder!r}, "
            f"but active ExpressionDecoder is {active_decoder_name!r}."
        )

    raw_deltas = mean_delta_payload.get("gene_deltas")
    if not isinstance(raw_deltas, Mapping) or len(raw_deltas) == 0:
        raise ValueError("mean_delta_global.json must contain a non-empty 'gene_deltas' mapping.")

    validated_deltas: dict[str, float] = {}
    for gene, val in raw_deltas.items():
        gene_str = str(gene)
        assert_valid_hgnc_gene_token(gene_str, context="mean_delta_global.json")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite delta {val!r} for gene {gene_str!r}.")
        validated_deltas[gene_str] = fval
    return validated_deltas


def tokenize_and_verify_bos_boundary(
    prompt: str,
    tokenizer: Any,
) -> Any:
    """Tokenize with `add_special_tokens=False` and assert a single leading `<bos>` token."""
    verify_cellgemma_prompt_invariants(prompt)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)

    input_ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None or isinstance(bos_id, bool):
        raise ValueError("Tokenizer must expose an integer `bos_token_id` for <bos> verification.")

    if hasattr(input_ids, "shape"):
        seq_len = int(input_ids.shape[1])
        first_tok = int(input_ids[0, 0])
        second_tok = int(input_ids[0, 1]) if seq_len >= 2 else -1
    else:
        row0 = list(input_ids[0])
        seq_len = len(row0)
        first_tok = int(row0[0])
        second_tok = int(row0[1]) if seq_len >= 2 else -1

    if seq_len < 2:
        raise ValueError(f"Tokenized CellGemma prompt is unexpectedly short ({seq_len} tokens).")
    if first_tok != int(bos_id):
        raise ValueError(
            f"Expected leading token input_ids[0, 0] == tokenizer.bos_token_id ({bos_id}), "
            f"got {first_tok}."
        )
    if second_tok == int(bos_id):
        raise ValueError(
            f"Duplicate leading <bos> token detected "
            f"(input_ids[0, :2] == [{first_tok}, {second_tok}]). "
            "Ensure add_special_tokens=False is respected."
        )
    return encoded


def parse_residual_rollout_tokens(
    rollout_text: str,
    *,
    default_step_magnitude: float = 0.35,
) -> dict[str, float]:
    """Parse generated `+/-GENE` residual shift tokens from one CellGemma rollout string.

    Rank-ordered residual tokens produced earlier in the autoregressive sequence receive a
    smoothly decaying rank weight when explicit magnitudes are not emitted directly in text,
    which is then mapped to continuous `log1p` expression by `ExpressionDecoderAdapter`.
    """
    cleaned = (
        rollout_text.replace("<turn|>", " ")
        .replace("<eos>", " ")
        .replace("<|eot_id|>", " ")
        .strip()
    )
    if not cleaned:
        return {}

    raw_tokens = [tok.strip(",;") for tok in cleaned.split() if tok.strip(",;")]
    residuals: dict[str, float] = {}
    total_valid = max(len(raw_tokens), 1)

    for rank_idx, tok in enumerate(raw_tokens):
        match = _RESIDUAL_TOKEN_RE.match(tok)
        if not match:
            continue
        sign_char, gene_sym, explicit_mag = match.groups()
        if _ENSEMBL_PREFIX_RE.match(gene_sym):
            continue
        sign = 1.0 if sign_char == "+" else -1.0
        if explicit_mag is not None:
            mag = abs(float(explicit_mag))
        else:
            decay = 1.0 - (0.5 * (rank_idx / float(total_valid)))
            mag = default_step_magnitude * decay
        residuals[gene_sym] = sign * mag
    return residuals


class ExpressionDecoderAdapter:
    """Lightweight assay-specific `ExpressionDecoder` mapping residual tokens to `log1p` space.

    Supports both zero-shot stock decoder parameters (`tahoe`, `parse`, `tisch`, etc.) and
    few-shot calibrated clinical linear calibration parameters (`CellGemma-FewShot-Aligned`,
    where only the lightweight `ExpressionDecoder` is calibrated on 3-5 held-in 10x clinical
    pairs while the 8B `google/cellgemma-e4b` transformer remains frozen).
    """

    def __init__(
        self,
        *,
        decoder_name: str,
        gene_order: Sequence[str],
        mean_delta_global: Mapping[str, float],
        gene_scale: Mapping[str, float] | None = None,
        gene_bias: Mapping[str, float] | None = None,
    ) -> None:
        self.decoder_name = decoder_name
        self.gene_order = tuple(str(g) for g in gene_order)
        for g in self.gene_order:
            assert_valid_hgnc_gene_token(g, context="ExpressionDecoderAdapter.gene_order")
        self._gene_to_idx = {g: idx for idx, g in enumerate(self.gene_order)}
        self._mean_delta = [float(mean_delta_global.get(g, 0.0)) for g in self.gene_order]
        self._scale = [
            float(gene_scale.get(g, 1.0)) if gene_scale is not None else 1.0
            for g in self.gene_order
        ]
        self._bias = [
            float(gene_bias.get(g, 0.0)) if gene_bias is not None else 0.0 for g in self.gene_order
        ]

    @classmethod
    def from_calibration_json(
        cls,
        *,
        decoder_name: str,
        gene_order: Sequence[str],
        mean_delta_global: Mapping[str, float],
        calibration_path: Path | None = None,
    ) -> ExpressionDecoderAdapter:
        """Load optional few-shot decoder calibration JSON and verify `decoder_name` match."""
        if calibration_path is None:
            return cls(
                decoder_name=decoder_name,
                gene_order=gene_order,
                mean_delta_global=mean_delta_global,
            )
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        cal_decoder = str(payload.get("decoder_name", "")).strip()
        if cal_decoder != decoder_name:
            raise ValueError(
                f"Calibrated ExpressionDecoder file {calibration_path} has decoder_name="
                f"{cal_decoder!r}, expected {decoder_name!r}."
            )
        return cls(
            decoder_name=decoder_name,
            gene_order=gene_order,
            mean_delta_global=mean_delta_global,
            gene_scale=payload.get("gene_scale", {}),
            gene_bias=payload.get("gene_bias", {}),
        )

    def decode_rollouts(
        self,
        *,
        rollout_texts: Sequence[str],
        source_genes: Sequence[str],
        control_log1p: Mapping[str, float] | None = None,
    ) -> list[list[float]]:
        """Decode `N` rollout strings into an `(N, n_genes)` non-negative `log1p` matrix."""
        import numpy as np

        n_genes = len(self.gene_order)
        base_vec = np.zeros(n_genes, dtype=np.float32)
        if control_log1p is not None:
            for g, idx in self._gene_to_idx.items():
                base_vec[idx] = float(control_log1p.get(g, 0.0))
        else:
            # Reconstruct smooth log1p baseline rank envelope from top-1000 Source: genes
            n_src = max(len(source_genes), 1)
            for rank_i, g in enumerate(source_genes):
                idx = self._gene_to_idx.get(g)
                if idx is not None:
                    base_vec[idx] = float(3.5 * math.exp(-2.0 * (rank_i / float(n_src))))

        mean_delta_arr = np.asarray(self._mean_delta, dtype=np.float32)
        scale_arr = np.asarray(self._scale, dtype=np.float32)
        bias_arr = np.asarray(self._bias, dtype=np.float32)

        decoded_rows: list[list[float]] = []
        for text in rollout_texts:
            residual_map = parse_residual_rollout_tokens(text)
            res_vec = np.zeros(n_genes, dtype=np.float32)
            for g, delta_val in residual_map.items():
                idx = self._gene_to_idx.get(g)
                if idx is not None:
                    res_vec[idx] = float(delta_val)
            pred = np.maximum(0.0, (base_vec + mean_delta_arr + res_vec) * scale_arr + bias_arr)
            decoded_rows.append(pred.astype(np.float32).tolist())
        return decoded_rows


def build_checkpoint_stem(
    checkpoint_dir: Path,
    *,
    dataset_id: str,
    condition_id: str,
    subcluster_id: str,
) -> Path:
    """Return deterministic sanitized shard checkpoint stem inside `/vol/persister_bench`."""
    safe_ds = re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id)
    safe_cond = re.sub(r"[^A-Za-z0-9_.-]+", "_", condition_id)
    safe_sub = re.sub(r"[^A-Za-z0-9_.-]+", "_", subcluster_id)
    return checkpoint_dir / safe_ds / f"{safe_cond}__{safe_sub}"


def load_prompt_tasks(bundle_path: Path) -> list[SubclusterTaskRecord]:
    """Load pre-formatted Mode A or Mode B prompt tasks from `.json` or `.parquet`."""
    suffix = bundle_path.suffix.lower()
    records: list[SubclusterTaskRecord] = []

    if suffix == ".json":
        raw = json.loads(bundle_path.read_text(encoding="utf-8"))
        bundles = raw if isinstance(raw, list) else [raw]
        for idx, bundle in enumerate(bundles):
            cond_id = str(bundle.get("condition_id", f"cond_{idx:04d}"))
            mode = str(bundle.get("mode", "pseudobulk"))
            decoder_name = str(bundle["decoder_name"])
            for sp_item in bundle["subcluster_prompts"]:
                prompt_str = str(sp_item["prompt"])
                verify_cellgemma_prompt_invariants(prompt_str)
                records.append(
                    SubclusterTaskRecord(
                        condition_id=cond_id,
                        mode=mode,
                        decoder_name=decoder_name,
                        subcluster_id=str(sp_item["subcluster_id"]),
                        n_cells=int(sp_item["n_cells"]),
                        mixture_weight=float(sp_item["mixture_weight"]),
                        n_rollouts=int(sp_item.get("n_rollouts", N_ROLLOUTS_DEFAULT)),
                        allocated_mixture_rollouts=int(
                            sp_item.get("allocated_mixture_rollouts", N_ROLLOUTS_DEFAULT)
                        ),
                        prompt=prompt_str,
                        source_genes=tuple(str(g) for g in sp_item["source_genes"]),
                        mean_global_genes=tuple(str(g) for g in sp_item["mean_global_genes"]),
                        control_log1p=sp_item.get("control_log1p"),
                    )
                )
        return records

    if suffix == ".parquet":
        import polars as pl

        df = pl.read_parquet(bundle_path)
        for row in df.iter_rows(named=True):
            prompt_str = str(row["prompt"])
            verify_cellgemma_prompt_invariants(prompt_str)
            src_genes = row["source_genes"]
            mg_genes = row["mean_global_genes"]
            records.append(
                SubclusterTaskRecord(
                    condition_id=str(row["condition_id"]),
                    mode=str(row.get("mode", "pseudobulk")),
                    decoder_name=str(row["decoder_name"]),
                    subcluster_id=str(row["subcluster_id"]),
                    n_cells=int(row["n_cells"]),
                    mixture_weight=float(row["mixture_weight"]),
                    n_rollouts=int(row.get("n_rollouts", N_ROLLOUTS_DEFAULT)),
                    allocated_mixture_rollouts=int(
                        row.get("allocated_mixture_rollouts", N_ROLLOUTS_DEFAULT)
                    ),
                    prompt=prompt_str,
                    source_genes=(
                        tuple(src_genes.split(" "))
                        if isinstance(src_genes, str)
                        else tuple(str(g) for g in src_genes)
                    ),
                    mean_global_genes=(
                        tuple(mg_genes.split(" "))
                        if isinstance(mg_genes, str)
                        else tuple(str(g) for g in mg_genes)
                    ),
                    control_log1p=None,
                )
            )
        return records

    raise ValueError(
        f"Unsupported prompt bundle format {bundle_path.suffix!r}; expected '.json' or '.parquet'."
    )


def _maybe_upload_to_r2(local_path: Path, remote_key: str) -> None:
    """Optionally mirror checkpoint/prediction artifacts to Cloudflare R2 if configured."""
    endpoint = os.environ.get("R2_ENDPOINT_URL", "").strip()
    bucket = os.environ.get("R2_BUCKET_NAME", "").strip()
    access_key = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    if not (endpoint and bucket and access_key and secret_key):
        return

    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
    )
    s3.upload_file(str(local_path), bucket, remote_key)


@app.function(
    image=cellgemma_image,
    gpu=DEFAULT_GPU,
    timeout=3600,
    volumes={VOLUME_MOUNT_PATH: volume},
)
def run_cellgemma_inference_shard(
    *,
    dataset_id: str,
    prompt_bundle_relpath: str,
    mean_delta_json_relpath: str,
    gene_order_json_relpath: str,
    active_decoder_name: str = "tahoe",
    fewshot_calibration_relpath: str | None = None,
    model_repo_id: str = MODEL_REPO_ID,
    n_rollouts: int = N_ROLLOUTS_DEFAULT,
    temperature: float = TEMPERATURE_DEFAULT,
    max_new_tokens: int = MAX_NEW_TOKENS_DEFAULT,
) -> dict[str, Any]:
    """Execute `google/cellgemma-e4b` rollouts on Modal GPU with incremental shard commits."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if n_rollouts != N_ROLLOUTS_DEFAULT:
        raise ValueError(
            f"SPEC.md Section 5.2 mandates N={N_ROLLOUTS_DEFAULT} stochastic rollouts, "
            f"got n_rollouts={n_rollouts}."
        )
    if not math.isclose(temperature, TEMPERATURE_DEFAULT, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"SPEC.md Section 5.2 mandates temperature={TEMPERATURE_DEFAULT}, got {temperature}."
        )
    if max_new_tokens != MAX_NEW_TOKENS_DEFAULT:
        raise ValueError(
            f"SPEC.md Section 5.2 mandates max_new_tokens={MAX_NEW_TOKENS_DEFAULT}, "
            f"got {max_new_tokens}."
        )

    vol_root = Path(VOLUME_MOUNT_PATH)
    bundle_path = vol_root / prompt_bundle_relpath
    mean_delta_path = vol_root / mean_delta_json_relpath
    gene_order_path = vol_root / gene_order_json_relpath
    cal_path = (vol_root / fewshot_calibration_relpath) if fewshot_calibration_relpath else None

    mean_delta_payload = json.loads(mean_delta_path.read_text(encoding="utf-8"))
    gene_order: list[str] = list(json.loads(gene_order_path.read_text(encoding="utf-8")))
    tasks = load_prompt_tasks(bundle_path)
    if not tasks:
        raise ValueError(f"Prompt bundle {bundle_path} contained 0 tasks.")

    # Enforce strict decoder metadata pairing BEFORE loading the 8B GPU checkpoint
    validated_deltas: dict[str, float] = {}
    for task in tasks:
        validated_deltas = verify_decoder_and_mean_delta_pairing(
            mean_delta_payload,
            active_decoder_name=active_decoder_name,
            bundle_decoder_name=task.decoder_name,
        )

    decoder = ExpressionDecoderAdapter.from_calibration_json(
        decoder_name=active_decoder_name,
        gene_order=gene_order,
        mean_delta_global=validated_deltas,
        calibration_path=cal_path,
    )

    ckpt_root = Path(CHECKPOINT_ROOT)
    pred_root = Path(PREDICTION_ROOT) / dataset_id
    pred_root.mkdir(parents=True, exist_ok=True)

    # Identify uncompleted tasks first so a fully-checkpointed shard finishes without GPU load
    pending_tasks: list[SubclusterTaskRecord] = []
    for task in tasks:
        stem = build_checkpoint_stem(
            ckpt_root,
            dataset_id=dataset_id,
            condition_id=task.condition_id,
            subcluster_id=task.subcluster_id,
        )
        done_marker = stem.with_suffix(".done.json")
        pred_npy = stem.with_suffix(".pred.npy")
        if not (done_marker.exists() and pred_npy.exists()):
            pending_tasks.append(task)

    hf_cache_dir = str(vol_root / "hf_cache")
    hf_token = os.environ.get("HF_TOKEN") or None

    completed_this_run = 0
    resumed_from_checkpoint = len(tasks) - len(pending_tasks)

    if pending_tasks:
        tokenizer = AutoTokenizer.from_pretrained(
            model_repo_id,
            cache_dir=hf_cache_dir,
            token=hf_token,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_repo_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            cache_dir=hf_cache_dir,
            token=hf_token,
        )
        model.eval()

        for task in pending_tasks:
            t0 = time.monotonic()
            encoded = tokenize_and_verify_bos_boundary(task.prompt, tokenizer)
            input_ids = encoded["input_ids"].to(model.device)
            attention_mask = encoded["attention_mask"].to(model.device)
            prompt_tok_len = int(input_ids.shape[1])

            rollout_strings: list[str] = []
            remaining = N_ROLLOUTS_DEFAULT
            while remaining > 0:
                batch_n = min(ROLLOUT_MICROBATCH_SIZE, remaining)
                with torch.inference_mode():
                    gen_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        do_sample=True,
                        temperature=0.7,
                        max_new_tokens=8192,
                        num_return_sequences=batch_n,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                for seq_idx in range(batch_n):
                    new_tokens = gen_ids[seq_idx, prompt_tok_len:]
                    text = tokenizer.decode(new_tokens, skip_special_tokens=False)
                    rollout_strings.append(text)
                remaining -= batch_n

            decoded_matrix = np.asarray(
                decoder.decode_rollouts(
                    rollout_texts=rollout_strings,
                    source_genes=task.source_genes,
                    control_log1p=task.control_log1p,
                ),
                dtype=np.float32,
            )

            stem = build_checkpoint_stem(
                ckpt_root,
                dataset_id=dataset_id,
                condition_id=task.condition_id,
                subcluster_id=task.subcluster_id,
            )
            stem.parent.mkdir(parents=True, exist_ok=True)

            rollouts_tmp = stem.with_suffix(".rollouts.tmp.json")
            rollouts_final = stem.with_suffix(".rollouts.json")
            pred_tmp = stem.with_name(f"{stem.name}.pred.tmp.npy")
            pred_final = stem.with_suffix(".pred.npy")
            done_final = stem.with_suffix(".done.json")

            rollouts_tmp.write_text(
                json.dumps(
                    {
                        "dataset_id": dataset_id,
                        "condition_id": task.condition_id,
                        "subcluster_id": task.subcluster_id,
                        "mode": task.mode,
                        "decoder_name": active_decoder_name,
                        "n_rollouts": len(rollout_strings),
                        "temperature": 0.7,
                        "max_new_tokens": 8192,
                        "prompt_sha256": hashlib.sha256(task.prompt.encode("utf-8")).hexdigest(),
                        "rollouts": rollout_strings,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            rollouts_tmp.replace(rollouts_final)

            np.save(pred_tmp, decoded_matrix)
            pred_tmp.replace(pred_final)

            done_final.write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "timeout_seconds": TIMEOUT_SECONDS,
                        "elapsed_seconds": round(time.monotonic() - t0, 3),
                        "shape": list(decoded_matrix.shape),
                        "task": asdict(task),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # Immediately commit completed subcluster shard to persistent Modal Volume
            volume.commit()
            _maybe_upload_to_r2(
                pred_final,
                f"checkpoints/cellgemma/{dataset_id}/{pred_final.name}",
            )
            completed_this_run += 1

    # Assemble condition-level predicted single-cell/Monte-Carlo matrices from subcluster shards
    tasks_by_cond: dict[str, list[SubclusterTaskRecord]] = {}
    for task in tasks:
        tasks_by_cond.setdefault(task.condition_id, []).append(task)

    assembled_conditions: list[str] = []
    for cond_id, cond_tasks in sorted(tasks_by_cond.items()):
        slices: list[Any] = []
        for task in cond_tasks:
            stem = build_checkpoint_stem(
                ckpt_root,
                dataset_id=dataset_id,
                condition_id=cond_id,
                subcluster_id=task.subcluster_id,
            )
            sub_mat = np.load(stem.with_suffix(".pred.npy"))
            take_n = (
                min(task.allocated_mixture_rollouts, sub_mat.shape[0])
                if task.mode == "subcluster_mixture"
                else sub_mat.shape[0]
            )
            if take_n > 0:
                slices.append(sub_mat[:take_n, :])

        cond_matrix = np.concatenate(slices, axis=0).astype(np.float32)
        cond_out = pred_root / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', cond_id)}.npy"
        cond_tmp = cond_out.with_name(f"{cond_out.stem}.tmp.npy")
        np.save(cond_tmp, cond_matrix)
        cond_tmp.replace(cond_out)
        _maybe_upload_to_r2(
            cond_out,
            f"predictions/cellgemma/{dataset_id}/{cond_out.name}",
        )
        assembled_conditions.append(cond_id)

    volume.commit()
    return {
        "dataset_id": dataset_id,
        "decoder_name": active_decoder_name,
        "total_subcluster_tasks": len(tasks),
        "completed_this_run": completed_this_run,
        "resumed_from_checkpoint": resumed_from_checkpoint,
        "assembled_conditions": assembled_conditions,
    }


@app.local_entrypoint()
def main(
    dataset_id: str = "tier2_gse229617_reh_evercode_drug_screen",
    prompt_bundle_relpath: str = "",
    mean_delta_json_relpath: str = "",
    gene_order_json_relpath: str = "",
    active_decoder_name: str = "tahoe",
    mode: str = "subcluster_mixture",
    fewshot_calibration_relpath: str = "",
    gpu: str = DEFAULT_GPU,
    hf_secret_name: str = "",
    r2_secret_name: str = "",
) -> None:
    """PowerShell-friendly Modal CLI entrypoint for `google/cellgemma-e4b` cloud inference."""
    if gpu not in SUPPORTED_GPUS:
        raise ValueError(f"Unsupported --gpu {gpu!r}; choose one of {SUPPORTED_GPUS}.")

    resolved_bundle = (
        prompt_bundle_relpath or f"prompts/cellgemma/{dataset_id}/{mode}_prompts.parquet"
    )
    resolved_delta = (
        mean_delta_json_relpath
        or f"prompts/cellgemma/{dataset_id}/mean_delta_global_{active_decoder_name}.json"
    )
    resolved_genes = gene_order_json_relpath or f"processed/{dataset_id}/gene_order.json"

    attached_secrets: list[Any] = []
    if modal is not None:
        if hf_secret_name:
            attached_secrets.append(modal.Secret.from_name(hf_secret_name))
        if r2_secret_name:
            attached_secrets.append(modal.Secret.from_name(r2_secret_name))

    runner_fn = (
        run_cellgemma_inference_shard.with_options(gpu=gpu, secrets=attached_secrets)
        if modal is not None and (gpu != DEFAULT_GPU or attached_secrets)
        else run_cellgemma_inference_shard
    )
    call_fn = runner_fn.remote if hasattr(runner_fn, "remote") else runner_fn
    summary = call_fn(
        dataset_id=dataset_id,
        prompt_bundle_relpath=resolved_bundle,
        mean_delta_json_relpath=resolved_delta,
        gene_order_json_relpath=resolved_genes,
        active_decoder_name=active_decoder_name,
        fewshot_calibration_relpath=fewshot_calibration_relpath or None,
    )
    print(json.dumps(summary, indent=2))
