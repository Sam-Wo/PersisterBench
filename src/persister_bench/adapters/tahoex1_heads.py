# SPDX-License-Identifier: Apache-2.0
"""Transition heads and expression decoders over precomputed Tahoe-x1 embeddings.

Implements SPEC.md Section 5.4 using pure NumPy, SciPy, and scikit-learn so the
core PersisterBench harness remains lightweight and Apache-2.0 compliant with zero
`torch`, `mosaicml-composer`, or `flash-attn` dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from persister_bench.baselines.ridge_probe import morgan_fingerprint_2048


def _as_finite_2d_float64(matrix: np.ndarray | sp.spmatrix, *, name: str) -> np.ndarray:
    """Validate and convert an input matrix into a finite 2D float64 NumPy array."""
    arr = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {arr.shape}.")
    out = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return out


def _encode_log10_conc_scalar(concentration_um: float, *, zero_conc_log10: float = -6.0) -> float:
    """Encode micromolar drug concentration into finite log10(uM)."""
    if isinstance(concentration_um, bool):
        raise ValueError("concentration_um must be a numeric float, not bool.")
    val = float(concentration_um)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(
            f"concentration_um must be a finite float >= 0.0, got {concentration_um!r}."
        )
    if val == 0.0:
        return float(zero_conc_log10)
    return float(np.log10(val))


def _encode_smiles_and_conc_blocks(
    n_cells: int,
    drug_smiles: str | Sequence[str],
    concentration_um: float | Sequence[float],
    *,
    zero_conc_log10: float = -6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(n_cells, 2048)` Morgan FP block and `(n_cells, 1)` log10-dose block as float32."""
    if isinstance(drug_smiles, str):
        fp_single = morgan_fingerprint_2048(drug_smiles)
        fp_block = np.repeat(fp_single[np.newaxis, :], repeats=n_cells, axis=0)
    else:
        smiles_list = list(drug_smiles)
        if len(smiles_list) != n_cells:
            raise ValueError(
                f"Length of drug_smiles ({len(smiles_list)}) must match n_cells ({n_cells})."
            )
        fp_cache: dict[str, np.ndarray] = {}
        rows: list[np.ndarray] = []
        for smi in smiles_list:
            if not isinstance(smi, str):
                raise ValueError(f"Expected str in drug_smiles, got {type(smi).__name__}.")
            if smi not in fp_cache:
                fp_cache[smi] = morgan_fingerprint_2048(smi)
            rows.append(fp_cache[smi])
        fp_block = np.vstack(rows).astype(np.float32, copy=False)

    if isinstance(concentration_um, int | float | np.integer | np.floating) and not isinstance(
        concentration_um, bool
    ):
        c_val = _encode_log10_conc_scalar(float(concentration_um), zero_conc_log10=zero_conc_log10)
        conc_block = np.full((n_cells, 1), np.float32(c_val), dtype=np.float32)
    else:
        conc_list = list(concentration_um)
        if len(conc_list) != n_cells:
            raise ValueError(
                f"Length of concentration_um ({len(conc_list)}) must match n_cells ({n_cells})."
            )
        encoded = [_encode_log10_conc_scalar(c, zero_conc_log10=zero_conc_log10) for c in conc_list]
        conc_block = np.asarray(encoded, dtype=np.float32).reshape(n_cells, 1)

    return fp_block, conc_block


def build_tahoex1_conditioning_features(
    z_cell_control: np.ndarray,
    drug_smiles: str | Sequence[str],
    concentration_um: float | Sequence[float],
    *,
    zero_conc_log10: float = -6.0,
) -> np.ndarray:
    """Concatenate `[z_cell_control (D_emb) || morgan_fp_2048 (2048d) || log10_conc (1d)]`.

    Parameters
    ----------
    z_cell_control
        2D array `(N, D_emb)` of untreated control cell embeddings from Tahoe-x1.
    drug_smiles
        Canonical RDKit SMILES string (or per-cell sequence of length `N`; `""` for non-chemical).
    concentration_um
        Micromolar dose scalar (or per-cell sequence of length `N`; `0.0` mapped to
        `zero_conc_log10`).
    zero_conc_log10
        Fallback `log10` encoding when `concentration_um == 0.0` (default `-6.0`).

    Returns
    -------
    np.ndarray
        Dense `float32` conditioning matrix of shape `(N, D_emb + 2049)`.
    """
    if not np.isfinite(zero_conc_log10):
        raise ValueError(f"zero_conc_log10 must be finite, got {zero_conc_log10!r}.")
    z_ctrl = _as_finite_2d_float64(z_cell_control, name="z_cell_control").astype(
        np.float32, copy=False
    )
    n_cells = z_ctrl.shape[0]
    fp_block, conc_block = _encode_smiles_and_conc_blocks(
        n_cells,
        drug_smiles,
        concentration_um,
        zero_conc_log10=zero_conc_log10,
    )
    return np.hstack([z_ctrl, fp_block, conc_block]).astype(np.float32, copy=False)


def _check_id_disjointness(
    train_ids: frozenset[str],
    eval_ids: Sequence[str] | None,
    *,
    label: str,
) -> None:
    """Raise ValueError if any `eval_ids` overlap with `train_ids`."""
    if eval_ids is None or not train_ids:
        return
    overlap = train_ids.intersection(str(x) for x in eval_ids)
    if overlap:
        examples = sorted(overlap)[:5]
        raise ValueError(
            f"Train-to-test {label} leakage detected ({len(overlap)} overlapping IDs, "
            f"e.g. {examples})."
        )


@dataclass
class TahoeX1RidgeHead:
    """Lightweight Ridge head mapping `(z_cell_control, drug_fp, dose) -> z_cell_treated`."""

    alpha: float = 10.0
    zero_conc_log10: float = -6.0
    seed: int = 42
    _model: Ridge | None = field(default=None, repr=False)
    _feature_dim: int | None = field(default=None, repr=False)
    _target_dim: int | None = field(default=None, repr=False)
    _train_obs_names: frozenset[str] = field(default_factory=frozenset, repr=False)

    def __post_init__(self) -> None:
        if self.alpha <= 0.0 or not np.isfinite(self.alpha):
            raise ValueError(f"alpha must be a finite positive float, got {self.alpha!r}.")
        if not np.isfinite(self.zero_conc_log10):
            raise ValueError(f"zero_conc_log10 must be finite, got {self.zero_conc_log10!r}.")

    def fit(
        self,
        x_features: np.ndarray,
        z_target: np.ndarray,
        *,
        train_obs_names: Sequence[str] | None = None,
    ) -> TahoeX1RidgeHead:
        """Fit Ridge projection strictly on pre-assembled training feature/embedding pairs."""
        x_mat = _as_finite_2d_float64(x_features, name="x_features")
        z_mat = _as_finite_2d_float64(z_target, name="z_target")
        if x_mat.shape[0] != z_mat.shape[0]:
            raise ValueError(
                f"Sample count mismatch: x_features has {x_mat.shape[0]} rows, "
                f"z_target has {z_mat.shape[0]} rows."
            )

        model = Ridge(alpha=self.alpha, random_state=self.seed)
        model.fit(x_mat, z_mat)
        self._model = model
        self._feature_dim = int(x_mat.shape[1])
        self._target_dim = int(z_mat.shape[1])
        self._train_obs_names = (
            frozenset(str(c) for c in train_obs_names)
            if train_obs_names is not None
            else frozenset()
        )
        return self

    def predict(
        self,
        x_features: np.ndarray,
        *,
        eval_obs_names: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Predict treated cell embedding vectors as float32 `(N, D_emb)`."""
        if self._model is None or self._feature_dim is None or self._target_dim is None:
            raise RuntimeError("TahoeX1RidgeHead must be fit before calling predict().")
        _check_id_disjointness(self._train_obs_names, eval_obs_names, label="cell")

        x_mat = _as_finite_2d_float64(x_features, name="x_features")
        if x_mat.shape[1] != self._feature_dim:
            raise ValueError(
                f"Feature width mismatch: expected {self._feature_dim}, got {x_mat.shape[1]}."
            )
        pred = np.asarray(self._model.predict(x_mat), dtype=np.float32)
        if pred.ndim == 1:
            pred = pred[:, np.newaxis]
        return pred

    def fit_perturbation(
        self,
        z_cell_control: np.ndarray,
        z_cell_treated: np.ndarray,
        *,
        drug_smiles: str | Sequence[str],
        concentration_um: float | Sequence[float],
        train_obs_names: Sequence[str] | None = None,
    ) -> TahoeX1RidgeHead:
        """Build `[z_control || MorganFP || log10_conc]` features and fit Ridge transition head."""
        feats = build_tahoex1_conditioning_features(
            z_cell_control,
            drug_smiles,
            concentration_um,
            zero_conc_log10=self.zero_conc_log10,
        )
        return self.fit(feats, z_cell_treated, train_obs_names=train_obs_names)

    def predict_perturbation(
        self,
        z_cell_control: np.ndarray,
        *,
        drug_smiles: str | Sequence[str],
        concentration_um: float | Sequence[float],
        eval_obs_names: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Predict treated cell embeddings from control embeddings and query drug/dose."""
        feats = build_tahoex1_conditioning_features(
            z_cell_control,
            drug_smiles,
            concentration_um,
            zero_conc_log10=self.zero_conc_log10,
        )
        return self.predict(feats, eval_obs_names=eval_obs_names)


@dataclass
class TahoeX1LinearExpressionDecoder:
    """Ridge decoder mapping latent Tahoe-x1 cell embeddings `z_cell -> log1p_norm` expression.

    Fit strictly on training cells `(z_train, x_train_log1p)` with predictions clamped to
    non-negative `float32` `log1p_norm` values (`>= 0.0`).
    """

    alpha: float = 1.0
    seed: int = 42
    _model: Ridge | None = field(default=None, repr=False)
    _embedding_dim: int | None = field(default=None, repr=False)
    _n_genes: int | None = field(default=None, repr=False)
    _train_obs_names: frozenset[str] = field(default_factory=frozenset, repr=False)
    _train_group_ids: frozenset[str] = field(default_factory=frozenset, repr=False)

    def __post_init__(self) -> None:
        if self.alpha <= 0.0 or not np.isfinite(self.alpha):
            raise ValueError(f"alpha must be a finite positive float, got {self.alpha!r}.")

    def fit(
        self,
        z_train: np.ndarray,
        x_train_log1p: np.ndarray | sp.spmatrix,
        *,
        train_obs_names: Sequence[str] | None = None,
        train_group_ids: Sequence[str] | None = None,
    ) -> TahoeX1LinearExpressionDecoder:
        """Fit linear decoder strictly on training embeddings and `log1p_norm` targets."""
        z_mat = _as_finite_2d_float64(z_train, name="z_train")
        x_mat = _as_finite_2d_float64(x_train_log1p, name="x_train_log1p")
        if z_mat.shape[0] != x_mat.shape[0]:
            raise ValueError(
                f"Sample count mismatch: z_train has {z_mat.shape[0]} cells, "
                f"x_train_log1p has {x_mat.shape[0]} cells."
            )
        if (x_mat < 0.0).any():
            raise ValueError("x_train_log1p must contain non-negative log1p_norm values.")

        model = Ridge(alpha=self.alpha, random_state=self.seed)
        model.fit(z_mat, x_mat)
        self._model = model
        self._embedding_dim = int(z_mat.shape[1])
        self._n_genes = int(x_mat.shape[1])
        self._train_obs_names = (
            frozenset(str(c) for c in train_obs_names)
            if train_obs_names is not None
            else frozenset()
        )
        self._train_group_ids = (
            frozenset(str(g) for g in train_group_ids)
            if train_group_ids is not None
            else frozenset()
        )
        return self

    def predict(
        self,
        z_cell: np.ndarray,
        *,
        eval_obs_names: Sequence[str] | None = None,
        eval_group_ids: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Decode cell embeddings into non-negative `float32` `log1p_norm` expression `(N, G)`."""
        if self._model is None or self._embedding_dim is None or self._n_genes is None:
            raise RuntimeError(
                "TahoeX1LinearExpressionDecoder must be fit before calling predict()."
            )
        _check_id_disjointness(self._train_obs_names, eval_obs_names, label="cell")
        _check_id_disjointness(self._train_group_ids, eval_group_ids, label="donor/line")

        z_mat = _as_finite_2d_float64(z_cell, name="z_cell")
        if z_mat.shape[1] != self._embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._embedding_dim}, "
                f"got {z_mat.shape[1]}."
            )
        decoded = np.asarray(self._model.predict(z_mat), dtype=np.float32)
        if decoded.ndim == 1:
            decoded = decoded[:, np.newaxis]
        return np.maximum(np.float32(0.0), decoded).astype(np.float32, copy=False)

    def decode(
        self,
        z_cell: np.ndarray,
        *,
        eval_obs_names: Sequence[str] | None = None,
        eval_group_ids: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Alias for :meth:`predict`."""
        return self.predict(
            z_cell,
            eval_obs_names=eval_obs_names,
            eval_group_ids=eval_group_ids,
        )


@dataclass(frozen=True)
class TahoeX1ConditionSet:
    """Paired control and treated embedding sets for one training perturbation condition."""

    z_control: np.ndarray
    z_treated: np.ndarray
    drug_smiles: str
    concentration_um: float
    condition_id: str = ""


def _match_set_cardinality(
    z_set: np.ndarray,
    target_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically tile and subsample `z_set` without replacement to `target_size` rows."""
    n_cur = z_set.shape[0]
    if n_cur == target_size:
        return z_set
    n_full_reps, rem = divmod(target_size, n_cur)
    blocks: list[np.ndarray] = [z_set] * n_full_reps
    if rem > 0:
        extra_idx = rng.choice(n_cur, size=rem, replace=False)
        blocks.append(z_set[np.sort(extra_idx)])
    return np.vstack(blocks)


def compute_ot_coupling(
    z0: np.ndarray,
    z1: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact mini-batch / set-level 2-Wasserstein Optimal Transport coupling.

    Balances unequal set cardinalities (`N0 != N1`) deterministically so every cell in
    both `z0` and `z1` participates in the transport plan, then solves the squared
    Euclidean linear assignment problem via :func:`scipy.optimize.linear_sum_assignment`.
    """
    z0_mat = _as_finite_2d_float64(z0, name="z0")
    z1_mat = _as_finite_2d_float64(z1, name="z1")
    if z0_mat.shape[1] != z1_mat.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch in OT coupling: z0={z0_mat.shape[1]}, "
            f"z1={z1_mat.shape[1]}."
        )

    m_size = max(z0_mat.shape[0], z1_mat.shape[0])
    rng = np.random.default_rng(seed)
    z0_balanced = _match_set_cardinality(z0_mat, m_size, rng)
    z1_balanced = _match_set_cardinality(z1_mat, m_size, rng)

    cost = cdist(z0_balanced, z1_balanced, metric="sqeuclidean")
    row_ind, col_ind = linear_sum_assignment(cost)
    return z0_balanced[row_ind], z1_balanced[col_ind]


class TahoeX1ConditionalFlowMatchingHead:
    """Optimal Transport Conditional Flow Matching (OT-CFM) head over Tahoe-x1 embeddings.

    Implements pure NumPy/SciPy/scikit-learn OT-CFM (SPEC.md Section 5.4) with zero
    `torch` dependency:
    1. Pairs control (`z0`) and treated (`z1`) cell sets per training condition via exact
       squared-Euclidean Optimal Transport (:func:`compute_ot_coupling`).
    2. Evaluates linear OT conditional bridges `z_t = (1 - t) * z0 + t * z1` with target
       velocity `u_t = z1 - z0` across stratified deterministic knots `t in (0, 1)`.
    3. Compresses 2048-bit Morgan fingerprints to `d_cond_proj` strictly on training data
       (orthonormal Johnson-Lindenstrauss projection or training-only PCA) and fits a
       smooth Random Fourier Features + Ridge continuous velocity field `v_theta(z_t, t, c)`.
    4. Integrates `dz/dt = v_theta(z_t, t, c)` from `t = 0 -> 1` via midpoint (RK2) ODE
       integration to transport individual control cells while preserving multimodal variance.
    """

    MORGAN_FP_SIZE: int = 2048
    TIME_EMBED_DIM: int = 5

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        d_cond_proj: int = 32,
        n_time_knots: int = 12,
        n_rff_components: int = 256,
        cond_projection: Literal["orthogonal", "pca"] = "orthogonal",
        zero_conc_log10: float = -6.0,
        spherical_retraction: bool = False,
        seed: int = 42,
    ) -> None:
        if alpha <= 0.0 or not np.isfinite(alpha):
            raise ValueError(f"alpha must be a finite positive float, got {alpha!r}.")
        if d_cond_proj < 1 or d_cond_proj > self.MORGAN_FP_SIZE:
            raise ValueError(
                f"d_cond_proj must be in [1, {self.MORGAN_FP_SIZE}], got {d_cond_proj}."
            )
        if n_time_knots < 2:
            raise ValueError(f"n_time_knots must be >= 2, got {n_time_knots}.")
        if n_rff_components < 8:
            raise ValueError(f"n_rff_components must be >= 8, got {n_rff_components}.")
        if cond_projection not in ("orthogonal", "pca"):
            raise ValueError(
                f"cond_projection must be 'orthogonal' or 'pca', got {cond_projection!r}."
            )
        if not np.isfinite(zero_conc_log10):
            raise ValueError(f"zero_conc_log10 must be finite, got {zero_conc_log10!r}.")

        self.alpha = float(alpha)
        self.d_cond_proj = int(d_cond_proj)
        self.n_time_knots = int(n_time_knots)
        self.n_rff_components = int(n_rff_components)
        self.cond_projection: Literal["orthogonal", "pca"] = cond_projection
        self.zero_conc_log10 = float(zero_conc_log10)
        self.spherical_retraction = bool(spherical_retraction)
        self.seed = int(seed)

        self.is_fitted_: bool = False
        self.embedding_dim_: int | None = None
        self.train_obs_names_: frozenset[str] = frozenset()
        self.train_group_ids_: frozenset[str] = frozenset()

        self._fp_orth_proj: np.ndarray | None = None
        self._fp_pca: PCA | None = None
        self._fp_pca_mean: np.ndarray | None = None
        self._fp_effective_components: int = 0

        self._z_mean: np.ndarray | None = None
        self._z_scale: np.ndarray | None = None
        self._rff_weights: np.ndarray | None = None
        self._rff_phase: np.ndarray | None = None
        self._velocity_ridge: Ridge | None = None

    def _fit_fingerprint_compressor(
        self,
        fp_matrix_train: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        """Fit training-only 2048d -> `d_cond_proj` chemical fingerprint compressor."""
        if self.cond_projection == "orthogonal":
            raw_gauss = rng.standard_normal(size=(self.MORGAN_FP_SIZE, self.d_cond_proj))
            q_mat, _ = np.linalg.qr(raw_gauss, mode="reduced")
            # Scale orthonormal columns so projected norm matches O(1) unit variance
            self._fp_orth_proj = q_mat.astype(np.float64)
            self._fp_pca = None
            self._fp_pca_mean = None
            self._fp_effective_components = self.d_cond_proj
            return

        unique_fps = np.unique(fp_matrix_train.astype(np.float64), axis=0)
        centered = unique_fps - unique_fps.mean(axis=0, keepdims=True)
        total_var = float(np.sum(centered**2))
        if unique_fps.shape[0] <= 1 or total_var <= 1e-12:
            self._fp_pca = None
            self._fp_pca_mean = unique_fps.mean(axis=0)
            self._fp_effective_components = 0
            self._fp_orth_proj = None
        else:
            eff_k = min(self.d_cond_proj, unique_fps.shape[0] - 1, self.MORGAN_FP_SIZE)
            pca = PCA(n_components=eff_k, svd_solver="full", random_state=self.seed)
            pca.fit(unique_fps)
            self._fp_pca = pca
            self._fp_pca_mean = None
            self._fp_effective_components = eff_k
            self._fp_orth_proj = None

    def _project_fingerprints(self, fp_block: np.ndarray) -> np.ndarray:
        """Project `(N, 2048)` Morgan fingerprints into `(N, d_cond_proj)` float64."""
        fp64 = fp_block.astype(np.float64, copy=False)
        if self._fp_orth_proj is not None:
            return fp64 @ self._fp_orth_proj
        out = np.zeros((fp64.shape[0], self.d_cond_proj), dtype=np.float64)
        if self._fp_pca is not None and self._fp_effective_components > 0:
            out[:, : self._fp_effective_components] = self._fp_pca.transform(fp64)
        return out

    @staticmethod
    def _encode_time_features(t_vec: np.ndarray) -> np.ndarray:
        """Encode 1D time array `t in [0, 1]` into 5D smooth Fourier features."""
        t_col = np.asarray(t_vec, dtype=np.float64).reshape(-1, 1)
        return np.hstack(
            [
                t_col,
                np.sin(np.pi * t_col),
                np.cos(np.pi * t_col),
                np.sin(2.0 * np.pi * t_col),
                np.cos(2.0 * np.pi * t_col),
            ]
        )

    def _build_velocity_features(
        self,
        z_t: np.ndarray,
        t_vec: np.ndarray,
        fp_proj: np.ndarray,
        log10_conc: np.ndarray,
    ) -> np.ndarray:
        """Build RFF + linear skip representation for continuous velocity field `v_theta`."""
        if (
            self._z_mean is None
            or self._z_scale is None
            or self._rff_weights is None
            or self._rff_phase is None
        ):
            raise RuntimeError("Velocity feature normalizer/RFF parameters are not initialized.")

        z_norm = (z_t - self._z_mean) / self._z_scale
        t_feat = self._encode_time_features(t_vec)
        conc_scaled = log10_conc.astype(np.float64).reshape(-1, 1) / 3.0
        joint = np.hstack([z_norm, t_feat, fp_proj, conc_scaled])
        rff_scale = np.sqrt(2.0 / float(self.n_rff_components))
        rff = rff_scale * np.cos(joint @ self._rff_weights + self._rff_phase)
        return np.hstack([joint, rff])

    def fit_condition_sets(
        self,
        condition_sets: Sequence[TahoeX1ConditionSet | tuple[np.ndarray, np.ndarray, str, float]],
        *,
        train_obs_names: Sequence[str] | None = None,
        train_group_ids: Sequence[str] | None = None,
    ) -> TahoeX1ConditionalFlowMatchingHead:
        """Fit OT-CFM velocity field strictly on paired training condition sets."""
        if len(condition_sets) == 0:
            raise ValueError("condition_sets must contain at least 1 training condition.")

        parsed_sets: list[TahoeX1ConditionSet] = []
        emb_dim: int | None = None
        for idx, item in enumerate(condition_sets):
            if isinstance(item, TahoeX1ConditionSet):
                cset = item
            elif isinstance(item, tuple) and len(item) == 4:
                cset = TahoeX1ConditionSet(
                    z_control=item[0],
                    z_treated=item[1],
                    drug_smiles=str(item[2]),
                    concentration_um=float(item[3]),
                    condition_id=f"cond_{idx}",
                )
            else:
                raise ValueError(
                    "Each entry in condition_sets must be a TahoeX1ConditionSet or "
                    "(z_control, z_treated, drug_smiles, concentration_um) tuple."
                )

            z0 = _as_finite_2d_float64(cset.z_control, name=f"condition_sets[{idx}].z_control")
            z1 = _as_finite_2d_float64(cset.z_treated, name=f"condition_sets[{idx}].z_treated")
            if z0.shape[1] != z1.shape[1]:
                raise ValueError(
                    f"Condition {idx} embedding dim mismatch: z_control={z0.shape[1]}, "
                    f"z_treated={z1.shape[1]}."
                )
            if emb_dim is None:
                emb_dim = int(z0.shape[1])
            elif z0.shape[1] != emb_dim:
                raise ValueError(
                    f"Inconsistent embedding dimension across condition_sets: "
                    f"expected {emb_dim}, got {z0.shape[1]}."
                )
            _encode_log10_conc_scalar(cset.concentration_um, zero_conc_log10=self.zero_conc_log10)
            parsed_sets.append(
                TahoeX1ConditionSet(
                    z_control=z0,
                    z_treated=z1,
                    drug_smiles=cset.drug_smiles,
                    concentration_um=cset.concentration_um,
                    condition_id=cset.condition_id,
                )
            )

        assert emb_dim is not None
        rng = np.random.default_rng(self.seed)

        # 1. Compute OT couplings and collect training Morgan fingerprints
        z0_pairs_list: list[np.ndarray] = []
        z1_pairs_list: list[np.ndarray] = []
        fp_pairs_list: list[np.ndarray] = []
        conc_pairs_list: list[np.ndarray] = []

        for idx, cset in enumerate(parsed_sets):
            z0_p, z1_p = compute_ot_coupling(
                cset.z_control,
                cset.z_treated,
                seed=self.seed + idx * 17,
            )
            n_p = z0_p.shape[0]
            fp_b, conc_b = _encode_smiles_and_conc_blocks(
                n_p,
                cset.drug_smiles,
                cset.concentration_um,
                zero_conc_log10=self.zero_conc_log10,
            )
            z0_pairs_list.append(z0_p)
            z1_pairs_list.append(z1_p)
            fp_pairs_list.append(fp_b)
            conc_pairs_list.append(conc_b)

        z0_all = np.vstack(z0_pairs_list)
        z1_all = np.vstack(z1_pairs_list)
        fp_all = np.vstack(fp_pairs_list)
        conc_all = np.vstack(conc_pairs_list)

        # 2. Fit chemical conditioning compressor strictly on training fingerprints
        self._fit_fingerprint_compressor(fp_all, rng)
        fp_proj_pairs = self._project_fingerprints(fp_all)

        # 3. Sample stratified deterministic time knots t in (0, 1) along OT straight bridges
        n_total_pairs = z0_all.shape[0]
        k_knots = self.n_time_knots
        strata = np.arange(k_knots, dtype=np.float64)[np.newaxis, :]
        jitter = rng.uniform(0.2, 0.8, size=(n_total_pairs, k_knots))
        t_grid = (strata + jitter) / float(k_knots)  # strictly in (0, 1)

        t_flat = t_grid.reshape(-1)
        z0_rep = np.repeat(z0_all, repeats=k_knots, axis=0)
        z1_rep = np.repeat(z1_all, repeats=k_knots, axis=0)
        fp_proj_rep = np.repeat(fp_proj_pairs, repeats=k_knots, axis=0)
        conc_rep = np.repeat(conc_all, repeats=k_knots, axis=0)

        t_col = t_flat[:, np.newaxis]
        z_t_all = (1.0 - t_col) * z0_rep + t_col * z1_rep
        u_target = z1_rep - z0_rep

        # 4. Fit training-only standardization and Random Fourier Features + Ridge velocity field
        self._z_mean = z_t_all.mean(axis=0, keepdims=True)
        self._z_scale = np.maximum(z_t_all.std(axis=0, keepdims=True), 1e-4)

        z_norm = (z_t_all - self._z_mean) / self._z_scale
        t_feat = self._encode_time_features(t_flat)
        conc_scaled = conc_rep.astype(np.float64) / 3.0
        joint_train = np.hstack([z_norm, t_feat, fp_proj_rep, conc_scaled])

        # Calibrate RFF kernel bandwidth strictly on training median pairwise distance
        max_sub = min(256, joint_train.shape[0])
        sub_idx = rng.choice(joint_train.shape[0], size=max_sub, replace=False)
        sub_sq = cdist(joint_train[sub_idx], joint_train[sub_idx], metric="sqeuclidean")
        iu = np.triu_indices(max_sub, k=1)
        pos_sq = sub_sq[iu][sub_sq[iu] > 1e-12]
        median_sq = float(np.median(pos_sq)) if pos_sq.size > 0 else float(joint_train.shape[1])
        rff_sigma = np.sqrt(max(median_sq, 1e-4))

        d_in = joint_train.shape[1]
        self._rff_weights = rng.normal(
            loc=0.0,
            scale=1.0 / rff_sigma,
            size=(d_in, self.n_rff_components),
        )
        self._rff_phase = rng.uniform(0.0, 2.0 * np.pi, size=(1, self.n_rff_components))

        psi_train = self._build_velocity_features(z_t_all, t_flat, fp_proj_rep, conc_rep)
        ridge = Ridge(alpha=self.alpha, random_state=self.seed)
        ridge.fit(psi_train, u_target)

        self._velocity_ridge = ridge
        self.embedding_dim_ = emb_dim
        self.train_obs_names_ = (
            frozenset(str(c) for c in train_obs_names)
            if train_obs_names is not None
            else frozenset()
        )
        self.train_group_ids_ = (
            frozenset(str(g) for g in train_group_ids)
            if train_group_ids is not None
            else frozenset()
        )
        self.is_fitted_ = True
        return self

    def fit(
        self,
        z_control: np.ndarray,
        z_treated: np.ndarray,
        *,
        drug_smiles: str | Sequence[str],
        concentration_um: float | Sequence[float],
        control_group_ids: Sequence[str] | None = None,
        treated_group_ids: Sequence[str] | None = None,
        train_obs_names: Sequence[str] | None = None,
    ) -> TahoeX1ConditionalFlowMatchingHead:
        """Fit OT-CFM from control and treated cell embedding matrices and drug/dose metadata.

        Groups treated cells into homogeneous `(group_id, drug_smiles, concentration_um)`
        sets and computes set-level Optimal Transport against the matched control set
        (supporting unequal control/treated cell counts `N0 != N1`).
        """
        z0 = _as_finite_2d_float64(z_control, name="z_control")
        z1 = _as_finite_2d_float64(z_treated, name="z_treated")
        if z0.shape[1] != z1.shape[1]:
            raise ValueError(
                f"Embedding dimension mismatch: z_control={z0.shape[1]}, z_treated={z1.shape[1]}."
            )

        n_treated = z1.shape[0]
        smiles_list = (
            [drug_smiles] * n_treated if isinstance(drug_smiles, str) else list(drug_smiles)
        )
        if len(smiles_list) != n_treated:
            raise ValueError(
                f"Length of drug_smiles ({len(smiles_list)}) must match "
                f"z_treated rows ({n_treated})."
            )

        if isinstance(concentration_um, int | float | np.integer | np.floating) and not isinstance(
            concentration_um, bool
        ):
            conc_list = [float(concentration_um)] * n_treated
        else:
            conc_list = [float(c) for c in concentration_um]
            if len(conc_list) != n_treated:
                raise ValueError(
                    f"Length of concentration_um ({len(conc_list)}) must match "
                    f"z_treated rows ({n_treated})."
                )

        if control_group_ids is not None:
            ctrl_gids = [str(g) for g in control_group_ids]
            if len(ctrl_gids) != z0.shape[0]:
                raise ValueError("control_group_ids length must match z_control rows.")
        else:
            ctrl_gids = ["DEFAULT"] * z0.shape[0]

        if treated_group_ids is not None:
            trt_gids = [str(g) for g in treated_group_ids]
            if len(trt_gids) != n_treated:
                raise ValueError("treated_group_ids length must match z_treated rows.")
        else:
            trt_gids = ["DEFAULT"] * n_treated

        ctrl_by_gid: dict[str, np.ndarray] = {}
        for gid in sorted(set(ctrl_gids)):
            mask = np.array([g == gid for g in ctrl_gids], dtype=bool)
            ctrl_by_gid[gid] = z0[mask]

        grouped_indices: dict[tuple[str, str, float], list[int]] = {}
        for idx in range(n_treated):
            key = (trt_gids[idx], str(smiles_list[idx]), float(conc_list[idx]))
            grouped_indices.setdefault(key, []).append(idx)

        condition_sets: list[TahoeX1ConditionSet] = []
        for (gid, smi, conc), idxs in sorted(grouped_indices.items()):
            z0_ref = ctrl_by_gid.get(gid, z0)
            condition_sets.append(
                TahoeX1ConditionSet(
                    z_control=z0_ref,
                    z_treated=z1[idxs],
                    drug_smiles=smi,
                    concentration_um=conc,
                    condition_id=f"{gid}:{smi}:{conc:g}",
                )
            )

        all_gids = (
            list(set(ctrl_gids) | set(trt_gids))
            if (control_group_ids is not None or treated_group_ids is not None)
            else None
        )
        return self.fit_condition_sets(
            condition_sets,
            train_obs_names=train_obs_names,
            train_group_ids=all_gids,
        )

    def evaluate_velocity(
        self,
        z_t: np.ndarray,
        t: float | np.ndarray,
        *,
        drug_smiles: str | Sequence[str],
        concentration_um: float | Sequence[float],
    ) -> np.ndarray:
        """Evaluate learned conditional velocity `v_theta(z_t, t, c)` as float32 `(N, D)`."""
        if not self.is_fitted_ or self._velocity_ridge is None or self.embedding_dim_ is None:
            raise RuntimeError(
                "TahoeX1ConditionalFlowMatchingHead must be fit before evaluating velocity."
            )

        z_mat = _as_finite_2d_float64(z_t, name="z_t")
        if z_mat.shape[1] != self.embedding_dim_:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim_}, "
                f"got {z_mat.shape[1]}."
            )
        n_cells = z_mat.shape[0]

        if isinstance(t, int | float | np.integer | np.floating) and not isinstance(t, bool):
            t_val = float(t)
            if not np.isfinite(t_val) or not (0.0 <= t_val <= 1.0):
                raise ValueError(f"Time t must be finite in [0, 1], got {t!r}.")
            t_vec = np.full(n_cells, t_val, dtype=np.float64)
        else:
            t_vec = np.asarray(t, dtype=np.float64).ravel()
            if t_vec.shape[0] != n_cells or not np.isfinite(t_vec).all():
                raise ValueError(f"Time vector t must be finite of length {n_cells}.")
            if (t_vec < 0.0).any() or (t_vec > 1.0).any():
                raise ValueError("Time vector t entries must lie in [0, 1].")

        fp_block, conc_block = _encode_smiles_and_conc_blocks(
            n_cells,
            drug_smiles,
            concentration_um,
            zero_conc_log10=self.zero_conc_log10,
        )
        fp_proj = self._project_fingerprints(fp_block)
        psi = self._build_velocity_features(z_mat, t_vec, fp_proj, conc_block)
        vel = np.asarray(self._velocity_ridge.predict(psi), dtype=np.float32)
        if vel.ndim == 1:
            vel = vel[:, np.newaxis]
        return vel

    @staticmethod
    def _tangent_step_and_retract(
        z_base: np.ndarray,
        vel: np.ndarray,
        step_size: float,
        target_radii: np.ndarray,
    ) -> np.ndarray:
        """Project velocity onto the tangent plane, step, and retract onto `target_radii`."""
        norms = np.maximum(np.linalg.norm(z_base, axis=1, keepdims=True), 1e-8)
        u_hat = z_base / norms
        radial_dot = np.sum(vel * u_hat, axis=1, keepdims=True)
        vel_tangent = vel - radial_dot * u_hat
        z_trial = z_base + step_size * vel_tangent
        trial_norms = np.maximum(np.linalg.norm(z_trial, axis=1, keepdims=True), 1e-8)
        return target_radii * (z_trial / trial_norms)

    def predict(
        self,
        z_cell_control: np.ndarray,
        *,
        drug_smiles: str | Sequence[str],
        concentration_um: float | Sequence[float],
        n_steps: int = 16,
        spherical_retraction: bool | None = None,
        eval_obs_names: Sequence[str] | None = None,
        eval_group_ids: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Integrate `dz/dt = v_theta(z_t, t, c)` from `t=0 -> 1` via RK2 midpoint steps.

        Parameters
        ----------
        z_cell_control
            2D array `(N, D_emb)` of untreated control cell embeddings.
        drug_smiles
            Canonical RDKit SMILES string (or per-cell sequence of length `N`).
        concentration_um
            Micromolar drug concentration scalar (or per-cell sequence of length `N`).
        n_steps
            Number of midpoint (RK2) integration steps across `[0, 1]` (default `16`).
        eval_obs_names
            Optional test cell IDs verified to be disjoint from `train_obs_names_`.
        eval_group_ids
            Optional test donor/line IDs verified to be disjoint from `train_group_ids_`.

        Returns
        -------
        np.ndarray
            Transported treated cell embeddings `(N, D_emb)` as `np.float32`.
        """
        if not self.is_fitted_ or self._velocity_ridge is None or self.embedding_dim_ is None:
            raise RuntimeError(
                "TahoeX1ConditionalFlowMatchingHead must be fit before calling predict()."
            )
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}.")

        _check_id_disjointness(self.train_obs_names_, eval_obs_names, label="cell")
        _check_id_disjointness(self.train_group_ids_, eval_group_ids, label="donor/line")

        z_cur = _as_finite_2d_float64(z_cell_control, name="z_cell_control").copy()
        if z_cur.shape[1] != self.embedding_dim_:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim_}, "
                f"got {z_cur.shape[1]}."
            )
        n_cells = z_cur.shape[0]

        fp_block, conc_block = _encode_smiles_and_conc_blocks(
            n_cells,
            drug_smiles,
            concentration_um,
            zero_conc_log10=self.zero_conc_log10,
        )
        fp_proj = self._project_fingerprints(fp_block)

        use_spherical = (
            self.spherical_retraction
            if spherical_retraction is None
            else bool(spherical_retraction)
        )
        target_radii = np.maximum(np.linalg.norm(z_cur, axis=1, keepdims=True), 1e-8)

        dt = 1.0 / float(n_steps)
        for step_idx in range(n_steps):
            t0 = step_idx * dt
            t_vec0 = np.full(n_cells, t0, dtype=np.float64)
            psi0 = self._build_velocity_features(z_cur, t_vec0, fp_proj, conc_block)
            k1 = np.asarray(self._velocity_ridge.predict(psi0), dtype=np.float64)
            if k1.ndim == 1:
                k1 = k1[:, np.newaxis]

            if use_spherical:
                z_mid = self._tangent_step_and_retract(z_cur, k1, 0.5 * dt, target_radii)
            else:
                z_mid = z_cur + 0.5 * dt * k1

            t_mid = np.full(n_cells, t0 + 0.5 * dt, dtype=np.float64)
            psi_mid = self._build_velocity_features(z_mid, t_mid, fp_proj, conc_block)
            k2 = np.asarray(self._velocity_ridge.predict(psi_mid), dtype=np.float64)
            if k2.ndim == 1:
                k2 = k2[:, np.newaxis]

            if use_spherical:
                z_cur = self._tangent_step_and_retract(z_cur, k2, dt, target_radii)
            else:
                z_cur = z_cur + dt * k2

        return z_cur.astype(np.float32, copy=False)
