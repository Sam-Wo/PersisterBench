"""Linear Ridge context probe baseline over control PCA, RDKit Morgan FP, and log10 dose."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from persister_bench.baselines.identity import (
    _check_eval_alignment_and_leakage,
    _extract_log1p_norm_dense,
    _validate_baseline_anndata,
)


@functools.lru_cache(maxsize=16)
def _get_morgan_generator(radius: int, fp_size: int) -> Any:
    """Return cached RDKit MorganGenerator without legacy GetMorganFingerprint warnings."""
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)


def morgan_fingerprint_2048(
    smiles: str,
    *,
    radius: int = 2,
    fp_size: int = 2048,
) -> np.ndarray:
    """Compute a float32 Morgan bit-vector fingerprint (all-zeros for empty SMILES ``""``)."""
    if not isinstance(smiles, str):
        raise ValueError(f"Expected SMILES string, got {type(smiles).__name__}.")
    if radius < 1 or fp_size < 1:
        raise ValueError(f"radius ({radius}) and fp_size ({fp_size}) must be >= 1.")

    if smiles == "":
        return np.zeros(fp_size, dtype=np.float32)
    if not smiles.strip():
        raise ValueError(
            "SMILES string must not be whitespace-only; pass '' for non-chemical conditions."
        )

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid RDKit SMILES string: {smiles!r}")

    gen = _get_morgan_generator(radius, fp_size)
    return gen.GetFingerprintAsNumPy(mol).astype(np.float32)


class RidgeContextProbe:
    """Linear Ridge probe predicting ``Delta X`` from ``[PCA_128 || MorganFP_2048 || log10_uM]``.

    Feature layout (exact width ``n_pca_components + morgan_fp_size + 1``, default ``2177``):
    - ``[0 : n_pca_components]`` (``0:128``): Control cell PCA coordinates fitted strictly on
      training ``"control"`` cells. When ``min(n_train_ctrl, n_genes) < n_pca_components``,
      right-pads remaining PCA columns with ``0.0`` so width is invariantly ``n_pca_components``.
    - ``[n_pca_components : n_pca_components + morgan_fp_size]`` (``128:2176``): 2048-bit
      radius-2 RDKit Morgan fingerprint (all zeros when ``drug_smiles == ""``).
    - ``[n_pca_components + morgan_fp_size]`` (``2176``): ``log10(concentration_uM)`` for
      positive doses, or ``zero_conc_log10`` (default ``-6.0``) when ``concentration_um == 0.0``.
    """

    model_name: str = "Linear Ridge Context Probe"
    DEFAULT_PCA_COMPONENTS: int = 128
    MORGAN_RADIUS: int = 2
    MORGAN_FP_SIZE: int = 2048

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        n_pca_components: int = DEFAULT_PCA_COMPONENTS,
        morgan_radius: int = MORGAN_RADIUS,
        morgan_fp_size: int = MORGAN_FP_SIZE,
        zero_conc_log10: float = -6.0,
        seed: int = 42,
        check_normalization_sum: bool = True,
        allow_tier3_microenvironment: bool = False,
    ) -> None:
        if alpha <= 0.0 or not np.isfinite(alpha):
            raise ValueError(f"alpha must be a finite positive float, got {alpha}.")
        if n_pca_components < 1:
            raise ValueError(f"n_pca_components must be >= 1, got {n_pca_components}.")
        if morgan_radius < 1 or morgan_fp_size < 1:
            raise ValueError("morgan_radius and morgan_fp_size must be >= 1.")
        if not np.isfinite(zero_conc_log10):
            raise ValueError(f"zero_conc_log10 must be finite, got {zero_conc_log10}.")

        self.alpha = float(alpha)
        self.n_pca_components = int(n_pca_components)
        self.morgan_radius = int(morgan_radius)
        self.morgan_fp_size = int(morgan_fp_size)
        self.zero_conc_log10 = float(zero_conc_log10)
        self.seed = int(seed)
        self.check_normalization_sum = check_normalization_sum
        self.allow_tier3_microenvironment = allow_tier3_microenvironment

        self.is_fitted_: bool = False
        self.var_names_: tuple[str, ...] | None = None
        self.train_obs_names_: frozenset[str] = frozenset()
        self.train_patient_or_line_ids_: frozenset[str] = frozenset()
        self.pca_: PCA | None = None
        self.effective_pca_components_: int = 0
        self.ridge_: Ridge | None = None

    @property
    def feature_dim(self) -> int:
        """Total concatenated feature dimension (default ``128 + 2048 + 1 = 2177``)."""
        return self.n_pca_components + self.morgan_fp_size + 1

    def _encode_log10_concentration(self, concentration_um: float) -> np.float32:
        """Map concentration in uM to log10(uM), using ``zero_conc_log10`` at ``0.0``."""
        if isinstance(concentration_um, bool):
            raise ValueError("concentration_um must be a numeric float, not bool.")
        val = float(concentration_um)
        if not np.isfinite(val):
            raise ValueError(f"concentration_um must be finite, got {concentration_um}.")
        if val < 0.0:
            raise ValueError(
                f"concentration_um must be non-negative (>= 0.0), got {concentration_um}."
            )
        if val == 0.0:
            return np.float32(self.zero_conc_log10)
        return np.float32(np.log10(val))

    def _transform_pca_padded(
        self,
        x_ctrl: np.ndarray,
        *,
        pca: PCA | None,
        effective_components: int,
    ) -> np.ndarray:
        """Project ``x_ctrl`` into control PCA space and right-pad with zeros."""
        n_cells = x_ctrl.shape[0]
        padded = np.zeros((n_cells, self.n_pca_components), dtype=np.float32)
        if pca is not None and effective_components > 0:
            z = pca.transform(x_ctrl.astype(np.float64)).astype(np.float32, copy=False)
            padded[:, :effective_components] = z
        return padded

    def _assemble_feature_matrix(
        self,
        x_ctrl: np.ndarray,
        *,
        pca: PCA | None,
        effective_components: int,
        drug_smiles: str | Sequence[str] | np.ndarray | pd.Series,
        concentration_um: float | Sequence[float] | np.ndarray | pd.Series,
    ) -> np.ndarray:
        """Construct ``(N, feature_dim)`` float32 matrix ``[PCA || MorganFP || log10_conc]``."""
        n_cells = x_ctrl.shape[0]
        pca_block = self._transform_pca_padded(
            x_ctrl, pca=pca, effective_components=effective_components
        )

        # Morgan fingerprint block (N, morgan_fp_size)
        if isinstance(drug_smiles, str):
            fp_single = morgan_fingerprint_2048(
                drug_smiles, radius=self.morgan_radius, fp_size=self.morgan_fp_size
            )
            fp_block = np.repeat(fp_single[np.newaxis, :], repeats=n_cells, axis=0)
        else:
            smiles_list = (
                drug_smiles.tolist()
                if isinstance(drug_smiles, np.ndarray | pd.Series)
                else list(drug_smiles)
            )
            if len(smiles_list) != n_cells:
                raise ValueError(
                    f"Length of drug_smiles ({len(smiles_list)}) must match n_cells ({n_cells})."
                )
            fp_cache: dict[str, np.ndarray] = {}
            fp_rows: list[np.ndarray] = []
            for smi in smiles_list:
                if not isinstance(smi, str):
                    raise ValueError(f"Expected string in drug_smiles, got {type(smi).__name__}.")
                if smi not in fp_cache:
                    fp_cache[smi] = morgan_fingerprint_2048(
                        smi, radius=self.morgan_radius, fp_size=self.morgan_fp_size
                    )
                fp_rows.append(fp_cache[smi])
            fp_block = (
                np.vstack(fp_rows).astype(np.float32, copy=False)
                if fp_rows
                else np.zeros((0, self.morgan_fp_size), dtype=np.float32)
            )

        # log10(concentration_uM) block (N, 1)
        if isinstance(concentration_um, int | float | np.integer | np.floating) and not isinstance(
            concentration_um, bool
        ):
            conc_scalar = self._encode_log10_concentration(float(concentration_um))
            conc_block = np.full((n_cells, 1), conc_scalar, dtype=np.float32)
        else:
            conc_list = (
                concentration_um.tolist()
                if isinstance(concentration_um, np.ndarray | pd.Series)
                else list(concentration_um)
            )
            if len(conc_list) != n_cells:
                raise ValueError(
                    f"Length of concentration_um ({len(conc_list)}) must match n_cells ({n_cells})."
                )
            encoded_concs = [self._encode_log10_concentration(c) for c in conc_list]
            conc_block = np.asarray(encoded_concs, dtype=np.float32).reshape(n_cells, 1)

        features = np.hstack([pca_block, fp_block, conc_block]).astype(np.float32, copy=False)
        if features.shape != (n_cells, self.feature_dim):
            raise AssertionError(
                f"Expected feature shape {(n_cells, self.feature_dim)}, got {features.shape}."
            )
        return features

    def fit(self, train_adata: ad.AnnData) -> RidgeContextProbe:
        """Fit control PCA and Ridge perturbation delta weights strictly on ``train_adata``."""
        _validate_baseline_anndata(
            train_adata,
            check_normalization_sum=self.check_normalization_sum,
            allow_tier3_microenvironment=self.allow_tier3_microenvironment,
        )

        x_train = _extract_log1p_norm_dense(train_adata)
        obs = train_adata.obs
        pert_types = obs["perturbation_type"].astype(str).to_numpy()
        ctrl_mask = pert_types == "control"
        treated_mask = ~ctrl_mask

        n_train_ctrl = int(ctrl_mask.sum())
        n_train_treated = int(treated_mask.sum())
        if n_train_ctrl == 0:
            raise ValueError("train_adata must contain at least one 'control' cell.")
        if n_train_treated == 0:
            raise ValueError("train_adata must contain at least one non-control perturbation cell.")

        x_ctrl_train = x_train[ctrl_mask]
        n_genes = x_train.shape[1]

        # Fit PCA strictly on training control cells
        if n_train_ctrl == 1:
            effective_components = 0
            pca: PCA | None = None
        else:
            effective_components = min(self.n_pca_components, n_train_ctrl, n_genes)
            pca = PCA(
                n_components=effective_components,
                svd_solver="full",
                random_state=self.seed,
            )
            pca.fit(x_ctrl_train.astype(np.float64))

        # Matched control baselines strictly from training control cells
        overall_ctrl_mean = x_ctrl_train.astype(np.float64).mean(axis=0).astype(np.float32)
        pids = obs["patient_or_line_id"].astype(str).to_numpy()
        subs = obs["baseline_subcluster"].astype(str).to_numpy()

        pid_ctrl_means: dict[str, np.ndarray] = {}
        for pid in sorted(set(pids[ctrl_mask])):
            m_pid = ctrl_mask & (pids == pid)
            pid_ctrl_means[pid] = x_train[m_pid].astype(np.float64).mean(axis=0).astype(np.float32)

        pid_sub_ctrl_means: dict[tuple[str, str], np.ndarray] = {}
        ctrl_ps_keys = sorted({(str(pids[i]), str(subs[i])) for i in np.flatnonzero(ctrl_mask)})
        for pid, sub in ctrl_ps_keys:
            m_ps = ctrl_mask & (pids == pid) & (subs == sub)
            pid_sub_ctrl_means[(pid, sub)] = (
                x_train[m_ps].astype(np.float64).mean(axis=0).astype(np.float32)
            )

        treated_indices = np.flatnonzero(treated_mask)
        ctrl_ref_rows: list[np.ndarray] = []
        for idx in treated_indices:
            pid_i = str(pids[idx])
            sub_i = str(subs[idx])
            ref = pid_sub_ctrl_means.get((pid_i, sub_i))
            if ref is None:
                ref = pid_ctrl_means.get(pid_i, overall_ctrl_mean)
            ctrl_ref_rows.append(ref)

        x_ctrl_refs = np.vstack(ctrl_ref_rows).astype(np.float32, copy=False)
        delta_y = x_train[treated_indices].astype(np.float64) - x_ctrl_refs.astype(np.float64)

        treated_smiles = obs["drug_smiles"].astype(str).iloc[treated_indices].tolist()
        treated_concs = obs["concentration_um"].to_numpy(dtype=np.float64)[treated_indices]

        x_feat = self._assemble_feature_matrix(
            x_ctrl_refs,
            pca=pca,
            effective_components=effective_components,
            drug_smiles=treated_smiles,
            concentration_um=treated_concs,
        )

        ridge = Ridge(alpha=self.alpha, random_state=self.seed)
        ridge.fit(x_feat.astype(np.float64), delta_y)

        self.pca_ = pca
        self.effective_pca_components_ = effective_components
        self.ridge_ = ridge
        self.var_names_ = tuple(str(g) for g in train_adata.var_names)
        self.train_obs_names_ = frozenset(str(c) for c in train_adata.obs_names)
        self.train_patient_or_line_ids_ = frozenset(set(pids.tolist()))
        self.is_fitted_ = True
        return self

    def build_features(
        self,
        control_input: ad.AnnData | np.ndarray,
        *,
        drug_smiles: str | Sequence[str] | np.ndarray | pd.Series,
        concentration_um: float | Sequence[float] | np.ndarray | pd.Series,
    ) -> np.ndarray:
        """Build ``(N, 2177)`` float32 features ``[PCA_128 || MorganFP_2048 || log10_uM]``."""
        if not self.is_fitted_ or self.var_names_ is None:
            raise ValueError("RidgeContextProbe must be fitted before calling build_features().")

        if isinstance(control_input, ad.AnnData):
            eval_vars = tuple(str(g) for g in control_input.var_names)
            if eval_vars != self.var_names_:
                raise ValueError("control_input var_names do not match fitted training var_names.")
            x_ctrl = _extract_log1p_norm_dense(control_input)
        else:
            x_ctrl = np.asarray(control_input, dtype=np.float32)
            if x_ctrl.ndim != 2 or x_ctrl.shape[1] != len(self.var_names_):
                raise ValueError(
                    f"Expected 2D array with {len(self.var_names_)} gene columns, "
                    f"got {x_ctrl.shape}."
                )

        return self._assemble_feature_matrix(
            x_ctrl,
            pca=self.pca_,
            effective_components=self.effective_pca_components_,
            drug_smiles=drug_smiles,
            concentration_um=concentration_um,
        )

    def predict(
        self,
        control_adata: ad.AnnData,
        *,
        drug_smiles: str,
        concentration_um: float,
        strict_disjoint: bool = True,
        strict_disjoint_patients: bool = False,
    ) -> np.ndarray:
        """Predict perturbed expression ``max(0, X_control + Delta_hat)`` for a query drug/dose."""
        if not self.is_fitted_ or self.ridge_ is None or self.var_names_ is None:
            raise ValueError("RidgeContextProbe must be fitted before calling predict().")
        if not isinstance(drug_smiles, str):
            raise ValueError(
                "predict() expects a single string drug_smiles; "
                "use predict_for_conditions() for per-cell arrays."
            )

        _validate_baseline_anndata(
            control_adata,
            check_normalization_sum=self.check_normalization_sum,
            allow_tier3_microenvironment=self.allow_tier3_microenvironment,
        )
        _check_eval_alignment_and_leakage(
            eval_adata=control_adata,
            fitted_var_names=self.var_names_,
            train_obs_names=self.train_obs_names_,
            train_patient_ids=self.train_patient_or_line_ids_,
            strict_disjoint=strict_disjoint,
            strict_disjoint_patients=strict_disjoint_patients,
        )

        x_ctrl = _extract_log1p_norm_dense(control_adata)
        features = self.build_features(
            x_ctrl,
            drug_smiles=drug_smiles,
            concentration_um=concentration_um,
        )
        delta_hat = self.ridge_.predict(features.astype(np.float64)).astype(np.float32, copy=False)
        if delta_hat.ndim == 1:
            delta_hat = delta_hat[:, np.newaxis]

        y_hat = np.maximum(np.float32(0.0), x_ctrl + delta_hat)
        return y_hat.astype(np.float32, copy=False)

    def predict_for_conditions(
        self,
        control_adata: ad.AnnData,
        *,
        drug_smiles: Sequence[str] | np.ndarray | pd.Series,
        concentration_um: Sequence[float] | np.ndarray | pd.Series,
        strict_disjoint: bool = True,
        strict_disjoint_patients: bool = False,
    ) -> np.ndarray:
        """Predict perturbed expression for per-cell SMILES and concentration arrays."""
        if not self.is_fitted_ or self.ridge_ is None or self.var_names_ is None:
            raise ValueError(
                "RidgeContextProbe must be fitted before calling predict_for_conditions()."
            )

        _validate_baseline_anndata(
            control_adata,
            check_normalization_sum=self.check_normalization_sum,
            allow_tier3_microenvironment=self.allow_tier3_microenvironment,
        )
        _check_eval_alignment_and_leakage(
            eval_adata=control_adata,
            fitted_var_names=self.var_names_,
            train_obs_names=self.train_obs_names_,
            train_patient_ids=self.train_patient_or_line_ids_,
            strict_disjoint=strict_disjoint,
            strict_disjoint_patients=strict_disjoint_patients,
        )

        x_ctrl = _extract_log1p_norm_dense(control_adata)
        features = self.build_features(
            x_ctrl,
            drug_smiles=drug_smiles,
            concentration_um=concentration_um,
        )
        delta_hat = self.ridge_.predict(features.astype(np.float64)).astype(np.float32, copy=False)
        if delta_hat.ndim == 1:
            delta_hat = delta_hat[:, np.newaxis]

        y_hat = np.maximum(np.float32(0.0), x_ctrl + delta_hat)
        return y_hat.astype(np.float32, copy=False)
