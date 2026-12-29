"""Global Mean-Shift perturbation baseline (SPEC.md Section 5.1)."""

from __future__ import annotations

from typing import Literal

import anndata as ad
import numpy as np

from persister_bench.baselines.identity import (
    _check_eval_alignment_and_leakage,
    _extract_log1p_norm_dense,
    _validate_baseline_anndata,
)


class GlobalMeanShiftBaseline:
    """Global Mean-Shift baseline: ``Y_hat = max(0, X_control + mean_delta_pert)``.

    Computes ``mean_delta_global_`` strictly on ``train_adata`` by pairing each training
    non-control perturbation condition with the matched untreated ``"control"`` cells from
    the same ``patient_or_line_id`` (falling back to the dataset-wide training control mean
    only when a training donor/line lacks direct untreated controls).

    By default (``use_drug_specific_if_seen=False``), ``predict()`` applies the pure
    dataset-wide global perturbation shift ``mean_delta_global_`` across all test queries.
    Per-``drug_name`` mean shifts from training are also recorded in ``drug_deltas_`` and
    can be used for seen compounds when ``use_drug_specific_if_seen=True`` (unseen compounds
    always fall back to ``mean_delta_global_``).
    """

    model_name: str = "Global Mean-Shift"

    def __init__(
        self,
        *,
        use_drug_specific_if_seen: bool = False,
        aggregation: Literal["condition", "cell"] = "condition",
        check_normalization_sum: bool = True,
        allow_tier3_microenvironment: bool = False,
    ) -> None:
        if aggregation not in ("condition", "cell"):
            raise ValueError(f"aggregation must be 'condition' or 'cell', got {aggregation!r}.")
        self.use_drug_specific_if_seen = use_drug_specific_if_seen
        self.aggregation: Literal["condition", "cell"] = aggregation
        self.check_normalization_sum = check_normalization_sum
        self.allow_tier3_microenvironment = allow_tier3_microenvironment

        self.is_fitted_: bool = False
        self.var_names_: tuple[str, ...] | None = None
        self.train_obs_names_: frozenset[str] = frozenset()
        self.train_patient_or_line_ids_: frozenset[str] = frozenset()
        self.mean_delta_global_: np.ndarray | None = None
        self.drug_deltas_: dict[str, np.ndarray] = {}

    def fit(self, train_adata: ad.AnnData) -> GlobalMeanShiftBaseline:
        """Fit global and per-drug mean shift vectors strictly on ``train_adata``."""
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

        if not bool(ctrl_mask.any()):
            raise ValueError("train_adata must contain at least one 'control' cell.")
        if not bool(treated_mask.any()):
            raise ValueError("train_adata must contain at least one non-control perturbation cell.")

        n_genes = x_train.shape[1]
        global_ctrl_mean = x_train[ctrl_mask].astype(np.float64).mean(axis=0)

        pids = obs["patient_or_line_id"].astype(str).to_numpy()
        ctrl_mean_by_pid: dict[str, np.ndarray] = {}
        for pid in sorted(set(pids[ctrl_mask])):
            pid_ctrl_mask = ctrl_mask & (pids == pid)
            ctrl_mean_by_pid[pid] = x_train[pid_ctrl_mask].astype(np.float64).mean(axis=0)

        drugs = obs["drug_name"].astype(str).to_numpy()
        concs = obs["concentration_um"].to_numpy(dtype=np.float64)
        durs = obs["duration_hours"].to_numpy(dtype=np.float64)

        condition_groups: dict[tuple[str, str, str, float, float], list[int]] = {}
        for idx in np.flatnonzero(treated_mask):
            key = (
                str(pids[idx]),
                str(pert_types[idx]),
                str(drugs[idx]),
                float(concs[idx]),
                float(durs[idx]),
            )
            condition_groups.setdefault(key, []).append(int(idx))

        global_sum = np.zeros(n_genes, dtype=np.float64)
        global_weight = 0.0
        drug_sums: dict[str, np.ndarray] = {}
        drug_weights: dict[str, float] = {}

        for key, cell_idxs in sorted(condition_groups.items()):
            pid, _, drug_name, _, _ = key
            mu_treated = x_train[cell_idxs].astype(np.float64).mean(axis=0)
            mu_control = ctrl_mean_by_pid.get(pid, global_ctrl_mean)
            delta_cond = mu_treated - mu_control

            weight = float(len(cell_idxs)) if self.aggregation == "cell" else 1.0
            global_sum += weight * delta_cond
            global_weight += weight

            if drug_name not in drug_sums:
                drug_sums[drug_name] = np.zeros(n_genes, dtype=np.float64)
                drug_weights[drug_name] = 0.0
            drug_sums[drug_name] += weight * delta_cond
            drug_weights[drug_name] += weight

        self.mean_delta_global_ = (global_sum / global_weight).astype(np.float32)
        self.drug_deltas_ = {
            drug: (d_sum / drug_weights[drug]).astype(np.float32)
            for drug, d_sum in sorted(drug_sums.items())
        }
        self.var_names_ = tuple(str(g) for g in train_adata.var_names)
        self.train_obs_names_ = frozenset(str(c) for c in train_adata.obs_names)
        self.train_patient_or_line_ids_ = frozenset(set(pids.tolist()))
        self.is_fitted_ = True
        return self

    def to_gene_delta_dict(self, *, drug_name: str | None = None) -> dict[str, float]:
        """Export fitted mean shift vector as ``{gene_symbol: delta}`` (CellGemma-compatible)."""
        if not self.is_fitted_ or self.mean_delta_global_ is None or self.var_names_ is None:
            raise ValueError("GlobalMeanShiftBaseline must be fitted before exporting deltas.")

        if drug_name is None:
            delta_vec = self.mean_delta_global_
        else:
            if drug_name not in self.drug_deltas_:
                raise KeyError(f"Drug {drug_name!r} was not observed in training perturbations.")
            delta_vec = self.drug_deltas_[drug_name]

        return {gene: float(val) for gene, val in zip(self.var_names_, delta_vec, strict=True)}

    def predict(
        self,
        control_adata: ad.AnnData,
        *,
        drug_name: str | None = None,
        strict_disjoint: bool = True,
        strict_disjoint_patients: bool = False,
    ) -> np.ndarray:
        """Predict perturbed expression ``max(0, X_control + delta)`` as float32."""
        if not self.is_fitted_ or self.mean_delta_global_ is None or self.var_names_ is None:
            raise ValueError("GlobalMeanShiftBaseline must be fitted before calling predict().")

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
        if (
            self.use_drug_specific_if_seen
            and drug_name is not None
            and drug_name in self.drug_deltas_
        ):
            delta = self.drug_deltas_[drug_name]
        else:
            delta = self.mean_delta_global_

        y_hat = np.maximum(np.float32(0.0), x_ctrl + delta[np.newaxis, :])
        return y_hat.astype(np.float32, copy=False)
