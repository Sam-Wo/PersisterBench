"""Mandatory null and linear baselines for PersisterBench (SPEC.md Section 5.1)."""

from persister_bench.baselines.identity import IdentityBaseline
from persister_bench.baselines.mean_shift import GlobalMeanShiftBaseline
from persister_bench.baselines.ridge_probe import RidgeContextProbe, morgan_fingerprint_2048

__all__ = [
    "GlobalMeanShiftBaseline",
    "IdentityBaseline",
    "RidgeContextProbe",
    "morgan_fingerprint_2048",
]
