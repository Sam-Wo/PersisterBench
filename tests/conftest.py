"""Shared pytest fixtures loading strictly fixtures/mock_50cells_200genes.h5ad."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import pytest

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "mock_50cells_200genes.h5ad"


@pytest.fixture(scope="session")
def fixture_path() -> Path:
    """Return path to the canonical 50x200 synthetic fixture."""
    assert FIXTURE_PATH.exists(), f"Missing synthetic fixture at {FIXTURE_PATH}"
    return FIXTURE_PATH


@pytest.fixture()
def mock_adata(fixture_path: Path) -> ad.AnnData:
    """Return a fresh in-memory copy of the 50x200 synthetic fixture for each test."""
    return ad.read_h5ad(fixture_path)
