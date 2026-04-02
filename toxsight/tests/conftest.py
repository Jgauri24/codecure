"""Shared pytest fixtures for ToxSight tests."""
import pytest
import numpy as np
import pandas as pd

VALID_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",        # Aspirin
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",   # Caffeine
]
INVALID_SMILES = ["not_a_smiles", "", "ZZZZZ", None]


@pytest.fixture
def aspirin_smiles() -> str:
    """Return aspirin SMILES string."""
    return "CC(=O)Oc1ccccc1C(=O)O"


@pytest.fixture
def caffeine_smiles() -> str:
    """Return caffeine SMILES string."""
    return "Cn1cnc2c1c(=O)n(C)c(=O)n2C"


@pytest.fixture
def valid_smiles_list() -> list[str]:
    """Return list of valid SMILES strings."""
    return VALID_SMILES.copy()


@pytest.fixture
def featurizer():
    """Return an unfitted ToxFeaturizer for unit tests."""
    from ml.features import ToxFeaturizer
    return ToxFeaturizer()
