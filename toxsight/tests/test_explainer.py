"""Unit tests for ToxExplainer."""
import numpy as np
import pandas as pd
import pytest
from ml.features import ToxFeaturizer
from ml.model import ToxPredictor
from ml.explainer import ToxExplainer
from ml.constants import FEATURE_DIM, MORGAN_BITS


@pytest.fixture
def trained_pipeline():
    """Create a simple trained pipeline for explainer tests."""
    np.random.seed(42)
    n_samples = 200
    X = np.random.rand(n_samples, FEATURE_DIM).astype(np.float32)

    y_df = pd.DataFrame({
        "NR-AhR": np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]),
    })

    pred = ToxPredictor()
    pred.train(X, y_df, cv=False)
    return pred


@pytest.fixture
def explainer(trained_pipeline):
    """Create a ToxExplainer with trained models."""
    return ToxExplainer(trained_pipeline)


class TestToxExplainer:
    """Tests for ToxExplainer class."""

    def test_explain_valid(self, explainer):
        """Explaining a valid molecule should return a result dict."""
        smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
        featurizer = ToxFeaturizer()

        # Need to fit featurizer first
        featurizer.featurize([smiles, "Cn1cnc2c1c(=O)n(C)c(=O)n2C"])
        X = featurizer.transform_single(smiles)
        assert X is not None

        result = explainer.explain(smiles, "NR-AhR", X)

        assert result is not None
        assert "assay" in result
        assert "predicted_prob" in result
        assert "base_value" in result
        assert "shap_values" in result
        assert "top_features" in result
        assert "atom_weights" in result
        assert result["assay"] == "NR-AhR"
        assert 0.0 <= result["predicted_prob"] <= 1.0

    def test_explain_invalid_smiles(self, explainer):
        """Explaining an invalid SMILES should return None."""
        X = np.random.rand(1, FEATURE_DIM).astype(np.float32)
        result = explainer.explain("INVALID_SMILES", "NR-AhR", X)
        assert result is None

    def test_explain_missing_assay(self, explainer):
        """Explaining for a non-trained assay should return None."""
        X = np.random.rand(1, FEATURE_DIM).astype(np.float32)
        result = explainer.explain("CC(=O)Oc1ccccc1C(=O)O", "NR-AR", X)
        assert result is None

    def test_top_features_length(self, explainer):
        """Top features should have correct length."""
        smiles = "CC(=O)Oc1ccccc1C(=O)O"
        featurizer = ToxFeaturizer()
        featurizer.featurize([smiles, "Cn1cnc2c1c(=O)n(C)c(=O)n2C"])
        X = featurizer.transform_single(smiles)

        result = explainer.explain(smiles, "NR-AhR", X, top_k=10)
        assert result is not None
        assert len(result["top_features"]) == 10

    def test_atom_weights_valid_indices(self, explainer):
        """Atom weights should only reference valid atom indices."""
        smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin has 13 heavy atoms
        featurizer = ToxFeaturizer()
        featurizer.featurize([smiles, "Cn1cnc2c1c(=O)n(C)c(=O)n2C"])
        X = featurizer.transform_single(smiles)

        result = explainer.explain(smiles, "NR-AhR", X)
        assert result is not None

        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        n_atoms = mol.GetNumAtoms()

        for atom_idx in result["atom_weights"]:
            assert 0 <= atom_idx < n_atoms

    def test_explain_all_assays(self, explainer):
        """explain_all_assays should return dict with all trained assays."""
        smiles = "CC(=O)Oc1ccccc1C(=O)O"
        featurizer = ToxFeaturizer()
        featurizer.featurize([smiles, "Cn1cnc2c1c(=O)n(C)c(=O)n2C"])
        X = featurizer.transform_single(smiles)

        results = explainer.explain_all_assays(smiles, X)
        assert isinstance(results, dict)
        assert "NR-AhR" in results
