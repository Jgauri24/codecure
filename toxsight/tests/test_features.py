"""Unit tests for ToxFeaturizer."""
import numpy as np
import pytest
from ml.features import ToxFeaturizer
from ml.constants import MORGAN_BITS, N_DESCRIPTORS, FEATURE_DIM


class TestMorganFingerprint:
    """Tests for Morgan fingerprint generation."""

    def test_morgan_valid(self, featurizer, aspirin_smiles):
        """Valid SMILES should produce a binary fingerprint of correct shape."""
        fp = featurizer.smiles_to_morgan(aspirin_smiles)
        assert fp is not None
        assert fp.shape == (MORGAN_BITS,)
        assert set(np.unique(fp)).issubset({0.0, 1.0})
        assert fp.sum() > 0  # At least some bits should be active

    def test_morgan_invalid_smiles(self, featurizer):
        """Invalid SMILES should return None gracefully."""
        assert featurizer.smiles_to_morgan("not_a_smiles") is None
        assert featurizer.smiles_to_morgan("") is None
        assert featurizer.smiles_to_morgan(None) is None

    def test_morgan_different_molecules(self, featurizer, aspirin_smiles, caffeine_smiles):
        """Different molecules should produce different fingerprints."""
        fp1 = featurizer.smiles_to_morgan(aspirin_smiles)
        fp2 = featurizer.smiles_to_morgan(caffeine_smiles)
        assert fp1 is not None
        assert fp2 is not None
        assert not np.array_equal(fp1, fp2)


class TestDescriptors:
    """Tests for physicochemical descriptor computation."""

    def test_descriptors_valid(self, featurizer, aspirin_smiles):
        """Valid SMILES should produce descriptors of correct shape."""
        desc = featurizer.smiles_to_descriptors(aspirin_smiles)
        assert desc is not None
        assert desc.shape == (N_DESCRIPTORS,)
        assert not np.any(np.isnan(desc))  # No NaN for standard molecules

    def test_descriptors_invalid(self, featurizer):
        """Invalid SMILES should return None."""
        assert featurizer.smiles_to_descriptors("INVALID") is None
        assert featurizer.smiles_to_descriptors("") is None

    def test_aspirin_mw(self, featurizer, aspirin_smiles):
        """Aspirin molecular weight should be approximately 180.16 Da."""
        desc = featurizer.smiles_to_descriptors(aspirin_smiles)
        assert desc is not None
        mw = desc[0]  # First descriptor is MolWt
        assert 179 < mw < 181


class TestBatchFeaturization:
    """Tests for batch featurization methods."""

    def test_featurize_batch(self, featurizer, valid_smiles_list):
        """Batch featurize should return correct shape and valid indices."""
        X, valid_idx = featurizer.featurize(valid_smiles_list)
        assert X.shape == (len(valid_smiles_list), FEATURE_DIM)
        assert len(valid_idx) == len(valid_smiles_list)
        assert X.dtype == np.float32

    def test_featurize_skips_invalid(self, featurizer):
        """Invalid SMILES in a batch should be skipped."""
        mixed = [
            "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin - valid
            "INVALID",                  # Invalid
            "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # Caffeine - valid
        ]
        X, valid_idx = featurizer.featurize(mixed)
        assert X.shape[0] == 2
        assert 1 not in valid_idx
        assert 0 in valid_idx
        assert 2 in valid_idx

    def test_featurize_all_invalid_raises(self, featurizer):
        """All-invalid batch should raise ValueError."""
        with pytest.raises(ValueError, match="No valid SMILES"):
            featurizer.featurize(["INVALID1", "INVALID2"])


class TestTransform:
    """Tests for transform (fitted) methods."""

    def test_transform_single_after_fit(self, featurizer, valid_smiles_list, aspirin_smiles):
        """transform_single should work after featurize (fit)."""
        featurizer.featurize(valid_smiles_list)
        X = featurizer.transform_single(aspirin_smiles)
        assert X is not None
        assert X.shape == (1, FEATURE_DIM)
        assert X.dtype == np.float32

    def test_transform_single_before_fit_raises(self, featurizer, aspirin_smiles):
        """transform_single before fit should raise RuntimeError."""
        with pytest.raises(RuntimeError):
            featurizer.transform_single(aspirin_smiles)

    def test_transform_single_invalid_returns_none(self, featurizer, valid_smiles_list):
        """transform_single with invalid SMILES should return None."""
        featurizer.featurize(valid_smiles_list)
        result = featurizer.transform_single("INVALID")
        assert result is None
