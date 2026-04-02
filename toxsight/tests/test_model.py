"""Unit tests for ToxPredictor."""
import numpy as np
import pandas as pd
import pytest
from ml.model import ToxPredictor
from ml.constants import ASSAY_TARGETS, FEATURE_DIM


@pytest.fixture
def dummy_training_data():
    """Create dummy training data for model tests."""
    np.random.seed(42)
    n_samples = 200
    X = np.random.rand(n_samples, FEATURE_DIM).astype(np.float32)

    # Create labels for 2 assays with reasonable class balance
    y_df = pd.DataFrame({
        "NR-AR":  np.random.choice([0, 1, np.nan], size=n_samples, p=[0.6, 0.2, 0.2]),
        "NR-AhR": np.random.choice([0, 1, np.nan], size=n_samples, p=[0.5, 0.3, 0.2]),
    })
    return X, y_df


class TestToxPredictor:
    """Tests for ToxPredictor class."""

    def test_init(self):
        """Predictor should initialize with empty models dict."""
        pred = ToxPredictor()
        assert pred.models == {}
        assert pred.eval_report == {}
        assert not pred.is_ready()

    def test_train_no_cv(self, dummy_training_data):
        """Training without CV should complete and produce models."""
        X, y_df = dummy_training_data
        pred = ToxPredictor()
        report = pred.train(X, y_df, cv=False)

        assert pred.is_ready()
        assert len(pred.models) > 0
        assert isinstance(report, dict)

    def test_predict_single(self, dummy_training_data):
        """Single prediction should return dict of probabilities."""
        X, y_df = dummy_training_data
        pred = ToxPredictor()
        pred.train(X, y_df, cv=False)

        # Predict on first sample
        X_single = X[0:1]
        probs = pred.predict_proba_single(X_single)

        assert isinstance(probs, dict)
        assert len(probs) > 0
        for assay, prob in probs.items():
            assert 0.0 <= prob <= 1.0

    def test_predict_batch(self, dummy_training_data):
        """Batch prediction should return DataFrame of correct shape."""
        X, y_df = dummy_training_data
        pred = ToxPredictor()
        pred.train(X, y_df, cv=False)

        X_batch = X[:10]
        results_df = pred.predict_proba_batch(X_batch)

        assert isinstance(results_df, pd.DataFrame)
        assert results_df.shape[0] == 10
        assert all(0 <= results_df[col].max() <= 1 for col in results_df.columns)

    def test_is_ready(self, dummy_training_data):
        """is_ready should return True after training."""
        X, y_df = dummy_training_data
        pred = ToxPredictor()
        assert not pred.is_ready()
        pred.train(X, y_df, cv=False)
        assert pred.is_ready()

    def test_train_skips_missing_assay(self):
        """Training should skip assays not in y_df columns."""
        np.random.seed(42)
        X = np.random.rand(100, FEATURE_DIM).astype(np.float32)
        y_df = pd.DataFrame({"FAKE_ASSAY": np.random.choice([0, 1], size=100)})

        pred = ToxPredictor()
        report = pred.train(X, y_df, cv=False)

        # None of the ASSAY_TARGETS should be trained
        assert len(pred.models) == 0
