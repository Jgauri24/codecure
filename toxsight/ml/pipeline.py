"""
ToxSight Pipeline: end-to-end orchestrator for data loading, featurization,
training, and evaluation.

Usage:
    from ml.pipeline import ToxPipeline
    pipeline = ToxPipeline()
    pipeline.run("data/raw/tox21.csv")
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from loguru import logger

from ml.constants import ASSAY_TARGETS, DATA_PROCESSED, DATA_RAW
from ml.features import ToxFeaturizer
from ml.model import ToxPredictor


class ToxPipeline:
    """
    End-to-end pipeline: load CSV → featurize → train → save.

    Attributes:
        featurizer: ToxFeaturizer instance.
        predictor:  ToxPredictor instance.
        smiles_list: List of SMILES strings from the dataset.
        y_df:       DataFrame of assay labels aligned with valid features.
    """

    def __init__(self) -> None:
        """Initialize pipeline components."""
        self.featurizer = ToxFeaturizer()
        self.predictor = ToxPredictor()
        self.smiles_list: list[str] = []
        self.y_df: Optional[pd.DataFrame] = None

    def load_data(
        self,
        csv_path: str,
        smiles_col: str = "smiles",
    ) -> pd.DataFrame:
        """
        Load Tox21 CSV data and auto-detect the SMILES column.

        Args:
            csv_path: Path to the CSV file.
            smiles_col: Name of the SMILES column (will auto-detect if not found).

        Returns:
            Loaded DataFrame.

        Raises:
            FileNotFoundError: If the CSV file does not exist.
            ValueError: If no SMILES column can be found.
        """
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        logger.info(f"Loading data from {path}")
        df = pd.read_csv(path)
        logger.info(f"Loaded {len(df)} rows, columns: {list(df.columns)}")

        # Auto-detect SMILES column
        if smiles_col not in df.columns:
            for candidate in ["SMILES", "smiles", "Smiles", "canonical_smiles", "mol"]:
                if candidate in df.columns:
                    smiles_col = candidate
                    break
            else:
                raise ValueError(
                    f"Cannot find SMILES column. Available: {list(df.columns)}"
                )

        logger.info(f"Using SMILES column: {smiles_col!r}")
        self.smiles_list = df[smiles_col].tolist()
        return df

    def featurize(self, smiles_list: Optional[list[str]] = None) -> np.ndarray:
        """
        Featurize SMILES strings into ML-ready feature matrix.

        Args:
            smiles_list: Optional list of SMILES. If None, uses self.smiles_list.

        Returns:
            Feature matrix X of shape (n_valid, 2058).
        """
        if smiles_list is None:
            smiles_list = self.smiles_list

        logger.info("Starting feature engineering...")
        X, valid_indices = self.featurizer.featurize(smiles_list)
        logger.info(f"Feature matrix shape: {X.shape}")

        self._valid_indices = valid_indices
        return X

    def train(
        self,
        X: np.ndarray,
        y_df: pd.DataFrame,
        cv: bool = True,
    ) -> dict:
        """
        Train models on featurized data.

        Args:
            X:    Feature matrix.
            y_df: Labels DataFrame with assay columns.
            cv:   Whether to run cross-validation.

        Returns:
            Evaluation report dict.
        """
        logger.info("Starting model training...")
        report = self.predictor.train(X, y_df, cv=cv)
        return report

    def run(
        self,
        csv_path: str,
        smiles_col: str = "smiles",
        cv: bool = True,
    ) -> dict:
        """
        Full pipeline: load → featurize → train → save.

        Args:
            csv_path: Path to the Tox21 CSV file.
            smiles_col: SMILES column name.
            cv: Whether to run cross-validation.

        Returns:
            Evaluation report dict.
        """
        # Load
        df = self.load_data(csv_path, smiles_col)

        # Featurize
        X = self.featurize()

        # Align labels with valid rows
        valid_indices = self._valid_indices
        assay_cols = [col for col in ASSAY_TARGETS if col in df.columns]
        self.y_df = df.iloc[valid_indices][assay_cols].reset_index(drop=True)

        # Save processed data
        np.save(DATA_PROCESSED / "X_train.npy", X)
        self.y_df.to_csv(DATA_PROCESSED / "y_train.csv", index=False)

        # Save SMILES for similarity search
        valid_smiles = [self.smiles_list[i] for i in valid_indices]
        pd.Series(valid_smiles, name="smiles").to_csv(
            DATA_PROCESSED / "train_smiles.csv", index=False
        )
        logger.info(f"Processed data saved to {DATA_PROCESSED}")

        # Train
        report = self.train(X, self.y_df, cv=cv)

        # Print summary
        self._print_summary(report)
        return report

    def _print_summary(self, report: dict) -> None:
        """Print formatted training summary."""
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING COMPLETE — PERFORMANCE SUMMARY")
        logger.info("=" * 60)

        roc_values = []
        for assay, metrics in report.items():
            if "roc_auc" in metrics:
                roc = metrics["roc_auc"]["mean"]
                roc_values.append(roc)
                flag = "✓" if roc >= 0.80 else ("⚠" if roc >= 0.70 else "✗")
                logger.info(f"  {flag} {assay:20s}  ROC-AUC = {roc:.3f}")

        if roc_values:
            avg_roc = sum(roc_values) / len(roc_values)
            logger.info(f"\n  Average ROC-AUC: {avg_roc:.3f}")
            target = "✓ TARGET MET" if avg_roc >= 0.80 else "✗ BELOW TARGET (0.80)"
            logger.info(f"  {target}")
