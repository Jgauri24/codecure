"""
CLI training script for ToxSight.

Usage:
    python scripts/train.py --data data/raw/tox21.csv
    python scripts/train.py --data data/raw/tox21.csv --no-cv    # skip CV for speed
    python scripts/train.py --help
"""

import argparse
import sys
from pathlib import Path
from loguru import logger

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.constants import ASSAY_TARGETS, DATA_PROCESSED
from ml.features import ToxFeaturizer
from ml.model import ToxPredictor


def main() -> None:
    """Main entry point for training script."""
    parser = argparse.ArgumentParser(
        description="Train ToxSight toxicity prediction models on Tox21 data."
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to Tox21 CSV file (e.g. data/raw/tox21.csv)",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Skip cross-validation (faster, but no metrics reported)",
    )
    parser.add_argument(
        "--smiles-col",
        default="smiles",
        help="Name of the SMILES column in the CSV (default: 'smiles')",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        sys.exit(1)

    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} rows, columns: {list(df.columns)}")

    # Find SMILES column
    smiles_col = args.smiles_col
    if smiles_col not in df.columns:
        # Try common alternatives
        for candidate in ["SMILES", "smiles", "Smiles", "canonical_smiles"]:
            if candidate in df.columns:
                smiles_col = candidate
                break
        else:
            logger.error(f"Cannot find SMILES column. Available: {list(df.columns)}")
            sys.exit(1)

    logger.info(f"Using SMILES column: {smiles_col!r}")
    smiles_list = df[smiles_col].tolist()

    # Feature engineering
    logger.info("Starting feature engineering...")
    featurizer = ToxFeaturizer()
    X, valid_indices = featurizer.featurize(smiles_list)
    logger.info(f"Feature matrix shape: {X.shape}")

    # Align labels with valid rows
    assay_cols = [col for col in ASSAY_TARGETS if col in df.columns]
    y_df = df.iloc[valid_indices][assay_cols].reset_index(drop=True)

    # Save processed data
    import numpy as np
    np.save(DATA_PROCESSED / "X_train.npy", X)
    y_df.to_csv(DATA_PROCESSED / "y_train.csv", index=False)

    # Save SMILES for similarity search later
    valid_smiles = [smiles_list[i] for i in valid_indices]
    pd.Series(valid_smiles, name="smiles").to_csv(
        DATA_PROCESSED / "train_smiles.csv", index=False
    )
    logger.info(f"Processed data saved to {DATA_PROCESSED}")

    # Model training
    logger.info("Starting model training...")
    predictor = ToxPredictor()
    report = predictor.train(X, y_df, cv=not args.no_cv)

    # Print summary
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
    else:
        logger.warning("No assays were trained — check your data.")


if __name__ == "__main__":
    main()
