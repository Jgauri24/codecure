"""
Feature engineering for ToxSight.
Converts SMILES strings into 2058-dimensional feature vectors:
  - 2048 Morgan circular fingerprint bits (ECFP4, radius=2)
  - 10 RDKit physicochemical descriptors

Usage:
    featurizer = ToxFeaturizer()
    X = featurizer.featurize(smiles_list)          # fit + transform
    X = featurizer.transform(new_smiles_list)       # transform only
    featurizer.save()  /  featurizer.load()
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Optional
from loguru import logger

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    logger.warning("RDKit not installed. Feature engineering will not work.")

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from ml.constants import (
    MORGAN_RADIUS, MORGAN_BITS, DESCRIPTOR_NAMES, FEATURE_DIM,
    FEATURE_NAMES, MODELS_DIR,
)


class ToxFeaturizer:
    """
    Converts SMILES strings to ML-ready feature vectors.

    The feature vector is [Morgan fingerprint (2048 bits) | RDKit descriptors (10)].
    Only the descriptor portion is scaled — fingerprint bits are binary and stay as-is.
    """

    SCALER_PATH = MODELS_DIR / "scaler.pkl"
    IMPUTER_PATH = MODELS_DIR / "imputer.pkl"

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median")
        self._fitted = False

    # ── Single-molecule methods ────────────────────────────────────────────

    def smiles_to_morgan(
        self,
        smiles: str,
        radius: int = MORGAN_RADIUS,
        n_bits: int = MORGAN_BITS,
    ) -> Optional[np.ndarray]:
        """
        Convert a SMILES string to a Morgan circular fingerprint bit vector.

        Uses RDKit's ECFP4 algorithm (radius=2, 2048 bits by default).
        Each bit indicates presence/absence of a circular substructure.

        Args:
            smiles: Valid SMILES string.
            radius: Morgan algorithm radius. 2 = ECFP4, 3 = ECFP6.
            n_bits: Fingerprint length. Higher = fewer hash collisions.

        Returns:
            Binary numpy array of shape (n_bits,), or None if SMILES is invalid.

        Raises:
            ValueError: If n_bits is not a positive integer.
        """
        if not RDKIT_AVAILABLE:
            logger.error("RDKit not available.")
            return None
        if not smiles or not isinstance(smiles, str):
            return None
        try:
            mol = Chem.MolFromSmiles(smiles.strip())
            if mol is None:
                logger.warning(f"RDKit rejected SMILES: {smiles!r}")
                return None
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            return np.array(fp, dtype=np.float32)
        except Exception as exc:
            logger.error(f"Morgan fingerprint failed for {smiles!r}: {exc}")
            return None

    def smiles_to_descriptors(self, smiles: str) -> Optional[np.ndarray]:
        """
        Compute 10 RDKit physicochemical descriptors for a molecule.

        Descriptors computed (in order):
            MolWt, MolLogP, NumHDonors, NumHAcceptors, NumRotatableBonds,
            NumAromaticRings, NumHeteroatoms, TPSA, FractionCSP3, RingCount

        Args:
            smiles: Valid SMILES string.

        Returns:
            Float numpy array of shape (10,), or None if SMILES is invalid.
            Individual descriptors that fail to compute are set to np.nan.
        """
        if not RDKIT_AVAILABLE:
            return None
        if not smiles or not isinstance(smiles, str):
            return None
        try:
            mol = Chem.MolFromSmiles(smiles.strip())
            if mol is None:
                return None

            desc_fns = {
                "MolWt":             Descriptors.MolWt,
                "MolLogP":           Descriptors.MolLogP,
                "NumHDonors":        Descriptors.NumHDonors,
                "NumHAcceptors":     Descriptors.NumHAcceptors,
                "NumRotatableBonds": Descriptors.NumRotatableBonds,
                "NumAromaticRings":  Descriptors.NumAromaticRings,
                "NumHeteroatoms":    Descriptors.NumHeteroatoms,
                "TPSA":             Descriptors.TPSA,
                "FractionCSP3":     Descriptors.FractionCSP3,
                "RingCount":        Descriptors.RingCount,
            }

            values = []
            for name, fn in desc_fns.items():
                try:
                    values.append(float(fn(mol)))
                except Exception:
                    logger.debug(f"Descriptor {name} failed for {smiles!r}, using NaN")
                    values.append(np.nan)

            return np.array(values, dtype=np.float32)
        except Exception as exc:
            logger.error(f"Descriptor computation failed for {smiles!r}: {exc}")
            return None

    def smiles_to_vector(self, smiles: str) -> Optional[np.ndarray]:
        """
        Combine Morgan fingerprint + descriptors into one raw (unscaled) vector.

        Args:
            smiles: Valid SMILES string.

        Returns:
            Float numpy array of shape (2058,), or None if SMILES is invalid.
        """
        fp = self.smiles_to_morgan(smiles)
        desc = self.smiles_to_descriptors(smiles)
        if fp is None or desc is None:
            return None
        return np.concatenate([fp, desc])

    # ── Batch methods ──────────────────────────────────────────────────────

    def featurize(self, smiles_list: list[str]) -> tuple[np.ndarray, list[int]]:
        """
        Fit the scaler/imputer on this dataset and return scaled feature matrix.

        Call this ONCE on training data. For new data, use transform().

        Args:
            smiles_list: List of SMILES strings.

        Returns:
            Tuple of:
              - X: float32 array of shape (n_valid, 2058)
              - valid_indices: list of original indices that produced valid features
        """
        raw, valid_indices = self._raw_matrix(smiles_list)

        # Impute + scale descriptor columns only (last 10 features)
        desc_cols = raw[:, MORGAN_BITS:]
        desc_cols = self.imputer.fit_transform(desc_cols)
        desc_cols = self.scaler.fit_transform(desc_cols)

        raw[:, MORGAN_BITS:] = desc_cols
        self._fitted = True
        self.save()
        return raw.astype(np.float32), valid_indices

    def transform(self, smiles_list: list[str]) -> tuple[np.ndarray, list[int]]:
        """
        Transform new SMILES using already-fitted scaler/imputer.

        Args:
            smiles_list: List of SMILES strings.

        Returns:
            Same tuple as featurize().

        Raises:
            RuntimeError: If called before fit (featurize) or load().
        """
        if not self._fitted:
            raise RuntimeError(
                "ToxFeaturizer is not fitted. Call featurize() on training data "
                "or load() a saved featurizer first."
            )
        raw, valid_indices = self._raw_matrix(smiles_list)
        desc_cols = raw[:, MORGAN_BITS:]
        desc_cols = self.imputer.transform(desc_cols)
        desc_cols = self.scaler.transform(desc_cols)
        raw[:, MORGAN_BITS:] = desc_cols
        return raw.astype(np.float32), valid_indices

    def transform_single(self, smiles: str) -> Optional[np.ndarray]:
        """
        Transform a single SMILES string. Returns shape (1, 2058) or None.

        Args:
            smiles: Valid SMILES string.

        Returns:
            Float32 array of shape (1, 2058), or None if SMILES is invalid.
        """
        if not self._fitted:
            raise RuntimeError("ToxFeaturizer is not fitted. Call load() first.")
        raw = self.smiles_to_vector(smiles)
        if raw is None:
            return None
        raw = raw.reshape(1, -1)
        desc_cols = raw[:, MORGAN_BITS:]
        desc_cols = self.imputer.transform(desc_cols)
        desc_cols = self.scaler.transform(desc_cols)
        raw[:, MORGAN_BITS:] = desc_cols
        return raw.astype(np.float32)

    # ── Persistence ────────────────────────────────────────────────────────

    def save(self) -> None:
        """Save fitted scaler and imputer to MODELS_DIR."""
        joblib.dump(self.scaler, self.SCALER_PATH)
        joblib.dump(self.imputer, self.IMPUTER_PATH)
        logger.info(f"Featurizer saved to {MODELS_DIR}")

    def load(self) -> "ToxFeaturizer":
        """
        Load fitted scaler and imputer from MODELS_DIR.

        Returns:
            self (for chaining)

        Raises:
            FileNotFoundError: If saved files do not exist yet.
        """
        if not self.SCALER_PATH.exists():
            raise FileNotFoundError(
                f"No saved scaler at {self.SCALER_PATH}. Run training first."
            )
        self.scaler = joblib.load(self.SCALER_PATH)
        self.imputer = joblib.load(self.IMPUTER_PATH)
        self._fitted = True
        return self

    # ── Internal helpers ───────────────────────────────────────────────────

    def _raw_matrix(
        self, smiles_list: list[str]
    ) -> tuple[np.ndarray, list[int]]:
        """Build raw (unscaled) feature matrix, skipping invalid SMILES."""
        rows, valid_indices = [], []
        for i, smi in enumerate(smiles_list):
            vec = self.smiles_to_vector(smi)
            if vec is not None:
                rows.append(vec)
                valid_indices.append(i)
            else:
                logger.warning(f"Skipping index {i}: invalid SMILES {smi!r}")

        if not rows:
            raise ValueError("No valid SMILES in input list.")

        return np.stack(rows, axis=0), valid_indices
