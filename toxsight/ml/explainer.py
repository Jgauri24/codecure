"""
ToxExplainer: SHAP-based explainability with atom-level attribution.

The key insight: Morgan fingerprint bits map back to specific atoms via
AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits, bitInfo=bi).
When SHAP says bit_483 drives toxicity, we find which atom(s) generated
bit_483 and highlight them.

Usage:
    explainer = ToxExplainer(predictor)
    result = explainer.explain(smiles, assay_name, X_single)
    # result['atom_weights'] -> {atom_idx: shap_contribution}
    # result['top_features'] -> [(name, shap_val), ...]
"""

import numpy as np
from typing import Optional
from loguru import logger

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed. Explanations will not work.")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

from ml.constants import MORGAN_RADIUS, MORGAN_BITS, FEATURE_NAMES, ASSAY_TARGETS
from ml.model import ToxPredictor


class ToxExplainer:
    """
    Computes SHAP explanations and maps them to molecular atoms.

    One shap.TreeExplainer is created per assay model on first use (lazy init).
    """

    def __init__(self, predictor: ToxPredictor) -> None:
        """
        Initialize ToxExplainer with a trained ToxPredictor.

        Args:
            predictor: A ToxPredictor instance with loaded models.
        """
        self.predictor = predictor
        self._explainers: dict[str, shap.TreeExplainer] = {}

    def _get_explainer(self, assay: str) -> Optional["shap.TreeExplainer"]:
        """
        Lazily create and cache TreeExplainer for an assay model.

        Args:
            assay: Assay name from ASSAY_TARGETS.

        Returns:
            shap.TreeExplainer instance, or None if model is missing.
        """
        if not SHAP_AVAILABLE:
            logger.error("SHAP not available.")
            return None
        if assay not in self._explainers:
            model = self.predictor.models.get(assay)
            if model is None:
                logger.warning(f"No trained model for assay {assay}")
                return None
            try:
                self._explainers[assay] = shap.TreeExplainer(model)
            except Exception as exc:
                logger.error(f"Failed to create TreeExplainer for {assay}: {exc}")
                return None
        return self._explainers[assay]

    def explain(
        self,
        smiles: str,
        assay: str,
        X: np.ndarray,
        top_k: int = 15,
    ) -> Optional[dict]:
        """
        Compute SHAP explanation for one molecule and one assay.

        Steps:
        1. Run TreeExplainer to get SHAP values (shape: (1, 2058))
        2. Find top_k features by |SHAP value|
        3. For each active Morgan bit in top features, map back to atoms
           using GetMorganFingerprintAsBitVect(bitInfo=) — gives (atom_idx, radius) pairs
        4. Accumulate SHAP contributions per atom

        Args:
            smiles: SMILES string of the molecule.
            assay:  Assay name from ASSAY_TARGETS.
            X:      Feature array shape (1, 2058) from ToxFeaturizer.transform_single().
            top_k:  Number of top SHAP features to return.

        Returns:
            Dict with keys:
              'assay'         : str
              'predicted_prob': float
              'base_value'    : float  (SHAP expected value = baseline probability)
              'shap_values'   : np.ndarray shape (2058,)
              'top_features'  : list of (feature_name, shap_value) tuples, len=top_k
              'atom_weights'  : dict {atom_idx: float} for molecule highlighting
            Returns None if SMILES invalid or model missing.
        """
        if not RDKIT_AVAILABLE:
            logger.error("RDKit not available for explanation.")
            return None

        explainer = self._get_explainer(assay)
        if explainer is None:
            return None

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning(f"Invalid SMILES for explanation: {smiles!r}")
            return None

        # ── Step 1: SHAP values ────────────────────────────────────────────
        try:
            shap_vals = explainer.shap_values(X)   # shape: (1, 2058)
            shap_vals = np.array(shap_vals).squeeze()  # shape: (2058,)

            # Handle both scalar and array expected_value
            base_val = explainer.expected_value
            if isinstance(base_val, (list, np.ndarray)):
                base_value = float(base_val[1]) if len(base_val) > 1 else float(base_val[0])
            else:
                base_value = float(base_val)
        except Exception as exc:
            logger.error(f"SHAP computation failed for {assay}: {exc}")
            return None

        # ── Step 2: Top-k features ─────────────────────────────────────────
        abs_shap = np.abs(shap_vals)
        top_indices = np.argsort(abs_shap)[::-1][:top_k]
        top_features = [
            (FEATURE_NAMES[i], float(shap_vals[i]))
            for i in top_indices
        ]

        # ── Step 3: Atom-level attribution ────────────────────────────────
        atom_weights = self._map_shap_to_atoms(mol, shap_vals, X)

        # ── Step 4: Predicted probability ─────────────────────────────────
        model = self.predictor.models.get(assay)
        try:
            predicted_prob = float(model.predict_proba(X)[0, 1]) if model else 0.0
        except Exception as exc:
            logger.error(f"Prediction failed during explanation for {assay}: {exc}")
            predicted_prob = 0.0

        return {
            "assay":          assay,
            "predicted_prob": round(predicted_prob, 4),
            "base_value":     round(base_value, 4),
            "shap_values":    shap_vals,
            "top_features":   top_features,
            "atom_weights":   atom_weights,
        }

    def _map_shap_to_atoms(
        self,
        mol,
        shap_vals: np.ndarray,
        X: np.ndarray,
    ) -> dict[int, float]:
        """
        Map Morgan fingerprint SHAP values back to individual atoms.

        Algorithm:
        1. Compute Morgan bit info: which (atom, radius) pairs generated each bit.
           Uses AllChem.GetMorganFingerprintAsBitVect with bitInfo parameter —
           returns dict {bit_idx: [(atom_idx, radius), ...]}
        2. For each active bit (X[0, bit_idx] == 1.0) that appears in SHAP features,
           propagate its SHAP value to the central atom.
        3. If an atom is covered by multiple bits, accumulate contributions.

        Args:
            mol:       RDKit Mol object.
            shap_vals: SHAP values array of shape (2058,).
            X:         Feature array of shape (1, 2058), binary at [0, :2048].

        Returns:
            Dict {atom_idx: total_shap_contribution}.
            Positive = increases toxicity (highlight red).
            Negative = decreases toxicity (highlight green).
        """
        atom_weights: dict[int, float] = {}

        # Get Morgan bit info: {bit_idx: [(atom_idx, radius), ...]}
        # IMPORTANT: Use the CORRECT API — pass bitInfo as kwarg to
        # GetMorganFingerprintAsBitVect, which populates the dict.
        bi: dict[int, list[tuple[int, int]]] = {}
        try:
            _ = AllChem.GetMorganFingerprintAsBitVect(
                mol,
                MORGAN_RADIUS,
                nBits=MORGAN_BITS,
                bitInfo=bi,
            )
        except Exception as exc:
            logger.error(f"GetMorganFingerprintAsBitVect with bitInfo failed: {exc}")
            return atom_weights

        # Only process bits that are active in this molecule
        active_bits = set(np.where(X[0, :MORGAN_BITS] > 0.5)[0])

        for bit_idx, atom_radius_pairs in bi.items():
            if bit_idx not in active_bits:
                continue

            shap_contribution = float(shap_vals[bit_idx])

            # Each active bit may be generated by multiple (atom, radius) pairs.
            # Distribute SHAP value equally among contributing atoms.
            n_atoms = len(atom_radius_pairs)
            per_atom = shap_contribution / n_atoms if n_atoms > 0 else 0.0

            for atom_idx, _ in atom_radius_pairs:
                atom_weights[atom_idx] = atom_weights.get(atom_idx, 0.0) + per_atom

        return atom_weights

    def explain_all_assays(
        self,
        smiles: str,
        X: np.ndarray,
    ) -> dict[str, Optional[dict]]:
        """
        Run explain() for all trained assays.

        Args:
            smiles: SMILES string of the molecule.
            X:      Feature array shape (1, 2058).

        Returns:
            Dict {assay_name: explanation_dict or None}
        """
        return {
            assay: self.explain(smiles, assay, X)
            for assay in self.predictor.models
        }
