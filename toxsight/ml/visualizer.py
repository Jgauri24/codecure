"""
MoleculeVisualizer: RDKit-based 2D molecule drawing with SHAP atom highlighting.

Key method: draw_with_atom_highlights() takes atom_weights from ToxExplainer
and colors atoms red (toxic contribution) or green (protective contribution).
"""

import io
import base64
import numpy as np
from typing import Optional
from loguru import logger
from PIL import Image

try:
    from rdkit import Chem
    from rdkit.Chem import Draw, AllChem, Descriptors
    from rdkit.Chem.Draw import rdMolDraw2D
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    logger.warning("RDKit not installed. Molecule visualization will not work.")

from ml.constants import TOXIC_SMARTS


def _normalize_weights(
    weights: dict[int, float],
    clip_percentile: float = 95.0,
) -> dict[int, float]:
    """
    Normalize atom weights to [-1, 1] range using percentile clipping
    to prevent one extreme atom from washing out all others.

    Args:
        weights: Dict {atom_idx: raw_shap_weight}.
        clip_percentile: Percentile for clipping extreme values.

    Returns:
        Dict {atom_idx: normalized_weight} in range [-1, 1].
    """
    if not weights:
        return {}
    vals = np.array(list(weights.values()))
    abs_vals = np.abs(vals)
    clip_val = np.percentile(abs_vals, clip_percentile)
    clip_val = max(clip_val, 1e-6)
    return {
        atom: float(np.clip(w / clip_val, -1.0, 1.0))
        for atom, w in weights.items()
    }


def _weight_to_color(
    weight: float,
) -> tuple[float, float, float]:
    """
    Map a normalized weight [-1, 1] to an RGB color tuple (0–1 range).

    Positive (toxic) -> red gradient.
    Negative (protective) -> green gradient.
    Near zero -> light gray.

    Args:
        weight: Normalized weight in range [-1, 1].

    Returns:
        RGB tuple with values in [0.0, 1.0].
    """
    if weight > 0:
        intensity = weight  # 0 to 1
        return (1.0, 1.0 - intensity * 0.8, 1.0 - intensity * 0.8)  # white→red
    elif weight < 0:
        intensity = -weight  # 0 to 1
        return (1.0 - intensity * 0.8, 1.0, 1.0 - intensity * 0.8)  # white→green
    else:
        return (0.95, 0.95, 0.95)  # near-white gray


class MoleculeVisualizer:
    """Draw RDKit molecules with optional SHAP-based atom highlighting."""

    @staticmethod
    def draw_molecule(
        smiles: str,
        size: tuple[int, int] = (400, 300),
        background: tuple[int, int, int, int] = (255, 255, 255, 255),
    ) -> Optional[Image.Image]:
        """
        Draw a plain 2D molecule structure.

        Args:
            smiles: Valid SMILES string.
            size:   (width, height) in pixels.
            background: RGBA background color tuple.

        Returns:
            PIL Image, or None if SMILES is invalid.
        """
        if not RDKIT_AVAILABLE:
            logger.error("RDKit not available for drawing.")
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning(f"Cannot draw invalid SMILES: {smiles!r}")
            return None
        try:
            AllChem.Compute2DCoords(mol)
            img = Draw.MolToImage(mol, size=size)
            return img
        except Exception as exc:
            logger.error(f"draw_molecule failed: {exc}")
            return None

    @staticmethod
    def draw_with_atom_highlights(
        smiles: str,
        atom_weights: dict[int, float],
        size: tuple[int, int] = (500, 400),
    ) -> Optional[Image.Image]:
        """
        Draw molecule with atoms colored by SHAP toxicity contribution.

        Red atoms increase toxicity risk (positive SHAP).
        Green atoms decrease toxicity risk (negative SHAP).
        White/gray atoms have minimal contribution.

        Args:
            smiles:       Valid SMILES string.
            atom_weights: Dict {atom_idx: shap_contribution} from ToxExplainer.
            size:         (width, height) in pixels.

        Returns:
            PIL Image with colored atoms, or plain drawing if highlighting fails.
        """
        if not RDKIT_AVAILABLE:
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        try:
            AllChem.Compute2DCoords(mol)
            normalized = _normalize_weights(atom_weights)

            highlight_atoms = list(normalized.keys())
            highlight_colors = {
                atom_idx: _weight_to_color(w)
                for atom_idx, w in normalized.items()
            }
            highlight_radii = {
                atom_idx: 0.5 for atom_idx in highlight_atoms
            }

            drawer = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
            drawer.drawOptions().addAtomIndices = False
            drawer.DrawMolecule(
                mol,
                highlightAtoms=highlight_atoms,
                highlightAtomColors=highlight_colors,
                highlightAtomRadii=highlight_radii,
            )
            drawer.FinishDrawing()
            svg = drawer.GetDrawingText()

            # Convert SVG to PIL Image via cairosvg or fallback to plain drawing
            try:
                import cairosvg
                png_bytes = cairosvg.svg2png(
                    bytestring=svg.encode(),
                    output_width=size[0],
                    output_height=size[1],
                )
                img = Image.open(io.BytesIO(png_bytes))
                return img
            except ImportError:
                # Fallback: use Draw.MolToImage with highlight atoms (less pretty)
                atom_color_map = {
                    atom_idx: highlight_colors[atom_idx]
                    for atom_idx in highlight_atoms
                }
                img = Draw.MolToImage(
                    mol,
                    size=size,
                    highlightAtoms=highlight_atoms,
                    highlightAtomColors=atom_color_map,
                )
                return img
        except Exception as exc:
            logger.error(f"draw_with_atom_highlights failed: {exc}")
            return MoleculeVisualizer.draw_molecule(smiles, size)

    @staticmethod
    def check_toxic_patterns(smiles: str) -> dict[str, bool]:
        """
        Check presence of known toxic SMARTS substructures.

        Args:
            smiles: Valid SMILES string.

        Returns:
            Dict {pattern_name: True/False}. True = pattern found.
        """
        if not RDKIT_AVAILABLE:
            return {name: False for name in TOXIC_SMARTS}
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {name: False for name in TOXIC_SMARTS}

        results = {}
        for name, smarts in TOXIC_SMARTS.items():
            try:
                pattern = Chem.MolFromSmarts(smarts)
                results[name] = mol.HasSubstructMatch(pattern) if pattern else False
            except Exception:
                results[name] = False
        return results

    @staticmethod
    def lipinski_check(smiles: str) -> dict:
        """
        Compute Lipinski Rule of Five parameters and verdict.

        Rules:
          MW ≤ 500 Da
          LogP ≤ 5
          H-bond donors ≤ 5
          H-bond acceptors ≤ 10

        Args:
            smiles: Valid SMILES string.

        Returns:
            Dict with properties, pass/fail per rule, and overall verdict.
        """
        if not RDKIT_AVAILABLE:
            return {"valid": False, "verdict": "RDKit not available"}
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {"valid": False, "verdict": "Invalid SMILES"}

        mw   = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd  = Descriptors.NumHDonors(mol)
        hba  = Descriptors.NumHAcceptors(mol)

        rules = {
            "MW ≤ 500 Da":           mw <= 500,
            "LogP ≤ 5":              logp <= 5,
            "H-bond donors ≤ 5":     hbd <= 5,
            "H-bond acceptors ≤ 10": hba <= 10,
        }
        violations = sum(1 for v in rules.values() if not v)

        return {
            "valid":      True,
            "mw":         round(mw, 2),
            "logp":       round(logp, 2),
            "hbd":        int(hbd),
            "hba":        int(hba),
            "rules":      rules,
            "violations": violations,
            "verdict":    "Drug-like" if violations == 0 else f"Fails {violations} Lipinski rule(s)",
            "passes":     violations == 0,
        }

    @staticmethod
    def pil_to_base64(img: Image.Image) -> str:
        """
        Convert PIL Image to base64-encoded PNG string for Streamlit st.image().

        Args:
            img: PIL Image object.

        Returns:
            Base64-encoded PNG string.
        """
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    @staticmethod
    def find_similar_compounds(
        query_smiles: str,
        train_smiles: list[str],
        train_y: "pd.DataFrame",
        top_k: int = 5,
    ) -> list[dict]:
        """
        Find the top_k most similar compounds in training data by Tanimoto similarity.

        Uses Morgan fingerprints for similarity. This grounds AI predictions in
        real experimental data.

        Args:
            query_smiles:  SMILES of the molecule to query.
            train_smiles:  List of all training SMILES.
            train_y:       DataFrame of actual assay labels for training compounds.
            top_k:         Number of similar compounds to return.

        Returns:
            List of dicts: [{smiles, similarity, labels, image_b64}, ...]
            Sorted by similarity descending.
        """
        if not RDKIT_AVAILABLE:
            return []

        from rdkit.DataStructs import TanimotoSimilarity

        query_mol = Chem.MolFromSmiles(query_smiles)
        if query_mol is None:
            return []

        try:
            query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, 2048)
        except Exception:
            return []

        similarities = []
        for i, smi in enumerate(train_smiles):
            try:
                mol = Chem.MolFromSmiles(str(smi))
                if mol is None:
                    continue
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
                sim = TanimotoSimilarity(query_fp, fp)
                similarities.append((i, sim))
            except Exception:
                continue

        similarities.sort(key=lambda x: x[1], reverse=True)
        top = similarities[:top_k]

        results = []
        for idx, sim in top:
            smi = train_smiles[idx]
            img = MoleculeVisualizer.draw_molecule(smi, size=(200, 150))
            results.append({
                "smiles":     smi,
                "similarity": round(sim, 3),
                "labels":     train_y.iloc[idx].to_dict() if idx < len(train_y) else {},
                "image_b64":  MoleculeVisualizer.pil_to_base64(img) if img else "",
            })
        return results
