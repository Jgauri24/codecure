"""
About page: project information, methodology, team, and references.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st

st.set_page_config(page_title="About — ToxSight", layout="wide", page_icon="ℹ️")
st.title("ℹ️ About ToxSight")

# ── Custom CSS for About page ─────────────────────────────────────────────
st.markdown("""
<style>
    .about-card {
        background: rgba(17, 24, 39, 0.6);
        border: 1px solid rgba(0, 196, 154, 0.15);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    .tech-badge {
        display: inline-block;
        background: rgba(0, 196, 154, 0.15);
        color: #00C49A;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)

# ── Overview ───────────────────────────────────────────────────────────────
st.markdown("""
## 🎯 Mission

**ToxSight** is an AI-powered drug toxicity prediction platform built for the
**CodeCure Biohackathon (Track A)**. It predicts toxicity across 12 biological
assay targets from the Tox21 dataset using XGBoost ensemble models with
SHAP-based atom-level explainability.
""")

st.divider()

# ── Methodology ────────────────────────────────────────────────────────────
st.subheader("🔬 Methodology")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    ### Feature Engineering

    Each molecule is represented as a **2058-dimensional feature vector**:

    - **Morgan Fingerprints (2048 bits):** ECFP4 circular fingerprints
      (radius=2) capture molecular substructure patterns. Each bit indicates
      the presence/absence of a specific circular neighborhood.

    - **RDKit Physicochemical Descriptors (10):** MolWt, LogP, H-bond donors/acceptors,
      rotatable bonds, aromatic rings, heteroatom count, TPSA, FractionCSP3, ring count.
      These are standardized via z-score scaling.
    """)

with col2:
    st.markdown("""
    ### Model Architecture

    **12 independent XGBoost binary classifiers** — one per assay:

    - **Why not multi-output?** Each assay has different class imbalance ratios
      (some are 5% positive, others are 30%). Independent models allow per-assay
      hyperparameter tuning and `scale_pos_weight` adjustment.

    - **Training:** 5-fold stratified cross-validation with early stopping.
      10% holdout for early stopping within each fold.

    - **Evaluation:** ROC-AUC, PR-AUC, F1, and Recall per assay.
    """)

st.divider()

# ── Explainability ─────────────────────────────────────────────────────────
st.subheader("🧠 Explainability: SHAP Atom-Level Attribution")

st.markdown("""
The key innovation in ToxSight is **atom-level toxicity attribution**:

1. **SHAP TreeExplainer** computes feature-level contributions for each of the
   2058 features.

2. **Morgan Bit → Atom Mapping:** Each active Morgan fingerprint bit maps back
   to specific atoms via `AllChem.GetMorganFingerprintAsBitVect(bitInfo=)`.
   When SHAP says `bit_483` drives toxicity, we find which atom(s) generated
   that bit and highlight them.

3. **Visualization:** Atoms are colored on a red→white→green gradient:
   - 🔴 **Red** = increases toxicity risk (positive SHAP)
   - 🟢 **Green** = decreases toxicity risk (negative SHAP)
   - ⚪ **White** = minimal contribution

This makes predictions **biologically interpretable** — a medicinal chemist can
see *exactly which substructure* the model considers toxic.
""")

st.divider()

# ── Dataset ────────────────────────────────────────────────────────────────
st.subheader("📊 Dataset: Tox21")

st.markdown("""
The **Tox21** dataset contains ~12,000 compounds tested across 12 toxicity assays
as part of the "Toxicology in the 21st Century" initiative by the
NIH, EPA, and FDA.

| Category | Assays | What they measure |
|----------|--------|-------------------|
| **Nuclear Receptors** | NR-AR, NR-AR-LBD, NR-AhR, NR-Aromatase, NR-ER, NR-ER-LBD, NR-PPAR-gamma | Endocrine disruption, hormone receptor binding |
| **Stress Response** | SR-ARE, SR-ATAD5, SR-HSE, SR-MMP, SR-p53 | Oxidative stress, DNA damage, mitochondrial toxicity, protein stress |

**Key challenge:** Labels are sparse (many NaN values) and severely imbalanced
(typically 5-15% positive per assay).
""")

st.divider()

# ── Tech Stack ─────────────────────────────────────────────────────────────
st.subheader("⚙️ Technology Stack")

techs = [
    "Python 3.10+", "XGBoost", "SHAP", "RDKit",
    "Streamlit", "Plotly", "scikit-learn", "Pandas",
    "NumPy", "Pillow", "Loguru",
]

tech_html = " ".join(f'<span class="tech-badge">{t}</span>' for t in techs)
st.markdown(f'<div style="margin: 1rem 0;">{tech_html}</div>', unsafe_allow_html=True)

st.divider()

# ── How to Use ─────────────────────────────────────────────────────────────
st.subheader("📖 How to Use")

st.markdown("""
### 1. Setup
```bash
pip install -r requirements.txt
```

### 2. Train Models
Place your `tox21.csv` in `data/raw/`, then:
```bash
python scripts/train.py --data data/raw/tox21.csv
```

### 3. Run the App
```bash
streamlit run app/main.py
```

### 4. Predict
- **Single:** Enter a SMILES string on the Predict page
- **Batch:** Upload a CSV on the Batch page
- **Explore:** Browse model metrics and assay descriptions
""")

st.divider()

# ── References ─────────────────────────────────────────────────────────────
st.subheader("📚 References")

st.markdown("""
1. **Tox21 Challenge:** Huang R, et al. *Tox21Challenge to Build Predictive
   Models of Nuclear Receptor and Stress Response Pathways.* Front. Environ. Sci. (2016).

2. **SHAP:** Lundberg SM, Lee SI. *A Unified Approach to Interpreting Model
   Predictions.* NeurIPS (2017).

3. **Morgan Fingerprints:** Rogers D, Hahn M. *Extended-Connectivity Fingerprints.*
   J. Chem. Inf. Model. (2010).

4. **XGBoost:** Chen T, Guestrin C. *XGBoost: A Scalable Tree Boosting System.*
   KDD (2016).

5. **RDKit:** Open-source cheminformatics toolkit. https://www.rdkit.org/
""")

st.divider()

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; color: #6B7280; font-size: 0.85rem; padding: 2rem 0;">
    <p>Built with ❤️ for the <b>CodeCure Biohackathon</b> — Track A: Drug Toxicity Prediction</p>
    <p>ToxSight v1.0.0 | Powered by XGBoost + SHAP + RDKit</p>
</div>
""", unsafe_allow_html=True)
