"""
ToxSight Streamlit app entry point.

Run with: streamlit run app/main.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from ml.constants import DEMO_MOLECULES, ASSAY_TARGETS, MODELS_DIR

st.set_page_config(
    page_title="ToxSight",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Global styling */
    .stApp {
        background: linear-gradient(135deg, #0A0F1E 0%, #111827 100%);
    }

    /* Hero title */
    .hero-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00C49A, #00B4D8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
    }

    .hero-subtitle {
        font-size: 1.2rem;
        color: #9CA3AF;
        text-align: center;
        margin-top: 0;
    }

    /* Metric cards */
    .metric-card {
        background: rgba(17, 24, 39, 0.8);
        border: 1px solid rgba(0, 196, 154, 0.2);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        backdrop-filter: blur(10px);
        transition: transform 0.2s, border-color 0.2s;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(0, 196, 154, 0.5);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #00C49A;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #9CA3AF;
        margin-top: 4px;
    }

    /* Sidebar styling */
    .sidebar-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #00C49A;
    }

    /* Feature cards */
    .feature-card {
        background: rgba(17, 24, 39, 0.6);
        border: 1px solid rgba(0, 196, 154, 0.15);
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.5rem;
    }

    .feature-icon {
        font-size: 1.5rem;
        margin-bottom: 0.3rem;
    }

    /* Status badge */
    .status-ready {
        background: rgba(0, 196, 154, 0.15);
        color: #00C49A;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        display: inline-block;
    }

    .status-missing {
        background: rgba(255, 71, 87, 0.15);
        color: #FF4757;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


# ── Load models (cached) ───────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    """Load featurizer and predictor. Returns (featurizer, predictor) or (None, None)."""
    try:
        from ml.features import ToxFeaturizer
        from ml.model import ToxPredictor
        featurizer = ToxFeaturizer().load()
        predictor = ToxPredictor().load()
        if predictor.is_ready():
            return featurizer, predictor
        return None, None
    except FileNotFoundError:
        return None, None
    except Exception:
        return None, None


featurizer, predictor = load_pipeline()

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-title">🧬 ToxSight</p>', unsafe_allow_html=True)
    st.markdown("*AI-powered drug toxicity prediction*")
    st.divider()

    # Model status
    st.markdown("**Model Status**")
    if predictor and predictor.is_ready():
        n_loaded = len(predictor.models)
        st.markdown(f'<span class="status-ready">✓ {n_loaded}/12 models loaded</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-missing">✗ Models not trained yet</span>', unsafe_allow_html=True)
        st.code("python scripts/train.py --data data/raw/tox21.csv", language="bash")

    st.divider()

    # Demo molecules
    st.markdown("**🧪 Quick Demo**")
    for name, info in DEMO_MOLECULES.items():
        if st.button(name, use_container_width=True, key=f"demo_{name}"):
            st.session_state["demo_smiles"] = info["smiles"]
            st.session_state["demo_note"] = info["note"]

    st.divider()
    st.markdown("**📊 Dataset:** Tox21 (~12,000 compounds)")
    st.markdown("**🎯 Assays:** 12 toxicity targets")
    st.markdown("**🤖 Model:** XGBoost ensemble")
    st.markdown("**🔍 Explainability:** SHAP atom-level")

# ── Main page ──────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-title">🧬 ToxSight</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">Predict drug toxicity across <b>12 biological assay targets</b> '
    'from a single SMILES string.<br>Powered by XGBoost + SHAP atom-level attribution.</p>',
    unsafe_allow_html=True,
)

st.markdown("")

if not (predictor and predictor.is_ready()):
    st.warning(
        "⚠ No trained models found. Run the training script first:\n\n"
        "```\npython scripts/train.py --data data/raw/tox21.csv\n```"
    )
else:
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)

    # Try to load actual avg ROC-AUC from evaluation report
    avg_roc = 0.81
    if predictor.eval_report:
        roc_vals = [
            m["roc_auc"]["mean"]
            for m in predictor.eval_report.values()
            if "roc_auc" in m
        ]
        if roc_vals:
            avg_roc = sum(roc_vals) / len(roc_vals)

    with col1:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-value">~12K</div>'
            '<div class="metric-label">Training Compounds</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-value">12</div>'
            '<div class="metric-label">Assay Targets</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{avg_roc:.2f}</div>'
            f'<div class="metric-label">Avg ROC-AUC</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-value">XGBoost</div>'
            '<div class="metric-label">Model Architecture</div>'
            '</div>',
            unsafe_allow_html=True,
        )

st.markdown("")
st.markdown("---")

# ── Feature highlights ─────────────────────────────────────────────────────
st.subheader("✨ Key Features")

feat_col1, feat_col2, feat_col3, feat_col4 = st.columns(4)

with feat_col1:
    st.markdown(
        '<div class="feature-card">'
        '<div class="feature-icon">🔬</div>'
        '<b>Single Predict</b><br>'
        '<span style="color:#9CA3AF;font-size:0.85rem;">Enter a SMILES string and get instant toxicity predictions across all 12 assays.</span>'
        '</div>',
        unsafe_allow_html=True,
    )

with feat_col2:
    st.markdown(
        '<div class="feature-card">'
        '<div class="feature-icon">📋</div>'
        '<b>Batch Predict</b><br>'
        '<span style="color:#9CA3AF;font-size:0.85rem;">Upload a CSV of molecules and download predictions with heatmap visualization.</span>'
        '</div>',
        unsafe_allow_html=True,
    )

with feat_col3:
    st.markdown(
        '<div class="feature-card">'
        '<div class="feature-icon">🧠</div>'
        '<b>SHAP Explain</b><br>'
        '<span style="color:#9CA3AF;font-size:0.85rem;">Atom-level attribution shows exactly which substructures drive toxicity risk.</span>'
        '</div>',
        unsafe_allow_html=True,
    )

with feat_col4:
    st.markdown(
        '<div class="feature-card">'
        '<div class="feature-icon">📊</div>'
        '<b>Explore Data</b><br>'
        '<span style="color:#9CA3AF;font-size:0.85rem;">Explore training data, model metrics, and assay descriptions interactively.</span>'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown("")
st.info("👈 Use the sidebar to load a demo molecule, or navigate to **Predict** to enter your own SMILES.")
