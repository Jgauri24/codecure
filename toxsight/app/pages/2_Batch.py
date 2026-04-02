"""
Batch prediction page: upload CSV with 'smiles' column, get predictions for all rows.

Features:
- CSV upload with auto-detection of SMILES column
- Progress bar during batch processing
- Toxicity heatmap visualization
- Flagged molecules summary per assay
- Downloadable results CSV
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import io
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from loguru import logger

from ml.constants import ASSAY_TARGETS, ASSAY_META, RISK_HIGH, RISK_LOW

st.set_page_config(page_title="Batch — ToxSight", layout="wide", page_icon="📋")
st.title("📋 Batch Prediction")
st.markdown(
    "Upload a CSV with a `smiles` column. "
    "Get toxicity predictions for all molecules at once."
)


@st.cache_resource
def load_pipeline():
    """Load featurizer and predictor for batch processing."""
    try:
        from ml.features import ToxFeaturizer
        from ml.model import ToxPredictor
        feat = ToxFeaturizer().load()
        pred = ToxPredictor().load()
        if not pred.is_ready():
            return None, None, False
        return feat, pred, True
    except FileNotFoundError:
        return None, None, False
    except Exception as exc:
        logger.error(f"Pipeline load failed: {exc}")
        return None, None, False


featurizer, predictor, ready = load_pipeline()

if not ready:
    st.error(
        "🚫 Models not found. Train first:\n\n"
        "```bash\npython scripts/train.py --data data/raw/tox21.csv\n```"
    )
    st.stop()

# ── File upload ───────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload CSV",
    type=["csv"],
    help="CSV must contain a 'smiles' column (case-insensitive).",
)

if uploaded:
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"❌ Failed to parse CSV: {exc}")
        st.stop()

    st.write(f"✓ Loaded **{len(df)}** rows. Columns: `{', '.join(df.columns)}`")

    # Auto-detect SMILES column
    smiles_col = None
    for candidate in ["smiles", "SMILES", "Smiles", "canonical_smiles", "mol"]:
        if candidate in df.columns:
            smiles_col = candidate
            break

    if smiles_col is None:
        st.error(f"❌ No 'smiles' column found. Available: {list(df.columns)}")
        st.stop()

    st.info(f"Using SMILES column: **{smiles_col}**")

    if st.button("🚀 Run Batch Prediction", type="primary", use_container_width=True):
        smiles_list = df[smiles_col].tolist()
        results = []
        errors  = []

        progress = st.progress(0, text="Processing molecules...")
        for i, smi in enumerate(smiles_list):
            try:
                X = featurizer.transform_single(str(smi))
                if X is not None:
                    probs = predictor.predict_proba_single(X)
                    results.append({"smiles": smi, **probs})
                else:
                    errors.append({"index": i, "smiles": smi, "error": "Invalid SMILES"})
            except Exception as exc:
                errors.append({"index": i, "smiles": smi, "error": str(exc)})
            progress.progress(
                (i + 1) / len(smiles_list),
                text=f"Processing {i+1}/{len(smiles_list)}...",
            )

        progress.empty()

        if not results:
            st.error("❌ No valid predictions generated.")
            st.stop()

        results_df = pd.DataFrame(results)
        st.success(
            f"✓ Predicted **{len(results)}** molecules. "
            f"**{len(errors)}** invalid/skipped."
        )

        if errors:
            with st.expander(f"⚠ {len(errors)} failed molecules"):
                st.dataframe(pd.DataFrame(errors), hide_index=True)

        # ── Toxicity heatmap ──────────────────────────────────────────────
        st.subheader("🗺️ Toxicity Heatmap")

        avail_assays = [a for a in ASSAY_TARGETS if a in results_df.columns]
        if avail_assays:
            heat_data = results_df[avail_assays].values
            labels_y = [
                (s[:25] + "..." if len(str(s)) > 25 else str(s))
                for s in results_df["smiles"]
            ]

            fig = go.Figure(go.Heatmap(
                z=heat_data,
                x=[ASSAY_META.get(a, {}).get("full_name", a) for a in avail_assays],
                y=labels_y,
                colorscale=[
                    [0, "#00C49A"],
                    [0.3, "#2DD4BF"],
                    [0.5, "#FFA502"],
                    [0.7, "#FF6B6B"],
                    [1, "#FF4757"],
                ],
                hovertemplate=(
                    "Molecule: %{y}<br>"
                    "Assay: %{x}<br>"
                    "Risk: %{z:.1%}<extra></extra>"
                ),
                colorbar=dict(
                    title="Risk",
                    tickformat=".0%",
                ),
            ))
            fig.update_layout(
                height=max(400, len(results) * 28),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EDF5"),
                xaxis=dict(side="top"),
                margin=dict(l=10, r=10, t=80, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Summary statistics ────────────────────────────────────────────
        st.subheader("📊 Flagged Molecules per Assay")
        flagged_data = {}
        for a in avail_assays:
            n_flagged = int((results_df[a] > RISK_HIGH).sum())
            n_moderate = int(
                ((results_df[a] > RISK_LOW) & (results_df[a] <= RISK_HIGH)).sum()
            )
            flagged_data[ASSAY_META.get(a, {}).get("full_name", a)] = {
                "High Risk (>60%)": n_flagged,
                "Moderate (30-60%)": n_moderate,
            }

        flagged_df = pd.DataFrame(flagged_data).T
        st.bar_chart(flagged_df)

        # ── Risk distribution summary ─────────────────────────────────────
        st.subheader("📈 Risk Distribution Summary")
        summary_cols = st.columns(3)
        total = len(results_df)
        with summary_cols[0]:
            n_safe = int(
                (results_df[avail_assays].max(axis=1) < RISK_LOW).sum()
            )
            st.metric("🟢 Safe molecules", f"{n_safe}/{total}")
        with summary_cols[1]:
            n_moderate = int(
                (
                    (results_df[avail_assays].max(axis=1) >= RISK_LOW)
                    & (results_df[avail_assays].max(axis=1) < RISK_HIGH)
                ).sum()
            )
            st.metric("🟡 Moderate risk", f"{n_moderate}/{total}")
        with summary_cols[2]:
            n_high = int(
                (results_df[avail_assays].max(axis=1) >= RISK_HIGH).sum()
            )
            st.metric("🔴 High risk", f"{n_high}/{total}")

        # ── Download ──────────────────────────────────────────────────────
        st.divider()
        csv_bytes = results_df.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download Results CSV",
            csv_bytes,
            "toxsight_batch_results.csv",
            "text/csv",
            use_container_width=True,
        )
