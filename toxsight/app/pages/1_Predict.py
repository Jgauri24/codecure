"""
Single molecule toxicity prediction page.

Features:
- SMILES input with demo molecule support
- 2D molecule rendering with SHAP atom highlights
- Radar chart of all 12 assay toxicity scores
- Lipinski Rule of 5 check
- Toxic substructure detection
- Per-assay breakdown table
- SHAP waterfall bar chart with plain-English explanation
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from loguru import logger

from ml.constants import (
    ASSAY_TARGETS, ASSAY_META, DEMO_MOLECULES,
    RISK_LOW, RISK_HIGH,
)

st.set_page_config(page_title="Predict — ToxSight", layout="wide", page_icon="🔬")
st.title("🔬 Predict Toxicity")
st.markdown("Enter a SMILES string to predict toxicity across 12 biological assays.")


# ── Load pipeline ─────────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    """Load all ML components: featurizer, predictor, explainer, visualizer."""
    try:
        from ml.features import ToxFeaturizer
        from ml.model import ToxPredictor
        from ml.explainer import ToxExplainer
        from ml.visualizer import MoleculeVisualizer
        feat = ToxFeaturizer().load()
        pred = ToxPredictor().load()
        if not pred.is_ready():
            return None, None, None, None, False
        expl = ToxExplainer(pred)
        vis  = MoleculeVisualizer()
        return feat, pred, expl, vis, True
    except FileNotFoundError:
        return None, None, None, None, False
    except Exception as exc:
        logger.error(f"Failed to load pipeline: {exc}")
        return None, None, None, None, False


featurizer, predictor, explainer, visualizer, ready = load_all()

if not ready:
    st.error(
        "🚫 Models not found. Train first:\n\n"
        "```bash\npython scripts/train.py --data data/raw/tox21.csv\n```"
    )
    st.stop()

# ── SMILES input ──────────────────────────────────────────────────────────
demo_smiles = st.session_state.get("demo_smiles", "")
demo_note   = st.session_state.get("demo_note", "")

left, right = st.columns([4, 6])

with left:
    smiles_input = st.text_area(
        "SMILES string",
        value=demo_smiles,
        height=100,
        placeholder="Enter SMILES... e.g. CC(=O)Oc1ccccc1C(=O)O (aspirin)",
        help="Simplified Molecular Input Line Entry System notation",
    )
    if demo_note:
        st.caption(f"ℹ️ {demo_note}")

    predict_btn = st.button(
        "🔮 Predict Toxicity",
        type="primary",
        use_container_width=True,
    )

# ── Show plain molecule before prediction ─────────────────────────────────
with right:
    if smiles_input:
        plain_img = visualizer.draw_molecule(smiles_input, size=(400, 300))
        if plain_img:
            st.image(plain_img, caption="2D Molecular Structure", use_container_width=True)
        else:
            st.error("❌ Invalid SMILES — cannot draw molecule. Check your input.")

# ── Run prediction ─────────────────────────────────────────────────────────
if predict_btn and smiles_input:
    with st.spinner("Featurizing molecule..."):
        X = featurizer.transform_single(smiles_input)

    if X is None:
        st.error("❌ Invalid SMILES string. Cannot featurize.")
        st.stop()

    with st.spinner("Running 12 assay predictions..."):
        probs = predictor.predict_proba_single(X)

    if not probs:
        st.error("❌ Prediction failed for all assays.")
        st.stop()

    # Find highest-risk assay for SHAP
    top_assay = max(probs, key=lambda a: probs[a])

    with st.spinner("Computing SHAP explanations..."):
        explanation = explainer.explain(smiles_input, top_assay, X)

    # ── Left column: Lipinski + toxic patterns ────────────────────────────
    with left:
        st.divider()

        # Lipinski
        lip = visualizer.lipinski_check(smiles_input)
        st.markdown("**💊 Drug-likeness (Lipinski Rule of 5)**")
        for rule, passed in lip.get("rules", {}).items():
            icon = "✅" if passed else "❌"
            st.markdown(f"{icon} {rule}")
        verdict_color = "green" if lip.get("passes") else "orange"
        st.markdown(f"**Verdict:** :{verdict_color}[{lip.get('verdict', 'N/A')}]")

        st.divider()

        # Toxic SMARTS patterns
        patterns = visualizer.check_toxic_patterns(smiles_input)
        found = [name for name, hit in patterns.items() if hit]
        st.markdown("**⚠️ Known Toxic Substructures**")
        if found:
            for name in found:
                st.warning(f"⚠ {name} detected")
        else:
            st.success("✓ No known toxic substructures found")

        st.divider()

        # Overall verdict card
        n_flagged = sum(1 for p in probs.values() if p > RISK_HIGH)
        max_prob   = max(probs.values()) if probs else 0.0
        max_assay  = max(probs, key=lambda a: probs[a]) if probs else ""
        max_meta   = ASSAY_META.get(max_assay, {})

        if n_flagged == 0 and max_prob < RISK_LOW:
            verdict_emoji, verdict_text = "🟢", "LOW RISK"
        elif n_flagged > 0 or max_prob > RISK_HIGH:
            verdict_emoji, verdict_text = "🔴", "HIGH RISK"
        else:
            verdict_emoji, verdict_text = "🟡", "MODERATE RISK"

        st.markdown(f"### {verdict_emoji} Overall Verdict: **{verdict_text}**")
        st.markdown(f"- {n_flagged}/12 assays flagged at >{int(RISK_HIGH*100)}%")
        st.markdown(
            f"- Highest risk: **{max_meta.get('full_name', max_assay)}** "
            f"at {max_prob*100:.1f}%"
        )
        if max_prob > RISK_HIGH:
            st.markdown(f"- ⚠ {max_meta.get('meaning', '')}")

    # ── Right column: highlighted molecule + radar chart ──────────────────
    with right:
        if explanation and explanation.get("atom_weights"):
            highlighted_img = visualizer.draw_with_atom_highlights(
                smiles_input, explanation["atom_weights"], size=(500, 380)
            )
            if highlighted_img:
                st.image(
                    highlighted_img,
                    caption=(
                        "Atoms colored by toxicity contribution — "
                        "🔴 red = increases risk | 🟢 green = decreases risk"
                    ),
                    use_container_width=True,
                )

        # Radar chart
        assay_names = [
            ASSAY_META.get(a, {}).get("full_name", a)
            for a in ASSAY_TARGETS
        ]
        assay_probs = [probs.get(a, 0.0) for a in ASSAY_TARGETS]
        max_p = max(assay_probs, default=0.0)

        fill_color = (
            "rgba(255,71,87,0.3)"  if max_p > RISK_HIGH else
            "rgba(255,165,2,0.3)"  if max_p > RISK_LOW  else
            "rgba(0,196,154,0.3)"
        )
        line_color = (
            "#FF4757" if max_p > RISK_HIGH else
            "#FFA502" if max_p > RISK_LOW  else
            "#00C49A"
        )

        fig = go.Figure(go.Scatterpolar(
            r=assay_probs + [assay_probs[0]],
            theta=assay_names + [assay_names[0]],
            fill="toself",
            fillcolor=fill_color,
            line=dict(color=line_color, width=2),
            hovertemplate="%{theta}<br>Risk: %{r:.1%}<extra></extra>",
        ))
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    tickformat=".0%",
                    gridcolor="rgba(255,255,255,0.1)",
                ),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                bgcolor="rgba(0,0,0,0)",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E8EDF5"),
            margin=dict(l=60, r=60, t=40, b=40),
            height=420,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Full-width: per-assay table ───────────────────────────────────────
    st.divider()
    st.subheader("📊 Per-Assay Breakdown")

    rows = []
    for assay in ASSAY_TARGETS:
        p    = probs.get(assay, 0.0)
        meta = ASSAY_META.get(assay, {})
        if p < RISK_LOW:
            level = "🟢 Low"
        elif p < RISK_HIGH:
            level = "🟡 Moderate"
        else:
            level = "🔴 High"

        rows.append({
            "Assay":              assay,
            "Target":             meta.get("full_name", assay),
            "Type":               meta.get("type", ""),
            "Risk Score":         f"{p*100:.1f}%",
            "Level":              level,
            "Biological Meaning": meta.get("meaning", ""),
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True,
    )

    # ── Full-width: SHAP explanation ──────────────────────────────────────
    st.divider()
    st.subheader(
        f"🔍 Why did the model flag this molecule? (Top assay: {top_assay})"
    )

    if explanation:
        top_features = explanation.get("top_features", [])
        if top_features:
            names  = [f[0] for f in top_features[:15]]
            values = [f[1] for f in top_features[:15]]
            colors = ["#FF4757" if v > 0 else "#00C49A" for v in values]

            shap_fig = go.Figure(go.Bar(
                x=values,
                y=names,
                orientation="h",
                marker_color=colors,
                hovertemplate="%{y}: %{x:.4f}<extra></extra>",
            ))
            shap_fig.update_layout(
                xaxis_title="SHAP value (contribution to toxicity risk)",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EDF5"),
                height=500,
                yaxis=dict(autorange="reversed"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
            )
            st.plotly_chart(shap_fig, use_container_width=True)

            # Auto-generated plain English explanation
            top_name, top_val = top_features[0]
            direction = "increases" if top_val > 0 else "decreases"
            p_str = f"{explanation['predicted_prob']*100:.1f}%"
            assay_full = ASSAY_META.get(top_assay, {}).get("full_name", top_assay)
            st.info(
                f"ToxSight predicts a **{p_str}** probability of "
                f"**{assay_full}** toxicity for this compound. "
                f"The strongest contributing factor is **{top_name}** "
                f"(SHAP = {top_val:+.3f}), which **{direction}** the toxicity risk. "
                f"The baseline probability for any random compound in the training "
                f"set was {explanation['base_value']*100:.1f}%."
            )
    else:
        st.warning("⚠ SHAP explanation could not be computed for this molecule.")
