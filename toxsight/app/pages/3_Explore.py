"""
Explore page: browse model performance, training data statistics,
assay descriptions, and demo molecules.
"""

import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from loguru import logger

from ml.constants import (
    ASSAY_TARGETS, ASSAY_META, DEMO_MOLECULES,
    MODELS_DIR, DATA_PROCESSED,
)

st.set_page_config(page_title="Explore — ToxSight", layout="wide", page_icon="📊")
st.title("📊 Explore")
st.markdown("Dive into model performance, assay biology, and training data statistics.")

# ── Tab layout ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Model Performance",
    "🧬 Assay Encyclopedia",
    "📊 Training Data",
    "🧪 Demo Molecules",
])

# ── Tab 1: Model Performance ──────────────────────────────────────────────
with tab1:
    report_path = MODELS_DIR / "evaluation_report.json"
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)

        st.subheader("Cross-Validation Results")

        # Performance summary table
        perf_rows = []
        roc_values = []
        for assay in ASSAY_TARGETS:
            if assay in report and "roc_auc" in report[assay]:
                m = report[assay]
                roc = m["roc_auc"]["mean"]
                roc_values.append(roc)
                perf_rows.append({
                    "Assay": assay,
                    "Full Name": ASSAY_META.get(assay, {}).get("full_name", assay),
                    "ROC-AUC": f"{roc:.3f} ± {m['roc_auc']['std']:.3f}",
                    "PR-AUC": f"{m['pr_auc']['mean']:.3f} ± {m['pr_auc']['std']:.3f}",
                    "F1": f"{m['f1']['mean']:.3f} ± {m['f1']['std']:.3f}",
                    "Recall": f"{m['recall']['mean']:.3f} ± {m['recall']['std']:.3f}",
                    "Status": "✅" if roc >= 0.80 else ("⚠️" if roc >= 0.70 else "❌"),
                })

        if perf_rows:
            st.dataframe(pd.DataFrame(perf_rows), hide_index=True, use_container_width=True)

            # Average metric
            avg_roc = sum(roc_values) / len(roc_values)
            target_met = avg_roc >= 0.80
            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    "Average ROC-AUC",
                    f"{avg_roc:.3f}",
                    delta="Target Met ✓" if target_met else "Below Target ✗",
                    delta_color="normal" if target_met else "inverse",
                )
            with col2:
                n_passing = sum(1 for r in roc_values if r >= 0.80)
                st.metric(
                    "Assays ≥ 0.80",
                    f"{n_passing}/{len(roc_values)}",
                )

            # Bar chart of ROC-AUCs
            st.subheader("ROC-AUC by Assay")
            assay_labels = [
                ASSAY_META.get(a, {}).get("full_name", a)
                for a in ASSAY_TARGETS
                if a in report and "roc_auc" in report[a]
            ]
            roc_vals = [
                report[a]["roc_auc"]["mean"]
                for a in ASSAY_TARGETS
                if a in report and "roc_auc" in report[a]
            ]
            roc_stds = [
                report[a]["roc_auc"]["std"]
                for a in ASSAY_TARGETS
                if a in report and "roc_auc" in report[a]
            ]
            colors = [
                "#00C49A" if v >= 0.80 else ("#FFA502" if v >= 0.70 else "#FF4757")
                for v in roc_vals
            ]

            fig = go.Figure(go.Bar(
                x=assay_labels,
                y=roc_vals,
                marker_color=colors,
                error_y=dict(type="data", array=roc_stds, visible=True),
                hovertemplate="%{x}<br>ROC-AUC: %{y:.3f}<extra></extra>",
            ))
            fig.add_hline(
                y=0.80, line_dash="dash", line_color="#FFA502",
                annotation_text="Target (0.80)",
            )
            fig.update_layout(
                yaxis_title="ROC-AUC",
                yaxis_range=[0, 1],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EDF5"),
                xaxis=dict(tickangle=45, gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                height=500,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No performance data in evaluation report.")
    else:
        st.warning(
            "⚠ No evaluation report found. Train models first:\n\n"
            "```bash\npython scripts/train.py --data data/raw/tox21.csv\n```"
        )

# ── Tab 2: Assay Encyclopedia ─────────────────────────────────────────────
with tab2:
    st.subheader("🧬 Tox21 Assay Encyclopedia")
    st.markdown(
        "Each assay measures a different toxicity mechanism. "
        "Understanding these helps interpret ToxSight predictions."
    )

    for assay in ASSAY_TARGETS:
        meta = ASSAY_META.get(assay, {})
        severity = meta.get("severity", "medium")
        sev_emoji = {
            "critical": "🔴",
            "high": "🟠",
            "medium": "🟡",
        }.get(severity, "⚪")

        with st.expander(f"{sev_emoji} **{assay}** — {meta.get('full_name', '')}"):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**Type:** {meta.get('type', 'N/A')}")
                st.markdown(f"**Biological Meaning:**")
                st.markdown(meta.get("meaning", "N/A"))
                st.markdown(f"**Example Toxic Compounds:** {meta.get('example_toxic', 'N/A')}")
            with col2:
                st.markdown(f"**Severity:** {severity.upper()}")
                st.markdown(f"**Assay ID:** `{assay}`")

# ── Tab 3: Training Data Stats ────────────────────────────────────────────
with tab3:
    st.subheader("📊 Training Data Statistics")

    y_path = DATA_PROCESSED / "y_train.csv"
    if y_path.exists():
        y_df = pd.read_csv(y_path)
        st.write(f"**Total samples:** {len(y_df)}")

        # Class distribution per assay
        st.markdown("### Class Distribution per Assay")
        dist_rows = []
        for assay in ASSAY_TARGETS:
            if assay in y_df.columns:
                total = y_df[assay].notna().sum()
                positives = int(y_df[assay].sum())
                negatives = total - positives
                ratio = positives / total * 100 if total > 0 else 0
                dist_rows.append({
                    "Assay": assay,
                    "Full Name": ASSAY_META.get(assay, {}).get("full_name", assay),
                    "Total": total,
                    "Positive": positives,
                    "Negative": negatives,
                    "% Positive": f"{ratio:.1f}%",
                    "Imbalance Ratio": f"1:{negatives//max(positives,1)}",
                })

        if dist_rows:
            st.dataframe(pd.DataFrame(dist_rows), hide_index=True, use_container_width=True)

            # Stacked bar chart
            pos_vals = [r["Positive"] for r in dist_rows]
            neg_vals = [r["Negative"] for r in dist_rows]
            labels = [r["Assay"] for r in dist_rows]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="Positive", x=labels, y=pos_vals,
                marker_color="#FF4757",
            ))
            fig.add_trace(go.Bar(
                name="Negative", x=labels, y=neg_vals,
                marker_color="#00C49A",
            ))
            fig.update_layout(
                barmode="stack",
                yaxis_title="Number of Samples",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EDF5"),
                xaxis=dict(tickangle=45, gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                height=450,
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1,
                ),
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(
            "⚠ No processed training data found. Train models first:\n\n"
            "```bash\npython scripts/train.py --data data/raw/tox21.csv\n```"
        )

# ── Tab 4: Demo Molecules ────────────────────────────────────────────────
with tab4:
    st.subheader("🧪 Demo Molecules")
    st.markdown("Click a molecule to load it in the Predict page.")

    for name, info in DEMO_MOLECULES.items():
        with st.expander(f"**{name}**"):
            col1, col2 = st.columns([1, 2])
            with col1:
                try:
                    from ml.visualizer import MoleculeVisualizer
                    img = MoleculeVisualizer.draw_molecule(info["smiles"], size=(250, 200))
                    if img:
                        st.image(img, use_container_width=True)
                except Exception:
                    st.write("*(Molecule image not available)*")
            with col2:
                st.markdown(f"**SMILES:** `{info['smiles']}`")
                st.markdown(f"**MW:** {info.get('mw', 'N/A')} Da")
                st.markdown(f"**Note:** {info.get('note', '')}")
                if st.button(f"Load in Predict →", key=f"load_{name}"):
                    st.session_state["demo_smiles"] = info["smiles"]
                    st.session_state["demo_note"] = info["note"]
                    st.success(f"✓ Loaded! Go to the **Predict** page.")
