# 🧬 ToxSight — AI-Powered Drug Toxicity Prediction

> **CodeCure Biohackathon — Track A: Drug Toxicity Prediction**

ToxSight predicts drug toxicity across **12 biological assay targets** from the Tox21 dataset using an ensemble of XGBoost classifiers with **SHAP atom-level attribution** for explainability.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.33-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🔬 **Single Predict** | Enter a SMILES string → get toxicity predictions across all 12 assays |
| 📋 **Batch Predict** | Upload a CSV of molecules → download predictions with heatmap |
| 🧠 **SHAP Explain** | Atom-level attribution shows exactly which substructures drive toxicity |
| 📊 **Explore** | Browse model metrics, assay biology, and training data stats |
| 🎯 **Radar Chart** | Visual toxicity fingerprint across all assay targets |
| 💊 **Drug-likeness** | Lipinski Rule of 5 + known toxic substructure detection |

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd toxsight
pip install -r requirements.txt
```

### 2. Download Tox21 Data

Download the [Tox21 dataset](https://www.kaggle.com/datasets/epicskills/tox21-dataset) and place it in `data/raw/tox21.csv`.

### 3. Train Models

```bash
python scripts/train.py --data data/raw/tox21.csv
```

Skip cross-validation for faster training:

```bash
python scripts/train.py --data data/raw/tox21.csv --no-cv
```

### 4. Run the App

```bash
streamlit run app/main.py
```

---

## 🏗️ Architecture

```
SMILES string
    │
    ▼
┌──────────────────────┐
│  ToxFeaturizer       │
│  ├─ Morgan FP (2048) │  ← ECFP4, radius=2
│  └─ Descriptors (10) │  ← MolWt, LogP, TPSA, ...
│     Total: 2058 dims  │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  12× XGBoost Models  │  ← One per Tox21 assay
│  + scale_pos_weight  │  ← Handles class imbalance
│  + early stopping    │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  ToxExplainer (SHAP) │
│  ├─ TreeExplainer    │  ← Feature-level SHAP
│  └─ BitInfo mapping  │  ← Bit → Atom attribution
└──────────────────────┘
```

---

## 📁 Project Structure

```
toxsight/
├── .streamlit/config.toml        ← Dark theme configuration
├── app/
│   ├── main.py                   ← Streamlit entry point
│   └── pages/
│       ├── 1_Predict.py          ← Single molecule prediction
│       ├── 2_Batch.py            ← Batch CSV prediction
│       ├── 3_Explore.py          ← Model metrics & data explorer
│       └── 4_About.py            ← Methodology & references
├── ml/
│   ├── constants.py              ← ALL shared constants
│   ├── features.py               ← Feature engineering (Morgan FP + descriptors)
│   ├── model.py                  ← XGBoost training & inference
│   ├── explainer.py              ← SHAP atom-level attribution
│   ├── visualizer.py             ← Molecule drawing & highlighting
│   └── pipeline.py               ← End-to-end orchestrator
├── data/
│   ├── raw/                      ← Place Tox21 CSV here
│   └── processed/                ← Auto-generated features
├── models/saved/                 ← Auto-generated .pkl files
├── scripts/train.py              ← CLI training script
├── tests/                        ← pytest tests
├── notebooks/                    ← Jupyter EDA & analysis
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🧪 12 Tox21 Assay Targets

| # | Assay | Full Name | Type | Severity |
|---|-------|-----------|------|----------|
| 1 | NR-AR | Androgen Receptor | Nuclear Receptor | 🟠 High |
| 2 | NR-AR-LBD | AR Ligand Binding Domain | Nuclear Receptor | 🟠 High |
| 3 | NR-AhR | Aryl Hydrocarbon Receptor | Nuclear Receptor | 🟠 High |
| 4 | NR-Aromatase | Aromatase (CYP19A1) | Enzyme Inhibition | 🟡 Medium |
| 5 | NR-ER | Estrogen Receptor Alpha | Nuclear Receptor | 🟠 High |
| 6 | NR-ER-LBD | ER Ligand Binding Domain | Nuclear Receptor | 🟠 High |
| 7 | NR-PPAR-gamma | PPAR-gamma | Nuclear Receptor | 🟡 Medium |
| 8 | SR-ARE | Antioxidant Response Element | Oxidative Stress | 🟡 Medium |
| 9 | SR-ATAD5 | ATAD5 Genotoxicity | DNA Damage | 🔴 Critical |
| 10 | SR-HSE | Heat Shock Response | Proteotoxic Stress | 🟡 Medium |
| 11 | SR-MMP | Mitochondrial Membrane Potential | Mitochondrial Toxicity | 🟠 High |
| 12 | SR-p53 | p53 Tumor Suppressor | DNA Damage / Apoptosis | 🔴 Critical |

---

## 🧠 SHAP Atom-Level Explainability

The key insight: Morgan fingerprint bits map back to specific atoms via `AllChem.GetMorganFingerprintAsBitVect(bitInfo=)`. When SHAP identifies `bit_483` as driving toxicity, we trace which atom(s) generated that bit and highlight them:

- 🔴 **Red atoms** = increase toxicity risk (positive SHAP)
- 🟢 **Green atoms** = decrease toxicity risk (negative SHAP)
- ⚪ **White atoms** = minimal contribution

---

## 🧪 Running Tests

```bash
cd toxsight
pytest tests/ -v
```

---

## 📊 Performance Target

- **Goal:** Average ROC-AUC ≥ 0.80 across 12 assays
- **Model:** Independent XGBoost classifiers with `scale_pos_weight` for imbalance
- **Validation:** 5-fold stratified cross-validation with early stopping

---

## 📚 References

1. Huang R, et al. *Tox21Challenge to Build Predictive Models.* Front. Environ. Sci. (2016)
2. Lundberg SM, Lee SI. *A Unified Approach to Interpreting Model Predictions.* NeurIPS (2017)
3. Rogers D, Hahn M. *Extended-Connectivity Fingerprints.* J. Chem. Inf. Model. (2010)
4. Chen T, Guestrin C. *XGBoost: A Scalable Tree Boosting System.* KDD (2016)

---

<p align="center">Built with ❤️ for the <b>CodeCure Biohackathon</b></p>
