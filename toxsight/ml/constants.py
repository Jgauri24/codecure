"""
Central constants for ToxSight. Import from here — never hardcode in other files.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

# ── Feature dimensions ─────────────────────────────────────────────────────
MORGAN_RADIUS = 2
MORGAN_BITS = 2048
DESCRIPTOR_NAMES = [
    "MolWt", "MolLogP", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "NumAromaticRings", "NumHeteroatoms",
    "TPSA", "FractionCSP3", "RingCount",
]
N_DESCRIPTORS = len(DESCRIPTOR_NAMES)                 # 10
FEATURE_DIM = MORGAN_BITS + N_DESCRIPTORS             # 2058

FEATURE_NAMES = (
    [f"Morgan_bit_{i}" for i in range(MORGAN_BITS)] + DESCRIPTOR_NAMES
)

# ── Assay targets ──────────────────────────────────────────────────────────
ASSAY_TARGETS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

# ── Assay biology reference ────────────────────────────────────────────────
ASSAY_META = {
    "NR-AR": {
        "full_name": "Androgen Receptor",
        "type": "Nuclear Receptor",
        "meaning": "Disrupts testosterone signaling. Linked to endocrine disruption and hormone-sensitive cancers.",
        "example_toxic": "DDT, certain pesticides",
        "severity": "high",
    },
    "NR-AR-LBD": {
        "full_name": "Androgen Receptor Ligand Binding Domain",
        "type": "Nuclear Receptor",
        "meaning": "Directly occupies the testosterone receptor pocket. Indicates anti-androgen or androgen-mimicking activity.",
        "example_toxic": "Flutamide",
        "severity": "high",
    },
    "NR-AhR": {
        "full_name": "Aryl Hydrocarbon Receptor",
        "type": "Nuclear Receptor",
        "meaning": "Activates carcinogenesis and immune suppression pathways. Dioxins act through this receptor.",
        "example_toxic": "Dioxins, PCBs, benzo[a]pyrene",
        "severity": "high",
    },
    "NR-Aromatase": {
        "full_name": "Aromatase (CYP19A1)",
        "type": "Enzyme Inhibition",
        "meaning": "Blocks conversion of androgens to estrogens. Disrupts reproductive hormones and fertility.",
        "example_toxic": "Prochloraz (fungicide)",
        "severity": "medium",
    },
    "NR-ER": {
        "full_name": "Estrogen Receptor Alpha",
        "type": "Nuclear Receptor",
        "meaning": "Mimics or blocks estrogen. Linked to breast cancer risk and fetal developmental disruption.",
        "example_toxic": "Bisphenol A (BPA), DES",
        "severity": "high",
    },
    "NR-ER-LBD": {
        "full_name": "Estrogen Receptor Ligand Binding Domain",
        "type": "Nuclear Receptor",
        "meaning": "Directly binds the estrogen receptor pocket. High-specificity indicator of estrogenic disruption.",
        "example_toxic": "Genistein (high dose)",
        "severity": "high",
    },
    "NR-PPAR-gamma": {
        "full_name": "PPAR-gamma (Peroxisome Proliferator Receptor)",
        "type": "Nuclear Receptor",
        "meaning": "Affects fat cell differentiation and insulin sensitivity. Linked to metabolic disorders.",
        "example_toxic": "Tributyltin, certain plasticizers",
        "severity": "medium",
    },
    "SR-ARE": {
        "full_name": "Antioxidant Response Element",
        "type": "Oxidative Stress",
        "meaning": "Indicates cellular oxidative stress. Compounds triggering this generate reactive oxygen species causing cell damage.",
        "example_toxic": "Cadmium, tert-butyl hydroperoxide",
        "severity": "medium",
    },
    "SR-ATAD5": {
        "full_name": "ATAD5 Genotoxicity",
        "type": "DNA Damage",
        "meaning": "CRITICAL: Directly damages DNA. Genotoxic compounds are potential mutagens and carcinogens. Most serious flag.",
        "example_toxic": "Cisplatin, aflatoxin B1",
        "severity": "critical",
    },
    "SR-HSE": {
        "full_name": "Heat Shock Factor Response Element",
        "type": "Proteotoxic Stress",
        "meaning": "Triggers protein misfolding stress response. Indicates proteotoxicity and potential neurotoxicity.",
        "example_toxic": "Arsenic, cadmium, certain solvents",
        "severity": "medium",
    },
    "SR-MMP": {
        "full_name": "Mitochondrial Membrane Potential",
        "type": "Mitochondrial Toxicity",
        "meaning": "Collapses the mitochondrial energy gradient. Causes ATP depletion and cell death — dangerous for cardiac and hepatic cells.",
        "example_toxic": "Rotenone, carbonyl cyanide uncouplers",
        "severity": "high",
    },
    "SR-p53": {
        "full_name": "p53 Tumor Suppressor Pathway",
        "type": "DNA Damage / Apoptosis",
        "meaning": "Activates the main tumor suppressor. Indicates DNA damage severe enough to trigger programmed cell death.",
        "example_toxic": "Doxorubicin, cisplatin",
        "severity": "critical",
    },
}

# ── Known toxic SMARTS patterns ────────────────────────────────────────────
TOXIC_SMARTS = {
    "Nitro group":        "[N+](=O)[O-]",
    "Aldehyde":           "[CH]=O",
    "Michael acceptor":   "C=CC=O",
    "Epoxide":            "C1OC1",
    "Aniline":            "Nc1ccccc1",
    "Acyl halide":        "C(=O)[F,Cl,Br,I]",
    "Quinone":            "O=C1C=CC(=O)C=C1",
    "Hydrazine":          "NN",
    "Azo compound":       "N=N",
    "Alkyl halide":       "[CX4][F,Cl,Br,I]",
    "Peroxide":           "OO",
    "Isocyanate":         "N=C=O",
}

# ── Demo molecules for quick testing ──────────────────────────────────────
DEMO_MOLECULES = {
    "Aspirin (Safe)": {
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "note": "Low toxicity across most assays — good negative control",
        "mw": 180.16,
    },
    "Tamoxifen (Moderate)": {
        "smiles": "CCC(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1",
        "note": "Moderate NR-ER activity — used in breast cancer treatment",
        "mw": 371.51,
    },
    "Aflatoxin B1 (Highly Toxic)": {
        "smiles": "O=c1oc2c(OC)cc3c(c2c2c1[C@@H]1C=C[C@@H](O1)O2)OCO3",
        "note": "High SR-ATAD5 and SR-p53 — potent genotoxic carcinogen",
        "mw": 312.27,
    },
    "Caffeine (Safe)": {
        "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "note": "Very low toxicity — all assays should be green",
        "mw": 194.19,
    },
    "Bisphenol A (Endocrine Disruptor)": {
        "smiles": "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
        "note": "High NR-ER — known estrogen receptor agonist",
        "mw": 228.29,
    },
}

# ── Model hyperparameters ──────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "use_label_encoder": False,
    "eval_metric": "auc",
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": 0,
}
XGB_EARLY_STOPPING = 20
CV_FOLDS = 5
EVAL_SPLIT = 0.1                      # fraction held out for early stopping

# ── Risk thresholds ────────────────────────────────────────────────────────
RISK_LOW = 0.30
RISK_HIGH = 0.60
SIMILARITY_TOP_K = 5
