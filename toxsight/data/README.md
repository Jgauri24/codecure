# Dataset Setup

## Tox21 Dataset

**Source:** https://www.kaggle.com/datasets/epicskills/tox21-dataset

### Download Instructions

1. Go to the Kaggle link above
2. Click "Download" (requires free Kaggle account)
3. Extract the CSV file(s) into `data/raw/`
4. The main file should be named `tox21.csv`

### Expected Format

The CSV should contain:
- A `smiles` column with SMILES strings
- 12 binary assay columns: `NR-AR`, `NR-AR-LBD`, `NR-AhR`, `NR-Aromatase`, `NR-ER`, `NR-ER-LBD`, `NR-PPAR-gamma`, `SR-ARE`, `SR-ATAD5`, `SR-HSE`, `SR-MMP`, `SR-p53`
- ~12,000 compounds total

### After Download

Run training:
```bash
python scripts/train.py --data data/raw/tox21.csv
```
