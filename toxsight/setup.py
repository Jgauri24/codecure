from setuptools import setup, find_packages

setup(
    name="toxsight",
    version="1.0.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.26",
        "pandas>=2.2",
        "scikit-learn>=1.4",
        "xgboost>=2.0",
        "shap>=0.45",
        "rdkit>=2023.9",
        "streamlit>=1.33",
        "plotly>=5.20",
        "Pillow>=10.3",
        "joblib>=1.4",
        "tqdm>=4.66",
        "loguru>=0.7",
    ],
)
