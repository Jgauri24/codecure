"""
ToxPredictor: trains and serves 12 XGBoost binary classifiers (one per assay).

Design choice: one model per assay (not multi-output) because each assay has a
different class imbalance ratio and different optimal hyperparameters.

Usage:
    predictor = ToxPredictor()
    predictor.train(X_train, y_train_df)    # y_train_df has 12 assay columns
    predictor.save()

    predictor = ToxPredictor().load()
    probs = predictor.predict_proba_single(X_single)   # dict of {assay: prob}
    df    = predictor.predict_proba_batch(X_batch)      # DataFrame (n, 12)
"""

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Optional
from loguru import logger

from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, recall_score, precision_score,
)

from ml.constants import (
    ASSAY_TARGETS, MODELS_DIR, XGB_PARAMS,
    XGB_EARLY_STOPPING, CV_FOLDS, EVAL_SPLIT,
)


class ToxPredictor:
    """
    Ensemble of 12 XGBoost binary classifiers, one per Tox21 assay target.

    Models are stored in MODELS_DIR as model_{assay}.pkl.
    Evaluation report saved as evaluation_report.json.
    """

    REPORT_PATH = MODELS_DIR / "evaluation_report.json"

    def __init__(self) -> None:
        self.models: dict[str, XGBClassifier] = {}
        self.eval_report: dict = {}

    # ── Training ───────────────────────────────────────────────────────────

    def train(
        self,
        X: np.ndarray,
        y_df: pd.DataFrame,
        cv: bool = True,
    ) -> dict:
        """
        Train one XGBoost classifier per assay with cross-validation.

        For each assay:
          1. Drop samples where label is NaN (Tox21 labels are sparse).
          2. Compute scale_pos_weight to handle class imbalance.
          3. Reserve EVAL_SPLIT fraction for early stopping.
          4. Run CV_FOLDS-fold stratified CV and report metrics.
          5. Retrain on full data with the same config.

        Args:
            X:    Feature matrix, shape (n_samples, 2058).
            y_df: DataFrame with ASSAY_TARGETS as columns, binary labels (0/1/NaN).
            cv:   Whether to run cross-validation (set False to skip for speed).

        Returns:
            Evaluation report dict (also saved to REPORT_PATH).
        """
        report = {}

        for assay in ASSAY_TARGETS:
            if assay not in y_df.columns:
                logger.warning(f"Assay {assay} not found in y_df columns — skipping.")
                continue

            # Drop NaN rows for this assay
            mask = y_df[assay].notna()
            X_a = X[mask.values] if hasattr(mask, 'values') else X[mask]
            y_a = y_df[assay][mask].values.astype(int)

            n_pos = int(y_a.sum())
            n_neg = len(y_a) - n_pos

            if n_pos < 10:
                logger.warning(
                    f"{assay}: only {n_pos} positive samples — skipping."
                )
                continue

            spw = n_neg / n_pos  # scale_pos_weight
            logger.info(
                f"Training {assay}: n={len(y_a)}, pos={n_pos} ({n_pos/len(y_a)*100:.1f}%), "
                f"scale_pos_weight={spw:.2f}"
            )

            params = {**XGB_PARAMS, "scale_pos_weight": spw}

            # ── Cross-validation ──────────────────────────────────────────
            if cv:
                cv_metrics = self._cross_validate(X_a, y_a, params)
                report[assay] = cv_metrics
                self._log_assay_metrics(assay, cv_metrics)
            else:
                report[assay] = {}

            # ── Final model on full data ──────────────────────────────────
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_a, y_a, test_size=EVAL_SPLIT, stratify=y_a, random_state=42
            )
            model = XGBClassifier(**params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            self.models[assay] = model

        self.eval_report = report
        self.save()
        self._save_report()
        return report

    def _cross_validate(
        self, X: np.ndarray, y: np.ndarray, params: dict
    ) -> dict:
        """Run stratified k-fold CV and return averaged metrics."""
        skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
        roc_aucs, pr_aucs, f1s, recalls, specificities = [], [], [], [], []

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]

            # Further split training for early stopping
            X_tr2, X_es, y_tr2, y_es = train_test_split(
                X_tr, y_tr, test_size=EVAL_SPLIT, stratify=y_tr, random_state=fold
            )
            m = XGBClassifier(**params)
            m.fit(
                X_tr2, y_tr2,
                eval_set=[(X_es, y_es)],
                verbose=False,
            )
            probs = m.predict_proba(X_val)[:, 1]
            preds = (probs >= 0.5).astype(int)

            roc_aucs.append(roc_auc_score(y_val, probs))
            pr_aucs.append(average_precision_score(y_val, probs))
            f1s.append(f1_score(y_val, preds, zero_division=0))
            recalls.append(recall_score(y_val, preds, zero_division=0))

            # Specificity = TN / (TN + FP)
            tn = int(((preds == 0) & (y_val == 0)).sum())
            fp = int(((preds == 1) & (y_val == 0)).sum())
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            specificities.append(spec)

        def mean_std(vals: list) -> dict:
            return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

        return {
            "roc_auc":     mean_std(roc_aucs),
            "pr_auc":      mean_std(pr_aucs),
            "f1":          mean_std(f1s),
            "recall":      mean_std(recalls),
            "specificity": mean_std(specificities),
        }

    # ── Inference ──────────────────────────────────────────────────────────

    def predict_proba_single(
        self, X: np.ndarray
    ) -> dict[str, float]:
        """
        Predict toxicity probabilities for a single molecule.

        Args:
            X: Feature array of shape (1, 2058) from ToxFeaturizer.transform_single().

        Returns:
            Dict {assay_name: probability (0.0–1.0)} for all trained assays.
            Missing assays (not trained) are omitted.
        """
        results = {}
        for assay, model in self.models.items():
            try:
                prob = float(model.predict_proba(X)[0, 1])
                results[assay] = round(prob, 4)
            except Exception as exc:
                logger.error(f"Prediction failed for {assay}: {exc}")
                results[assay] = 0.0
        return results

    def predict_proba_batch(
        self, X: np.ndarray
    ) -> pd.DataFrame:
        """
        Predict toxicity probabilities for a batch of molecules.

        Args:
            X: Feature matrix of shape (n_samples, 2058).

        Returns:
            DataFrame of shape (n_samples, n_assays) with probability values.
        """
        data = {}
        for assay, model in self.models.items():
            try:
                data[assay] = model.predict_proba(X)[:, 1].round(4)
            except Exception as exc:
                logger.error(f"Batch prediction failed for {assay}: {exc}")
                data[assay] = np.zeros(X.shape[0])
        return pd.DataFrame(data)

    # ── Persistence ────────────────────────────────────────────────────────

    def save(self) -> None:
        """Save all trained models to MODELS_DIR."""
        for assay, model in self.models.items():
            path = MODELS_DIR / f"model_{assay.replace('-', '_')}.pkl"
            joblib.dump(model, path)
        logger.info(f"Saved {len(self.models)} models to {MODELS_DIR}")

    def load(self) -> "ToxPredictor":
        """
        Load all saved models from MODELS_DIR.

        Returns:
            self (for chaining)
        """
        loaded = 0
        for assay in ASSAY_TARGETS:
            path = MODELS_DIR / f"model_{assay.replace('-', '_')}.pkl"
            if path.exists():
                self.models[assay] = joblib.load(path)
                loaded += 1
            else:
                logger.warning(f"No saved model for {assay} at {path}")

        if self.REPORT_PATH.exists():
            with open(self.REPORT_PATH) as f:
                self.eval_report = json.load(f)

        logger.info(f"Loaded {loaded}/{len(ASSAY_TARGETS)} models")
        return self

    def is_ready(self) -> bool:
        """Return True if at least one model is loaded."""
        return len(self.models) > 0

    # ── Internal helpers ───────────────────────────────────────────────────

    def _save_report(self) -> None:
        """Save evaluation report to JSON."""
        with open(self.REPORT_PATH, "w") as f:
            json.dump(self.eval_report, f, indent=2)
        logger.info(f"Evaluation report saved to {self.REPORT_PATH}")

    def _log_assay_metrics(self, assay: str, metrics: dict) -> None:
        """Pretty-print one assay's CV metrics."""
        roc = metrics["roc_auc"]["mean"]
        pr  = metrics["pr_auc"]["mean"]
        f1  = metrics["f1"]["mean"]
        rec = metrics["recall"]["mean"]
        flag = "✓" if roc >= 0.80 else ("⚠" if roc >= 0.70 else "✗")
        logger.info(
            f"  {flag} {assay:20s} ROC-AUC={roc:.3f}  PR-AUC={pr:.3f}  "
            f"F1={f1:.3f}  Recall={rec:.3f}"
        )
