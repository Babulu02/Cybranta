"""Stage 1: Confidence-gated gradient boosting and baseline classifiers + calibration."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import xgboost as xgb


TREE_MODELS = {"lightgbm", "xgboost", "hist_gb"}


class IsotonicCalibrator:
    """One-vs-rest isotonic probability calibrator fit strictly on validation fold."""

    def __init__(self, n_classes: int) -> None:
        self.n_classes = n_classes
        self.calibrators_: List[IsotonicRegression] = []

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "IsotonicCalibrator":
        self.calibrators_ = []
        for c in range(self.n_classes):
            ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            ir.fit(probs[:, c], (y_true == c).astype(float))
            self.calibrators_.append(ir)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        cal = np.column_stack([
            ir.predict(probs[:, c]) for c, ir in enumerate(self.calibrators_)
        ])
        row_sums = cal.sum(axis=1, keepdims=True)
        # Fallback to raw probs if all calibrated probs sum to 0
        zero_mask = (row_sums.squeeze() <= 1e-12)
        cal = np.divide(cal, np.maximum(row_sums, 1e-12))
        if zero_mask.any():
            cal[zero_mask] = probs[zero_mask]
        return cal


def build_stage1_model(
    model_name: str,
    seed: int,
    n_classes: int,
    imbalance_strategy: str = "class_weight",
):
    """Instantiate a CPU-only Stage 1 classifier with fixed random seed."""
    use_cw = imbalance_strategy == "class_weight"

    if model_name == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            class_weight="balanced" if use_cw else None,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
    if model_name == "xgboost":
        return xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=4,
            tree_method="hist",
        )
    if model_name == "hist_gb":
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            class_weight="balanced" if use_cw else None,
            random_state=seed,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            class_weight="balanced_subsample" if use_cw else None,
            random_state=seed,
            n_jobs=4,
        )
    if model_name == "logreg":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if use_cw else None,
            random_state=seed,
        )
    raise ValueError(f"Unknown Stage 1 model: {model_name}")


def fit_and_predict_stage1(
    model_name: str,
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    X_test,
    seed: int,
    n_classes: int,
    imbalance_strategy: str = "class_weight",
    calibrate: bool = True,
) -> Dict[str, np.ndarray]:
    """Fit Stage 1 model on train, optionally calibrate on val, return val/test probs."""
    clf = build_stage1_model(model_name, seed, n_classes, imbalance_strategy)

    if model_name == "xgboost" and imbalance_strategy == "class_weight":
        sw = compute_sample_weight("balanced", y_train)
        clf.fit(X_train, y_train, sample_weight=sw)
    else:
        clf.fit(X_train, y_train)

    val_probs_raw = clf.predict_proba(X_val)
    test_probs_raw = clf.predict_proba(X_test)

    if calibrate:
        calibrator = IsotonicCalibrator(n_classes).fit(val_probs_raw, y_val)
        val_probs_cal = calibrator.transform(val_probs_raw)
        test_probs_cal = calibrator.transform(test_probs_raw)
    else:
        val_probs_cal = val_probs_raw
        test_probs_cal = test_probs_raw

    return {
        "model": clf,
        "val_probs_raw": val_probs_raw,
        "test_probs_raw": test_probs_raw,
        "val_probs": val_probs_cal,
        "test_probs": test_probs_cal,
    }
