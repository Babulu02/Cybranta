"""Shared calibration & threshold helpers for src/cascade.py and src/novelty.py."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


class PlattCalibrator:
    """Multiclass Platt scaling (logistic regression on log-probabilities)."""

    def __init__(self, n_classes: int) -> None:
        self.n_classes = n_classes
        self.lr_ = LogisticRegression(C=1.0, max_iter=1000)

    @staticmethod
    def _to_logits(probs: np.ndarray) -> np.ndarray:
        return np.log(np.clip(probs, 1e-6, 1.0 - 1e-6))

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        self.lr_.fit(self._to_logits(probs), y_true)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        raw = self.lr_.predict_proba(self._to_logits(probs))
        if raw.shape[1] == self.n_classes:
            return raw
        out = np.zeros((len(probs), self.n_classes), dtype=np.float64)
        out[:, self.lr_.classes_] = raw
        return out


class TemperatureScaler:
    """Single-parameter temperature scaling (preserves argmax)."""

    def __init__(self) -> None:
        self.T_ = 1.0

    @staticmethod
    def _softmax_temp(probs: np.ndarray, T: float) -> np.ndarray:
        logits = np.log(np.clip(probs, 1e-8, 1.0)) / max(T, 1e-3)
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / ex.sum(axis=1, keepdims=True)

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        res = minimize_scalar(
            lambda T: log_loss(y_true, self._softmax_temp(probs, T), labels=list(range(probs.shape[1]))),
            bounds=(0.05, 5.0),
            method="bounded",
        )
        self.T_ = float(res.x)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return self._softmax_temp(probs, self.T_)


def multiclass_brier(y_true: np.ndarray, y_prob: np.ndarray, n_classes: int) -> float:
    y_oh = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((y_prob - y_oh) ** 2, axis=1)))


def select_tau_for_precision(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    target_precision: float,
) -> float:
    conf = val_probs.max(axis=1)
    preds = val_probs.argmax(axis=1)
    correct = (preds == y_val)
    candidates = np.unique(np.round(np.linspace(0.30, 0.995, 140), 4))
    for tau in candidates:
        mask = conf >= tau
        if mask.sum() == 0:
            continue
        if float(correct[mask].mean()) >= target_precision:
            return float(tau)
    return float(candidates[-1])
