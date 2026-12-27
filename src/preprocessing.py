"""Train-only preprocessing: missing-as-category, top-K encoding, imputation, and scaling."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class SessionPreprocessor:
    """Fits all encoders, imputers, and scalers strictly on training data."""

    def __init__(
        self,
        numeric_cols: List[str],
        categorical_cols: List[str],
        top_k_map: Dict[str, int] | None = None,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.top_k_map = top_k_map or {}
        self.num_medians_: Dict[str, float] = {}
        self.cat_vocab_: Dict[str, List[str]] = {}
        self.cat_freqs_: Dict[str, Dict[str, float]] = {}
        self.scaler_ = StandardScaler()
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.fitted_ = False

    def _clean_cat(self, s: pd.Series) -> pd.Series:
        return s.fillna("__MISSING__").astype(str)

    def fit(self, df: pd.DataFrame) -> "SessionPreprocessor":
        # Numeric medians
        for col in self.numeric_cols:
            med = float(pd.to_numeric(df[col], errors="coerce").median())
            self.num_medians_[col] = 0.0 if np.isnan(med) else med

        num_mat = self._transform_numeric_raw(df)
        self.scaler_.fit(num_mat)

        # Categorical top-K vocab + train log-frequencies
        cat_df = pd.DataFrame(index=df.index)
        for col in self.categorical_cols:
            s = self._clean_cat(df[col])
            k = self.top_k_map.get(col, 25)
            vc = s.value_counts()
            top_vals = [v for v in vc.index[:k] if v != "__MISSING__"]
            vocab = ["__MISSING__"] + top_vals + ["__OTHER__"]
            self.cat_vocab_[col] = vocab
            total = max(len(s), 1)
            self.cat_freqs_[col] = {val: float(np.log1p(cnt / total * 1000.0)) for val, cnt in vc.items()}
            cat_df[col] = s.where(s.isin(vocab[:-1]), "__OTHER__")

        self.ohe_.fit(cat_df[self.categorical_cols])
        self.fitted_ = True
        return self

    def _transform_numeric_raw(self, df: pd.DataFrame) -> np.ndarray:
        arr = np.column_stack([
            pd.to_numeric(df[col], errors="coerce").fillna(self.num_medians_[col]).to_numpy(dtype=np.float64)
            for col in self.numeric_cols
        ])
        return arr

    def transform_tree(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return tabular DataFrame with imputed numerics, integer-coded categories, and train log-freqs."""
        assert self.fitted_, "Preprocessor must be fit on train data first."
        num_arr = self._transform_numeric_raw(df)
        out = pd.DataFrame(num_arr, columns=self.numeric_cols, index=df.index)
        for col in self.categorical_cols:
            s = self._clean_cat(df[col])
            vocab = self.cat_vocab_[col]
            mapping = {v: i for i, v in enumerate(vocab)}
            mapped = s.where(s.isin(vocab[:-1]), "__OTHER__")
            out[f"{col}_id"] = mapped.map(mapping).fillna(mapping["__OTHER__"]).astype(np.int32)
            freq_map = self.cat_freqs_[col]
            out[f"{col}_train_logfreq"] = s.map(freq_map).fillna(0.0).astype(np.float32)
        return out

    def transform_dense(self, df: pd.DataFrame) -> np.ndarray:
        """Return scaled numeric + one-hot categorical float32 matrix (for LogReg, RF, UMAP)."""
        assert self.fitted_, "Preprocessor must be fit on train data first."
        num_scaled = self.scaler_.transform(self._transform_numeric_raw(df))
        cat_df = pd.DataFrame(index=df.index)
        for col in self.categorical_cols:
            s = self._clean_cat(df[col])
            vocab = self.cat_vocab_[col]
            cat_df[col] = s.where(s.isin(vocab[:-1]), "__OTHER__")
        cat_ohe = self.ohe_.transform(cat_df[self.categorical_cols])
        return np.hstack([num_scaled, cat_ohe]).astype(np.float32)


def cap_train_by_source(
    train_df: pd.DataFrame,
    max_per_source: int,
    seed: int,
) -> pd.DataFrame:
    """Train-only subsampling to cap dominant sources (never call on val or test)."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, grp in train_df.groupby("source_id", sort=False):
        if len(grp) > max_per_source:
            idx = rng.choice(grp.index.to_numpy(), size=max_per_source, replace=False)
            parts.append(grp.loc[idx])
        else:
            parts.append(grp)
    return pd.concat(parts, axis=0).sort_values("start_time").reset_index(drop=True)
