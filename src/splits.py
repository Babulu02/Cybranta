"""Rolling-origin temporal folds (4 blocks) and ASN-grouped folds for PHANTOMGRID.

Operates on command-bearing sessions (commands > 0) excluding campaign-specific
classes (< 3 distinct sources). Never drops or resamples test data; provides
source-balanced evaluation weights (1 / sessions_of_its_source) alongside raw counts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


FEATURES_PATH = Path("results/features.parquet")
LABELS_PATH = Path("results/labels/session_labels.parquet")
OUT_DIR = Path("results/splits")


def compute_source_balanced_weights(df: pd.DataFrame) -> np.ndarray:
    """Return 1 / sessions_of_its_source evaluation weights (never drops test rows)."""
    counts = df["source_id"].value_counts()
    return (1.0 / df["source_id"].map(counts).to_numpy(dtype=np.float64))


def make_rolling_origin_folds(
    df: pd.DataFrame,
    n_blocks: int = 5,
    val_frac_within_train: float = 0.20,
) -> List[Tuple[int, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]]:
    """Create (n_blocks - 1) = 4 rolling-origin temporal folds with zero source_id overlap."""
    df_s = df.sort_values("start_time").reset_index(drop=True)
    edges = [df_s["start_time"].quantile(i / n_blocks) for i in range(n_blocks + 1)]
    folds = []

    for k in range(1, n_blocks):
        t_test_start = edges[k]
        t_test_end = edges[k + 1]
        if k < n_blocks - 1:
            test_df = df_s[(df_s["start_time"] > t_test_start) & (df_s["start_time"] <= t_test_end)].copy()
        else:
            test_df = df_s[df_s["start_time"] > t_test_start].copy()

        test_srcs = set(test_df["source_id"])
        pool_raw = df_s[df_s["start_time"] <= t_test_start].copy()
        pool = pool_raw[~pool_raw["source_id"].isin(test_srcs)].copy()

        if len(pool) < 20 or pool["source_id"].nunique() < 2:
            continue

        # Pick the StratifiedGroupKFold split closest to 80/20 train/val
        n_sp = min(5, int(pool["source_id"].nunique()))
        inner = StratifiedGroupKFold(n_splits=n_sp)
        candidates = list(inner.split(pool, pool["label"], groups=pool["source_id"]))
        tr_i, va_i = min(candidates, key=lambda pair: abs(len(pair[1]) - 0.20 * len(pool)))
        train_df = pool.iloc[tr_i].copy()
        val_df = pool.iloc[va_i].copy()

        assert set(train_df["source_id"]).isdisjoint(test_srcs)
        assert set(val_df["source_id"]).isdisjoint(test_srcs)
        assert set(train_df["source_id"]).isdisjoint(set(val_df["source_id"]))
        if len(pool) > 0 and len(test_df) > 0:
            assert pool["start_time"].max() <= test_df["start_time"].min()

        meta = {
            "fold": k,
            "t_test_start": str(t_test_start),
            "t_test_end": str(t_test_end),
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "n_dropped_test_overlap": int(len(pool_raw) - len(pool)),
            "sources_train": int(train_df["source_id"].nunique()),
            "sources_val": int(val_df["source_id"].nunique()),
            "sources_test": int(test_df["source_id"].nunique()),
        }
        folds.append((k, train_df, val_df, test_df, meta))
    return folds


def make_asn_group_folds(
    df: pd.DataFrame,
    n_splits: int = 4,
) -> List[Tuple[int, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]]:
    """Create 4-fold StratifiedGroupKFold grouped by source_asn (plus val split by source_asn)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds = []
    for k, (pool_idx, test_idx) in enumerate(sgkf.split(df, df["label"], groups=df["source_asn"])):
        pool_df = df.iloc[pool_idx].copy()
        test_df = df.iloc[test_idx].copy()

        # Inner split of pool_df into train (80%) and val (20%) grouped by source_asn
        inner = StratifiedGroupKFold(n_splits=5)
        tr_i, va_i = next(inner.split(pool_df, pool_df["label"], groups=pool_df["source_asn"]))
        train_df = pool_df.iloc[tr_i].copy()
        val_df = pool_df.iloc[va_i].copy()

        assert set(train_df["source_asn"]).isdisjoint(set(test_df["source_asn"]))
        assert set(val_df["source_asn"]).isdisjoint(set(test_df["source_asn"]))
        assert set(train_df["source_asn"]).isdisjoint(set(val_df["source_asn"]))

        meta = {
            "fold": k + 1,
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "asns_train": int(train_df["source_asn"].nunique()),
            "asns_val": int(val_df["source_asn"].nunique()),
            "asns_test": int(test_df["source_asn"].nunique()),
            "sources_test": int(test_df["source_id"].nunique()),
        }
        folds.append((k + 1, train_df, val_df, test_df, meta))
    return folds


def load_ml_dataset(auth_regime: str, shell_available: bool = True) -> pd.DataFrame:
    """Load command-bearing sessions excluding campaign-specific (<3 sources) classes."""
    feat = pd.read_parquet(FEATURES_PATH)
    lbl = pd.read_parquet(LABELS_PATH, columns=["session_id", "label", "sub_label", "campaign_specific"])
    df = feat.merge(lbl, on="session_id", how="inner")
    df = df[
        (df["auth_regime"] == auth_regime)
        & (df["shell_available"] == shell_available)
        & (~df["campaign_specific"])
    ].copy()
    return df.sort_values("start_time").reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {}
    count_rows: List[Dict[str, object]] = []

    for reg in ["accept_any", "root_only_fallback"]:
        df = load_ml_dataset(reg, shell_available=True)
        r_folds = make_rolling_origin_folds(df, n_blocks=5)
        summary[f"rolling_{reg}"] = [m for _, _, _, _, m in r_folds]

        print(f"\n=== ROLLING-ORIGIN 4 FOLDS: {reg} (n={len(df)}) ===")
        for k, tr, va, te, m in r_folds:
            print(
                f"  Fold {k}: train={m['n_train']} ({m['sources_train']} src), "
                f"val={m['n_val']} ({m['sources_val']} src), "
                f"test={m['n_test']} ({m['sources_test']} src)"
            )
            for sname, sdf in [("train", tr), ("val", va), ("test", te)]:
                vc = sdf["label"].value_counts()
                for lbl, cnt in vc.items():
                    count_rows.append({
                        "design": f"rolling_{reg}",
                        "fold": k,
                        "split": sname,
                        "label": lbl,
                        "sessions": int(cnt),
                        "distinct_sources": int(sdf.loc[sdf["label"] == lbl, "source_id"].nunique()),
                    })

    df_aa = load_ml_dataset("accept_any", shell_available=True)
    asn_folds = make_asn_group_folds(df_aa, n_splits=4)
    summary["asn_group_accept_any"] = [m for _, _, _, _, m in asn_folds]
    print(f"\n=== ASN-GROUPED 4 FOLDS: accept_any (n={len(df_aa)}) ===")
    for k, tr, va, te, m in asn_folds:
        print(
            f"  Fold {k}: train={m['n_train']} ({m['asns_train']} ASNs), "
            f"val={m['n_val']} ({m['asns_val']} ASNs), "
            f"test={m['n_test']} ({m['asns_test']} ASNs, {m['sources_test']} src)"
        )

    pd.DataFrame(count_rows).to_csv(OUT_DIR / "rolling_class_counts.csv", index=False)
    with open(OUT_DIR / "splits_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
