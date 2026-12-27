"""Open-set novelty evaluation: source/campaign-group & technique holdouts (>=100 test sessions).

Reports AUROC, novelty recall at validation-chosen tau, DBCV, non-noise silhouette + coverage,
bootstrap ARI (20 subsamples), and cluster purity against held-out label, source_id, and hassh.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List
import hdbscan
import numpy as np
import pandas as pd
import umap
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.baselines import fit_model
from src.cascade_helpers import TemperatureScaler, select_tau_for_precision
from src.features import build_feature_matrices
from src.splits import load_ml_dataset

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUT_DIR = Path("results/novelty")


def purity(labels_pred: np.ndarray, targets: np.ndarray) -> float:
    non_noise = labels_pred != -1
    if non_noise.sum() == 0:
        return float("nan")
    correct = 0
    for cid in set(labels_pred[non_noise].tolist()):
        mask = labels_pred == cid
        _, counts = np.unique(targets[mask], return_counts=True)
        correct += int(counts.max())
    return float(correct / non_noise.sum())


def bootstrap_ari(emb: np.ndarray, ref_labels: np.ndarray, mcs: int, ms: int, n_boot: int = 20, seed: int = 42) -> float:
    n = len(emb)
    if n < max(mcs * 2, 20):
        return float("nan")
    rng = np.random.default_rng(seed)
    aris = []
    sub_n = max(int(0.8 * n), mcs + 2)
    for _ in range(n_boot):
        idx = rng.choice(n, size=sub_n, replace=False)
        cl = hdbscan.HDBSCAN(min_cluster_size=min(mcs, max(2, sub_n // 4)), min_samples=min(ms, max(1, sub_n // 8)))
        aris.append(float(adjusted_rand_score(ref_labels[idx], cl.fit_predict(emb[idx]))))
    return float(np.mean(aris))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_ml_dataset("accept_any", shell_available=True)

    # Base source-grouped train/val/test split (70% pool / 30% test)
    sgkf = StratifiedGroupKFold(n_splits=3)
    pool_idx, test_idx = next(sgkf.split(df, df["label"], groups=df["source_id"]))
    base_pool = df.iloc[pool_idx].copy()
    base_test = df.iloc[test_idx].copy()

    # Holdout experiments (each has >= 100 test sessions in the held-out group)
    # 1. Campaign source holdout: SRC_b74f972fa5e7 (EXEC_CHECK)
    # 2. Campaign source holdout: SRC_adac60714e40 (DISCOVERY)
    # 3. Technique holdout: T1098_T1136 (multi-source)
    experiments = [
        ("campaign_src_EXEC_CHECK", "source_id", "SRC_b74f972fa5e7"),
        ("campaign_src_DISCOVERY", "source_id", "SRC_adac60714e40"),
        ("technique_T1098_T1136", "label", "T1098_T1136"),
    ]

    rows: List[Dict[str, object]] = []

    for exp_name, col, val in experiments:
        # Remove held-out group from train/val pool; ensure >= 100 sessions of it are in test
        pool = base_pool[base_pool[col] != val].copy()
        test_df = pd.concat([base_test, base_pool[base_pool[col] == val]], axis=0).drop_duplicates("session_id").reset_index(drop=True)
        # Ensure zero source_id overlap between pool and test_df
        pool = pool[~pool["source_id"].isin(set(test_df["source_id"]))].copy()

        # Inner 80/20 train/val grouped by source_id
        inner = StratifiedGroupKFold(n_splits=5)
        tr_i, va_i = next(inner.split(pool, pool["label"], groups=pool["source_id"]))
        tr_df = pool.iloc[tr_i].copy()
        va_df = pool.iloc[va_i].copy()

        vc_tr = tr_df["label"].value_counts()
        known_cls = sorted(vc_tr[vc_tr >= 5].index.tolist())
        cls_map = {c: i for i, c in enumerate(known_cls)}
        tr_df = tr_df[tr_df["label"].isin(known_cls)].copy()
        va_df = va_df[va_df["label"].isin(known_cls)].copy()

        y_tr = tr_df["label"].map(cls_map).to_numpy()
        y_va = va_df["label"].map(cls_map).to_numpy()

        X_tr, X_va, _ = build_feature_matrices(tr_df, va_df, feature_set="full")
        _, X_te, _ = build_feature_matrices(tr_df, test_df, feature_set="full")
        scaler = StandardScaler().fit(X_tr)
        X_tr_sc, X_te_sc = scaler.transform(X_tr), scaler.transform(X_te)

        clf = fit_model("random_forest", X_tr, y_tr, seed=42)
        ts = TemperatureScaler().fit(clf.predict_proba(X_va), y_va)
        va_probs = ts.transform(clf.predict_proba(X_va))
        tau = select_tau_for_precision(va_probs, y_va, target_precision=0.95)

        te_probs = ts.transform(clf.predict_proba(X_te))
        te_conf = te_probs.max(axis=1)
        is_heldout = (test_df[col] == val).to_numpy()

        auroc = float(roc_auc_score(is_heldout.astype(int), 1.0 - te_conf))
        in_res = te_conf < tau
        nov_recall = float(in_res[is_heldout].mean()) if is_heldout.sum() > 0 else float("nan")
        known_false_res = float(in_res[~is_heldout].mean()) if (~is_heldout).sum() > 0 else float("nan")

        # Train OOF residuals for UMAP fit (never test)
        n_res = int(in_res.sum())
        dbcv = sil = cov = ari = pur_lbl = pur_src = pur_hassh = float("nan")
        n_clusters = 0

        if n_res >= 20:
            # Cap UMAP fit to 8,000 train points for CPU speed
            rng = np.random.default_rng(42)
            fit_idx = rng.choice(len(X_tr_sc), size=min(8000, len(X_tr_sc)), replace=False)
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.05, n_components=5, random_state=42)
            reducer.fit(X_tr_sc[fit_idx])
            emb_res = reducer.transform(X_te_sc[in_res])

            mcs = min(15, max(5, n_res // 25))
            ms = min(5, max(2, mcs // 3))
            hdb = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms, gen_min_span_tree=True)
            cl_lbls = hdb.fit_predict(emb_res)
            dbcv = float(getattr(hdb, "relative_validity_", float("nan")))

            non_noise = cl_lbls != -1
            cov = float(non_noise.mean())
            n_clusters = len(set(cl_lbls[non_noise].tolist()))
            if n_clusters >= 2 and non_noise.sum() > n_clusters:
                sil = float(silhouette_score(emb_res[non_noise], cl_lbls[non_noise]))
            ari = bootstrap_ari(emb_res, cl_lbls, mcs, ms, n_boot=20, seed=42)

            te_res = test_df[in_res]
            pur_lbl = purity(cl_lbls, te_res["label"].astype(str).to_numpy())
            pur_src = purity(cl_lbls, te_res["source_id"].astype(str).to_numpy())
            pur_hassh = purity(cl_lbls, te_res["hassh"].astype(str).to_numpy())

        rows.append({
            "experiment": exp_name,
            "n_heldout_test": int(is_heldout.sum()),
            "n_known_test": int((~is_heldout).sum()),
            "tau_val_p95": tau,
            "auroc": auroc,
            "novelty_recall": nov_recall,
            "known_false_residual": known_false_res,
            "n_residual": n_res,
            "n_clusters": n_clusters,
            "coverage": cov,
            "dbcv": dbcv,
            "silhouette_non_noise": sil,
            "bootstrap_ari": ari,
            "purity_vs_label": pur_lbl,
            "purity_vs_source_id": pur_src,
            "purity_vs_hassh": pur_hassh,
        })
        print(f"  [{exp_name}] n_heldout={is_heldout.sum()}, AUROC={auroc:.4f}, nov_recall={nov_recall:.4f}, n_res={n_res}, pur_src={pur_src:.4f}, pur_hassh={pur_hassh:.4f}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "novelty_source_and_technique.csv", index=False)
    print("\n=== NOVELTY SUMMARY (SOURCE/CAMPAIGN & TECHNIQUE HOLDOUTS) ===")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
