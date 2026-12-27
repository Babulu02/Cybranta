"""Zero-circularity baselines across rolling-origin and ASN-grouped folds.

Evaluates Random Forest, LightGBM, XGBoost, and CatBoost across:
  - Rolling-origin temporal folds on accept_any (4 folds) and root_only_fallback (2 valid folds)
  - ASN-grouped 4-fold CV on accept_any
  - Three feature sets: full, behaviour_only, fingerprint_only
Reports BOTH raw metrics and source-balanced metrics (1 / sessions_of_its_source),
with source-level (group) bootstrap 95% CIs for models and model differences.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple
import yaml
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from src.features import build_feature_matrices
from src.splits import (
    compute_source_balanced_weights,
    load_ml_dataset,
    make_asn_group_folds,
    make_rolling_origin_folds,
)

warnings.filterwarnings("ignore", category=UserWarning)

OUT_DIR = Path("results/baselines")


def compute_metrics_weighted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int,
    sample_weight: np.ndarray | None = None,
) -> Dict[str, float]:
    labels = list(range(n_classes))
    mf1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", sample_weight=sample_weight, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred, sample_weight=sample_weight))
    bacc = float(balanced_accuracy_score(y_true, y_pred, sample_weight=sample_weight))
    acc = float(accuracy_score(y_true, y_pred, sample_weight=sample_weight))

    pr_vals = []
    for c in range(n_classes):
        yb = (y_true == c).astype(int)
        if yb.sum() > 0 and yb.sum() < len(yb):
            pr_vals.append(float(average_precision_score(yb, y_prob[:, c], sample_weight=sample_weight)))
    pr_macro = float(np.mean(pr_vals)) if pr_vals else float("nan")
    return {
        "macro_f1": mf1,
        "mcc": mcc,
        "balanced_accuracy": bacc,
        "pr_auc_macro": pr_macro,
        "accuracy": acc,
    }


class BalancedXGBClassifier(xgb.XGBClassifier):
    """XGBClassifier that applies balanced sample weights automatically in fit()."""

    def fit(self, X, y, **kwargs):
        if kwargs.get("sample_weight") is None:
            kwargs["sample_weight"] = compute_sample_weight("balanced", y)
        return super().fit(X, y, **kwargs)


def make_estimator(model_name: str, seed: int = 42):
    """Single canonical tuned estimator factory shared by baselines and stacking."""
    if model_name in ("random_forest", "rf"):
        return RandomForestClassifier(
            n_estimators=150, max_depth=None, min_samples_leaf=5, max_features=0.5,
            class_weight="balanced_subsample", random_state=seed, n_jobs=4,
        )
    if model_name in ("lightgbm", "lgbm"):
        return lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", random_state=seed, n_jobs=4, verbose=-1,
        )
    if model_name in ("xgboost", "xgb"):
        return BalancedXGBClassifier(
            n_estimators=250, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", eval_metric="mlogloss", random_state=seed, n_jobs=4,
        )
    if model_name in ("catboost", "cat"):
        return CatBoostClassifier(
            iterations=200, learning_rate=0.06, depth=6, l2_leaf_reg=5,
            auto_class_weights="Balanced", random_seed=seed, thread_count=4, verbose=0,
        )
    raise ValueError(model_name)


def fit_model(model_name: str, X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42):
    clf = make_estimator(model_name, seed=seed)
    clf.fit(X_tr, y_tr)
    return clf


def _macro_f1_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    present = (cm.sum(axis=1) + cm.sum(axis=0)) > 0
    return float(f1[present].mean()) if present.any() else 0.0


def _per_source_cms(df_preds: pd.DataFrame, n_classes: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute raw and source-balanced (normalized) confusion matrices per source_id."""
    sources = df_preds["source_id"].unique()
    yt = df_preds["y_true"].to_numpy()
    yp = df_preds["y_pred"].to_numpy()
    src_arr = df_preds["source_id"].to_numpy()
    cm_raw = np.zeros((len(sources), n_classes, n_classes), dtype=np.float64)
    cm_bal = np.zeros((len(sources), n_classes, n_classes), dtype=np.float64)
    for i, s in enumerate(sources):
        mask = src_arr == s
        np.add.at(cm_raw[i], (yt[mask], yp[mask]), 1.0)
        cm_bal[i] = cm_raw[i] / max(mask.sum(), 1)
    return sources, cm_raw, cm_bal


def group_bootstrap_ci(
    df_preds: pd.DataFrame,
    n_classes: int,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Exact fast source-level (group) bootstrap 95% CIs over distinct source_ids."""
    rng = np.random.default_rng(seed)
    sources, cm_raw, cm_bal = _per_source_cms(df_preds, n_classes)
    n_s = len(sources)
    raw_f1, bal_f1 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_s, size=n_s)
        raw_f1.append(_macro_f1_from_cm(cm_raw[idx].sum(axis=0)))
        bal_f1.append(_macro_f1_from_cm(cm_bal[idx].sum(axis=0)))
    return {
        "raw_macro_f1_ci95": (float(np.percentile(raw_f1, 2.5)), float(np.percentile(raw_f1, 97.5))),
        "srcbal_macro_f1_ci95": (float(np.percentile(bal_f1, 2.5)), float(np.percentile(bal_f1, 97.5))),
    }


def group_bootstrap_diff_ci(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    n_classes: int,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Exact fast source-level bootstrap 95% CI for (model_a - model_b) macro-F1."""
    rng = np.random.default_rng(seed)
    sources, cm_ra, cm_ba = _per_source_cms(df_a, n_classes)
    _, cm_rb, cm_bb = _per_source_cms(df_b, n_classes)
    n_s = len(sources)
    diffs_raw, diffs_bal = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_s, size=n_s)
        diffs_raw.append(_macro_f1_from_cm(cm_ra[idx].sum(axis=0)) - _macro_f1_from_cm(cm_rb[idx].sum(axis=0)))
        diffs_bal.append(_macro_f1_from_cm(cm_ba[idx].sum(axis=0)) - _macro_f1_from_cm(cm_bb[idx].sum(axis=0)))
    return (
        (float(np.percentile(diffs_raw, 2.5)), float(np.percentile(diffs_raw, 97.5))),
        (float(np.percentile(diffs_bal, 2.5)), float(np.percentile(diffs_bal, 97.5))),
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_aa = load_ml_dataset("accept_any", shell_available=True)
    df_ro = load_ml_dataset("root_only_fallback", shell_available=True)

    designs = {
        "rolling_accept_any": make_rolling_origin_folds(df_aa, n_blocks=5),
        "rolling_root_only": make_rolling_origin_folds(df_ro, n_blocks=5),
        "asn_accept_any": make_asn_group_folds(df_aa, n_splits=4),
    }

    models = ["random_forest", "lightgbm", "xgboost", "catboost"]
    feature_sets = ["full", "behaviour_only", "fingerprint_only"]

    fold_rows = []
    per_class_rows = []
    # Store pooled test predictions per (design, feature_set, model) for group bootstrap
    pooled_preds: Dict[Tuple[str, str, str], List[pd.DataFrame]] = {}
    design_n_classes: Dict[str, int] = {}

    for dname, folds in designs.items():
        all_classes = sorted(pd.concat([te for _, _, _, te, _ in folds])["label"].unique().tolist())
        # Keep classes present in train of at least one fold; map consistently
        cls_to_idx = {c: i for i, c in enumerate(all_classes)}
        n_classes = len(all_classes)
        design_n_classes[dname] = n_classes

        for fset in feature_sets:
            run_models = models if fset == "full" else ["random_forest", "lightgbm"]
            for k, tr_df, va_df, te_df, _ in folds:
                # Canonical class filter shared with 04_stacking: >= 3 sessions and >= max(2, n_sp) distinct sources
                vc_tr = tr_df["label"].value_counts()
                src_tr = tr_df.groupby("label")["source_id"].nunique()
                n_sp = min(3, int(tr_df["source_id"].nunique()))
                fold_cls = sorted([c for c in vc_tr[vc_tr >= 3].index if src_tr.get(c, 0) >= max(2, n_sp)])
                if len(fold_cls) < 2 or n_sp < 2:
                    continue
                f_map = {c: i for i, c in enumerate(fold_cls)}
                tr_f = tr_df[tr_df["label"].isin(fold_cls)].copy()
                te_f = te_df[te_df["label"].isin(fold_cls)].copy()
                if len(te_f) == 0:
                    continue

                y_tr = tr_f["label"].map(f_map).to_numpy()
                y_te_local = te_f["label"].map(f_map).to_numpy()
                y_te_global = te_f["label"].map(cls_to_idx).to_numpy()
                w_bal = compute_source_balanced_weights(te_f)

                X_tr, X_te, _ = build_feature_matrices(tr_f, te_f, feature_set=fset)

                for mname in run_models:
                    clf = fit_model(mname, X_tr, y_tr, seed=42)
                    prob_local = clf.predict_proba(X_te)
                    pred_local = prob_local.argmax(axis=1)

                    # Map predictions back to global class indices for pooling
                    prob_global = np.zeros((len(te_f), n_classes), dtype=np.float64)
                    for loc_i, cname in enumerate(fold_cls):
                        prob_global[:, cls_to_idx[cname]] = prob_local[:, loc_i]
                    pred_global = np.array([cls_to_idx[fold_cls[p]] for p in pred_local])

                    m_raw = compute_metrics_weighted(y_te_local, pred_local, prob_local, len(fold_cls), None)
                    m_bal = compute_metrics_weighted(y_te_local, pred_local, prob_local, len(fold_cls), w_bal)

                    if fset == "full":
                        f1_raw_cls = f1_score(y_te_local, pred_local, labels=list(range(len(fold_cls))), average=None, zero_division=0)
                        f1_bal_cls = f1_score(y_te_local, pred_local, labels=list(range(len(fold_cls))), average=None, sample_weight=w_bal, zero_division=0)
                        for loc_i, cname in enumerate(fold_cls):
                            te_cmask = te_f["label"] == cname
                            per_class_rows.append({
                                "design": dname,
                                "model": mname,
                                "fold": k,
                                "class": cname,
                                "train_support": int((tr_f["label"] == cname).sum()),
                                "test_support": int(te_cmask.sum()),
                                "test_sources": int(te_f.loc[te_cmask, "source_id"].nunique()),
                                "raw_f1": float(f1_raw_cls[loc_i]),
                                "srcbal_f1": float(f1_bal_cls[loc_i]),
                            })

                    fold_rows.append({
                        "design": dname,
                        "feature_set": fset,
                        "model": mname,
                        "fold": k,
                        "n_train": len(tr_f),
                        "n_test": len(te_f),
                        "test_sources": int(te_f["source_id"].nunique()),
                        "raw_macro_f1": m_raw["macro_f1"],
                        "raw_mcc": m_raw["mcc"],
                        "raw_bal_acc": m_raw["balanced_accuracy"],
                        "raw_pr_auc": m_raw["pr_auc_macro"],
                        "srcbal_macro_f1": m_bal["macro_f1"],
                        "srcbal_mcc": m_bal["mcc"],
                        "srcbal_bal_acc": m_bal["balanced_accuracy"],
                        "srcbal_pr_auc": m_bal["pr_auc_macro"],
                    })

                    pdf = pd.DataFrame({
                        "source_id": te_f["source_id"].to_numpy(),
                        "y_true": y_te_global,
                        "y_pred": pred_global,
                    })
                    for c in range(n_classes):
                        pdf[f"p_{c}"] = prob_global[:, c]
                    pooled_preds.setdefault((dname, fset, mname), []).append(pdf)

        print(f"Finished design: {dname}")

    df_folds = pd.DataFrame(fold_rows)
    df_folds.to_csv(OUT_DIR / "baselines_folds.csv", index=False)

    # Aggregate across folds + source-level group bootstrap CIs
    sum_rows = []
    for (dname, fset, mname), grp in df_folds.groupby(["design", "feature_set", "model"]):
        pooled = pd.concat(pooled_preds[(dname, fset, mname)], axis=0).reset_index(drop=True)
        cis = group_bootstrap_ci(pooled, design_n_classes[dname], n_boot=200, seed=42)
        sum_rows.append({
            "design": dname,
            "feature_set": fset,
            "model": mname,
            "n_folds": len(grp),
            "raw_macro_f1_mean": float(grp["raw_macro_f1"].mean()),
            "raw_macro_f1_std": float(grp["raw_macro_f1"].std(ddof=1)),
            "raw_f1_ci95_lo": cis["raw_macro_f1_ci95"][0],
            "raw_f1_ci95_hi": cis["raw_macro_f1_ci95"][1],
            "srcbal_macro_f1_mean": float(grp["srcbal_macro_f1"].mean()),
            "srcbal_macro_f1_std": float(grp["srcbal_macro_f1"].std(ddof=1)),
            "srcbal_f1_ci95_lo": cis["srcbal_macro_f1_ci95"][0],
            "srcbal_f1_ci95_hi": cis["srcbal_macro_f1_ci95"][1],
            "raw_mcc_mean": float(grp["raw_mcc"].mean()),
            "srcbal_mcc_mean": float(grp["srcbal_mcc"].mean()),
            "raw_pr_auc_mean": float(grp["raw_pr_auc"].mean()),
            "srcbal_pr_auc_mean": float(grp["srcbal_pr_auc"].mean()),
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "baselines_summary.csv", index=False)

    # Model-difference group bootstrap CIs (full feature set)
    diff_rows = []
    for dname in designs:
        n_cls = design_n_classes[dname]
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                ma, mb = models[i], models[j]
                pa = pd.concat(pooled_preds[(dname, "full", ma)], axis=0).reset_index(drop=True)
                pb = pd.concat(pooled_preds[(dname, "full", mb)], axis=0).reset_index(drop=True)
                ci_r, ci_b = group_bootstrap_diff_ci(pa, pb, n_cls, n_boot=200, seed=42)
                diff_rows.append({
                    "design": dname,
                    "model_a": ma,
                    "model_b": mb,
                    "raw_diff_ci95_lo": ci_r[0],
                    "raw_diff_ci95_hi": ci_r[1],
                    "srcbal_diff_ci95_lo": ci_b[0],
                    "srcbal_diff_ci95_hi": ci_b[1],
                })
    df_diff = pd.DataFrame(diff_rows)
    df_diff.to_csv(OUT_DIR / "baselines_model_diff_cis.csv", index=False)

    df_pc = pd.DataFrame(per_class_rows)
    df_pc.to_csv(OUT_DIR / "per_class_fold_f1.csv", index=False)

    # Minimum-support rule (>=100 sessions AND >=3 distinct sources in train fold)
    min100_rows = []
    for dname in ["rolling_accept_any", "asn_accept_any"]:
        for k, tr_df, _, te_df, _ in designs[dname]:
            vc_tr = tr_df["label"].value_counts()
            src_tr = tr_df.groupby("label")["source_id"].nunique()
            fold_cls = sorted([c for c in vc_tr[vc_tr >= 100].index if src_tr.get(c, 0) >= 3])
            if len(fold_cls) < 2:
                continue
            f_map = {c: i for i, c in enumerate(fold_cls)}
            tr_f = tr_df[tr_df["label"].isin(fold_cls)].copy()
            te_f = te_df[te_df["label"].isin(fold_cls)].copy()
            if len(te_f) == 0:
                continue
            y_tr = tr_f["label"].map(f_map).to_numpy()
            y_te = te_f["label"].map(f_map).to_numpy()
            w_bal = compute_source_balanced_weights(te_f)
            X_tr, X_te, _ = build_feature_matrices(tr_f, te_f, feature_set="full")
            for mname in models:
                clf = fit_model(mname, X_tr, y_tr, seed=42)
                prob = clf.predict_proba(X_te)
                pred = prob.argmax(axis=1)
                m_raw = compute_metrics_weighted(y_te, pred, prob, len(fold_cls), None)
                m_bal = compute_metrics_weighted(y_te, pred, prob, len(fold_cls), w_bal)
                min100_rows.append({
                    "design": dname, "model": mname, "fold": k, "n_classes": len(fold_cls),
                    "raw_macro_f1": m_raw["macro_f1"], "srcbal_macro_f1": m_bal["macro_f1"],
                    "raw_mcc": m_raw["mcc"], "srcbal_mcc": m_bal["mcc"],
                })
    df_min100 = pd.DataFrame(min100_rows).groupby(["design", "model"])[["raw_macro_f1", "srcbal_macro_f1", "raw_mcc", "srcbal_mcc"]].agg(["mean", "std"]).reset_index()
    df_min100.columns = [f"{c}_{s}" if s else c for c, s in df_min100.columns]
    df_min100.to_csv(OUT_DIR / "baselines_min100_src3_summary.csv", index=False)

    # Tactic-level evaluation using rules/tactic_mapping.yaml
    with open("rules/tactic_mapping.yaml", encoding="utf-8") as f:
        tactic_map = yaml.safe_load(f)["technique_to_tactic"]
    tactic_rows = []
    for dname in ["rolling_accept_any", "asn_accept_any"]:
        for k, tr_df, _, te_df, _ in designs[dname]:
            tr_t = tr_df.copy()
            te_t = te_df.copy()
            tr_t["label"] = tr_t["label"].map(tactic_map).fillna("Other")
            te_t["label"] = te_t["label"].map(tactic_map).fillna("Other")
            vc_tr = tr_t["label"].value_counts()
            src_tr = tr_t.groupby("label")["source_id"].nunique()
            fold_cls = sorted([c for c in vc_tr[vc_tr >= 3].index if src_tr.get(c, 0) >= 3])
            if len(fold_cls) < 2:
                continue
            f_map = {c: i for i, c in enumerate(fold_cls)}
            tr_f = tr_t[tr_t["label"].isin(fold_cls)].copy()
            te_f = te_t[te_t["label"].isin(fold_cls)].copy()
            if len(te_f) == 0:
                continue
            y_tr = tr_f["label"].map(f_map).to_numpy()
            y_te = te_f["label"].map(f_map).to_numpy()
            w_bal = compute_source_balanced_weights(te_f)
            X_tr, X_te, _ = build_feature_matrices(tr_f, te_f, feature_set="full")
            for mname in models:
                clf = fit_model(mname, X_tr, y_tr, seed=42)
                prob = clf.predict_proba(X_te)
                pred = prob.argmax(axis=1)
                m_raw = compute_metrics_weighted(y_te, pred, prob, len(fold_cls), None)
                m_bal = compute_metrics_weighted(y_te, pred, prob, len(fold_cls), w_bal)
                tactic_rows.append({
                    "design": dname, "model": mname, "fold": k, "n_tactics": len(fold_cls),
                    "raw_macro_f1": m_raw["macro_f1"], "srcbal_macro_f1": m_bal["macro_f1"],
                    "raw_mcc": m_raw["mcc"], "srcbal_mcc": m_bal["mcc"],
                })
    df_tactic = pd.DataFrame(tactic_rows).groupby(["design", "model"])[["raw_macro_f1", "srcbal_macro_f1", "raw_mcc", "srcbal_mcc"]].agg(["mean", "std"]).reset_index()
    df_tactic.columns = [f"{c}_{s}" if s else c for c, s in df_tactic.columns]
    df_tactic.to_csv(OUT_DIR / "baselines_tactic_summary.csv", index=False)

    print("\n=== BASELINES SUMMARY (RAW & SOURCE-BALANCED, GROUP BOOTSTRAP CIs) ===")
    print(df_sum.to_string(index=False))
    print("\n=== MODEL DIFFERENCE 95% GROUP BOOTSTRAP CIs (FULL) ===")
    print(df_diff.to_string(index=False))


if __name__ == "__main__":
    main()
