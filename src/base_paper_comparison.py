"""Rigorous base-paper comparison (Steps 2-6) against AlJuhaiman et al., Electronics 2026, 15, 2900."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import hdbscan
from hdbscan.validity import validity_index
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    silhouette_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

from src.baselines import make_estimator
from src.features import build_feature_matrices
from src.splits import (
    compute_source_balanced_weights,
    load_ml_dataset,
    make_asn_group_folds,
    make_rolling_origin_folds,
)

warnings.filterwarnings("ignore")

OUT_DIR = Path("results/base_paper_comparison")
SEED = 42
MODELS = ["random_forest", "xgboost", "lightgbm", "catboost"]


def _all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int,
    sample_weight: np.ndarray | None = None,
) -> Dict[str, float]:
    labels = list(range(n_classes))
    pr_vals = []
    for c in labels:
        yb = (y_true == c).astype(int)
        if 0 < yb.sum() < len(yb):
            pr_vals.append(float(average_precision_score(yb, y_prob[:, c], sample_weight=sample_weight)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred, sample_weight=sample_weight)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred, sample_weight=sample_weight)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", sample_weight=sample_weight, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", sample_weight=sample_weight, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred, sample_weight=sample_weight)),
        "pr_auc_macro": float(np.mean(pr_vals)) if pr_vals else float("nan"),
    }


def _metrics_from_cm(cm: np.ndarray) -> Dict[str, float]:
    """Exact accuracy, balanced_accuracy, macro_f1, weighted_f1, and multiclass MCC from confusion matrix."""
    s = float(cm.sum())
    if s <= 0:
        return {k: 0.0 for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc")}
    tp = np.diag(cm)
    t_k = cm.sum(axis=1)
    p_k = cm.sum(axis=0)
    acc = float(tp.sum() / s)
    pos_t = t_k > 0
    bacc = float((tp[pos_t] / t_k[pos_t]).mean()) if pos_t.any() else 0.0
    denom_f1 = 2.0 * tp + (p_k - tp) + (t_k - tp)
    f1_c = np.where(denom_f1 > 0, 2.0 * tp / np.maximum(denom_f1, 1e-12), 0.0)
    present = (t_k + p_k) > 0
    mf1 = float(f1_c[present].mean()) if present.any() else 0.0
    wf1 = float((t_k * f1_c).sum() / s)
    c_val = float(tp.sum())
    num = c_val * s - float((p_k * t_k).sum())
    den = np.sqrt(max(s * s - float((p_k * p_k).sum()), 0.0) * max(s * s - float((t_k * t_k).sum()), 0.0))
    mcc = float(num / den) if den > 0 else 0.0
    return {"accuracy": acc, "balanced_accuracy": bacc, "macro_f1": mf1, "weighted_f1": wf1, "mcc": mcc}


def _per_source_cms(df_preds: pd.DataFrame, n_classes: int) -> Tuple[np.ndarray, np.ndarray]:
    sources = df_preds["source_id"].unique()
    src_arr = df_preds["source_id"].to_numpy()
    yt = df_preds["y_true"].to_numpy()
    yp = df_preds["y_pred"].to_numpy()
    cm_raw = np.zeros((len(sources), n_classes, n_classes), dtype=np.float64)
    cm_bal = np.zeros((len(sources), n_classes, n_classes), dtype=np.float64)
    for i, s in enumerate(sources):
        m = src_arr == s
        np.add.at(cm_raw[i], (yt[m], yp[m]), 1.0)
        cm_bal[i] = cm_raw[i] / max(m.sum(), 1)
    return cm_raw, cm_bal


def _group_bootstrap_metrics(
    df_preds: pd.DataFrame,
    n_classes: int,
    n_boot: int = 200,
    seed: int = SEED,
) -> Dict[str, Tuple[float, float]]:
    """Fast exact source-level group bootstrap 95% CIs via per-source confusion matrices."""
    rng = np.random.default_rng(seed)
    cm_raw, cm_bal = _per_source_cms(df_preds, n_classes)
    n_s = len(cm_raw)
    keys = [
        "raw_accuracy", "raw_balanced_accuracy", "raw_macro_f1", "raw_weighted_f1", "raw_mcc",
        "srcbal_accuracy", "srcbal_balanced_accuracy", "srcbal_macro_f1", "srcbal_weighted_f1", "srcbal_mcc",
    ]
    boots: Dict[str, List[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, n_s, size=n_s)
        mr = _metrics_from_cm(cm_raw[pick].sum(axis=0))
        mb = _metrics_from_cm(cm_bal[pick].sum(axis=0))
        for k, v in mr.items():
            boots[f"raw_{k}"].append(v)
        for k, v in mb.items():
            boots[f"srcbal_{k}"].append(v)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in boots.items()}


def _filter_classes(tr_df: pd.DataFrame, class_set: str, tactic_map: Dict[str, str]) -> Tuple[pd.DataFrame, List[str]]:
    tr_c = tr_df.copy()
    if class_set == "tactic_level":
        tr_c["label"] = tr_c["label"].map(tactic_map).fillna("Other")
    vc = tr_c["label"].value_counts()
    src_n = tr_c.groupby("label")["source_id"].nunique()
    n_sp = min(3, int(tr_c["source_id"].nunique()))
    if class_set == "all_ge3_sources":
        cls = sorted([c for c in vc[vc >= 3].index if src_n.get(c, 0) >= max(2, n_sp)])
    elif class_set == "min100_src3":
        cls = sorted([c for c in vc[vc >= 100].index if src_n.get(c, 0) >= 3])
    elif class_set == "tactic_level":
        cls = sorted([c for c in vc[vc >= 3].index if src_n.get(c, 0) >= 3])
    else:
        raise ValueError(class_set)
    return tr_c, cls


def run_step2_full_grid() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """STEP 2: Full metric grid across designs, class sets, and models + latency + per-class F1."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_aa = load_ml_dataset("accept_any", shell_available=True)
    df_ro = load_ml_dataset("root_only_fallback", shell_available=True)
    with open("rules/tactic_mapping.yaml", encoding="utf-8") as f:
        tactic_map = yaml.safe_load(f)["technique_to_tactic"]

    designs = {
        "rolling_accept_any": make_rolling_origin_folds(df_aa, n_blocks=5),
        "asn_accept_any": make_asn_group_folds(df_aa, n_splits=4),
        "rolling_root_only": make_rolling_origin_folds(df_ro, n_blocks=5),
    }

    fold_rows = []
    pc_rows = []
    lat_rows = []
    pooled: Dict[Tuple[str, str, str], List[pd.DataFrame]] = {}
    design_cls_n: Dict[Tuple[str, str], int] = {}

    for dname, folds in designs.items():
        for cset in ["all_ge3_sources", "min100_src3", "tactic_level"]:
            all_te_labels = pd.concat([te for _, _, _, te, _ in folds])["label"]
            if cset == "tactic_level":
                all_te_labels = all_te_labels.map(tactic_map).fillna("Other")
            all_cls = sorted(all_te_labels.unique().tolist())
            g_map = {c: i for i, c in enumerate(all_cls)}
            design_cls_n[(dname, cset)] = len(all_cls)

            for k, tr_df, _, te_df, _ in folds:
                tr_c, fold_cls = _filter_classes(tr_df, cset, tactic_map)
                te_c = te_df.copy()
                if cset == "tactic_level":
                    te_c["label"] = te_c["label"].map(tactic_map).fillna("Other")
                if len(fold_cls) < 2:
                    continue
                f_map = {c: i for i, c in enumerate(fold_cls)}
                tr_f = tr_c[tr_c["label"].isin(fold_cls)].copy()
                te_f = te_c[te_c["label"].isin(fold_cls)].copy()
                if len(te_f) == 0:
                    continue

                y_tr = tr_f["label"].map(f_map).to_numpy()
                y_te_loc = te_f["label"].map(f_map).to_numpy()
                y_te_glob = te_f["label"].map(g_map).to_numpy()
                w_bal = compute_source_balanced_weights(te_f)
                X_tr, X_te, _ = build_feature_matrices(tr_f, te_f, feature_set="full")

                for mname in MODELS:
                    clf = make_estimator(mname, seed=SEED)
                    clf.fit(X_tr, y_tr)
                    t_inf0 = time.perf_counter()
                    prob_loc = clf.predict_proba(X_te)
                    inf_s = max(time.perf_counter() - t_inf0, 1e-9)
                    pred_loc = prob_loc.argmax(axis=1)

                    if cset == "all_ge3_sources":
                        lat_rows.append({
                            "design": dname, "model": mname, "fold": k, "n_test": len(te_f),
                            "inference_s": inf_s,
                            "ms_per_1k_sessions": 1000.0 * inf_s / len(te_f) * 1000.0,
                            "sessions_per_sec": len(te_f) / inf_s,
                        })

                    m_raw = _all_metrics(y_te_loc, pred_loc, prob_loc, len(fold_cls), None)
                    m_bal = _all_metrics(y_te_loc, pred_loc, prob_loc, len(fold_cls), w_bal)

                    row = {
                        "design": dname, "class_set": cset, "model": mname, "fold": k,
                        "n_classes_fold": len(fold_cls), "n_test": len(te_f),
                        "test_sources": int(te_f["source_id"].nunique()),
                        "pr_auc_prevalence_baseline": float(1.0 / len(fold_cls)),
                    }
                    for mk, mv in m_raw.items():
                        row[f"raw_{mk}"] = mv
                    for mk, mv in m_bal.items():
                        row[f"srcbal_{mk}"] = mv
                    fold_rows.append(row)

                    if cset == "all_ge3_sources":
                        f1_r = f1_score(y_te_loc, pred_loc, labels=list(range(len(fold_cls))), average=None, zero_division=0)
                        f1_b = f1_score(y_te_loc, pred_loc, labels=list(range(len(fold_cls))), average=None, sample_weight=w_bal, zero_division=0)
                        for li, cn in enumerate(fold_cls):
                            cm = te_f["label"] == cn
                            pc_rows.append({
                                "design": dname, "model": mname, "fold": k, "class": cn,
                                "train_support": int((tr_f["label"] == cn).sum()),
                                "test_support": int(cm.sum()),
                                "test_sources": int(te_f.loc[cm, "source_id"].nunique()),
                                "raw_f1": float(f1_r[li]), "srcbal_f1": float(f1_b[li]),
                            })

                    pred_glob = np.array([g_map[fold_cls[p]] for p in pred_loc])
                    pdf = pd.DataFrame({
                        "source_id": te_f["source_id"].to_numpy(),
                        "y_true": y_te_glob,
                        "y_pred": pred_glob,
                    })
                    pooled.setdefault((dname, cset, mname), []).append(pdf)

    df_folds = pd.DataFrame(fold_rows)
    df_folds.to_csv(OUT_DIR / "our_full_metric_folds.csv", index=False)

    sum_rows = []
    metric_cols = [
        "raw_accuracy", "raw_balanced_accuracy", "raw_macro_f1", "raw_weighted_f1", "raw_mcc", "raw_pr_auc_macro",
        "srcbal_accuracy", "srcbal_balanced_accuracy", "srcbal_macro_f1", "srcbal_weighted_f1", "srcbal_mcc", "srcbal_pr_auc_macro",
    ]
    for (dname, cset, mname), grp in df_folds.groupby(["design", "class_set", "model"]):
        p_df = pd.concat(pooled[(dname, cset, mname)], axis=0).reset_index(drop=True)
        cis = _group_bootstrap_metrics(p_df, design_cls_n[(dname, cset)], n_boot=200, seed=SEED)
        srow = {
            "design": dname, "class_set": cset, "model": mname, "n_folds": len(grp),
            "classes_per_fold_mean": float(grp["n_classes_fold"].mean()),
            "test_sessions_per_fold_mean": float(grp["n_test"].mean()),
            "pr_auc_prevalence_baseline_mean": float(grp["pr_auc_prevalence_baseline"].mean()),
        }
        for mc in metric_cols:
            srow[f"{mc}_mean"] = float(grp[mc].mean())
            srow[f"{mc}_std"] = float(grp[mc].std(ddof=1))
            if mc in cis:
                srow[f"{mc}_ci95_lo"] = cis[mc][0]
                srow[f"{mc}_ci95_hi"] = cis[mc][1]
        sum_rows.append(srow)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "our_full_metric_grid.csv", index=False)
    df_pc = pd.DataFrame(pc_rows)
    df_pc.to_csv(OUT_DIR / "our_per_class_f1.csv", index=False)

    df_lat = pd.DataFrame(lat_rows).groupby(["design", "model"])[["ms_per_1k_sessions", "sessions_per_sec"]].agg(["mean", "std"]).reset_index()
    df_lat.columns = [f"{c}_{s}" if s else c for c, s in df_lat.columns]
    df_lat.to_csv(OUT_DIR / "our_latency.csv", index=False)
    return df_sum, df_pc, df_lat


def _build_base_paper_features(tr_df: pd.DataFrame, te_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Faithful zero-leakage adaptation of base paper Table 1 / Fig 4 features."""
    def _fit_le(col: str) -> Dict[str, int]:
        vals = sorted(tr_df[col].fillna("MISSING").astype(str).unique().tolist())
        return {v: i for i, v in enumerate(vals)}

    def _transform(df: pd.DataFrame, maps: Dict[str, Dict[str, int]]) -> np.ndarray:
        cols = [
            df["hour_sin"].fillna(0.0).to_numpy(dtype=np.float32),
            df["hour_cos"].fillna(0.0).to_numpy(dtype=np.float32),
            df["duration_s"].fillna(0.0).to_numpy(dtype=np.float32),
        ]
        for cname, mp in maps.items():
            cols.append(df[cname].fillna("MISSING").astype(str).map(lambda v: mp.get(v, -1)).to_numpy(dtype=np.float32))
        return np.column_stack(cols)

    maps = {
        "source_country": _fit_le("source_country"),
        "source_asn": _fit_le("source_asn"),
        "client_version": _fit_le("client_version"),
        "protocol": _fit_le("protocol"),
    }
    return _transform(tr_df, maps), _transform(te_df, maps)


def _make_base_paper_estimator(mname: str, seed: int = SEED):
    """Base paper Table 2 hyperparameters."""
    if mname == "random_forest":
        return RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=4)
    if mname == "xgboost":
        return xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            reg_lambda=1.0, tree_method="hist", eval_metric="mlogloss", random_state=seed, n_jobs=4,
        )
    if mname == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            class_weight="balanced", random_state=seed, n_jobs=4, verbose=-1,
        )
    if mname == "catboost":
        return CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.05, bootstrap_type="Bernoulli", subsample=0.9,
            auto_class_weights="Balanced", random_seed=seed, thread_count=4, verbose=0,
        )
    raise ValueError(mname)


def run_step3_head_to_head(our_grid: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object], pd.DataFrame]:
    """STEP 3 & STEP 6: Head-to-head on identical test sessions + paired n=1000 bootstrap + Tier 1 & Tier 2 verdicts."""
    df_aa = load_ml_dataset("accept_any", shell_available=True)
    with open("rules/tactic_mapping.yaml", encoding="utf-8") as f:
        tactic_map = yaml.safe_load(f)["technique_to_tactic"]

    designs = {
        "rolling_accept_any": make_rolling_origin_folds(df_aa, n_blocks=5),
        "asn_accept_any": make_asn_group_folds(df_aa, n_splits=4),
    }

    adapt_df = pd.DataFrame([
        {"base_paper_feature": "hour_sin, hour_cos", "phantomgrid_analogue": "hour_sin, hour_cos", "status": "Exact match"},
        {"base_paper_feature": "GeoLocation.country_name_encoded", "phantomgrid_analogue": "source_country (train-fit LE)", "status": "Adapted (AS-registration country)"},
        {"base_paper_feature": "data.srcip_int", "phantomgrid_analogue": "source_asn (train-fit LE)", "status": "Adapted (IPs pseudonymised)"},
        {"base_paper_feature": "agent.name.encoded", "phantomgrid_analogue": "client_version (train-fit LE)", "status": "Adapted (SSH client banner)"},
        {"base_paper_feature": "rule.firedtimes", "phantomgrid_analogue": "duration_s + protocol (train-fit LE)", "status": "Adapted (no Wazuh rule count; command counts excluded to prevent leakage)"},
        {"base_paper_feature": "data.dstuser.encoded", "phantomgrid_analogue": "None (excluded)", "status": "No non-leaking analogue (username is label-rule input)"},
        {"base_paper_feature": "rule.mitre.id (target)", "phantomgrid_analogue": "Command-derived weak MITRE/behaviour labels", "status": "Adapted (7 command classes; 85,860 no-command rows outside ML)"},
    ])
    adapt_df.to_csv(OUT_DIR / "feature_adaptation_map.csv", index=False)

    rng = np.random.default_rng(SEED)
    bp_fold_rows = []
    pooled_ours: Dict[Tuple[str, str], List[pd.DataFrame]] = {}
    pooled_theirs: Dict[Tuple[str, str], List[pd.DataFrame]] = {}
    design_cls: Dict[str, int] = {}

    for dname, folds in designs.items():
        all_cls = sorted(pd.concat([te for _, _, _, te, _ in folds])["label"].unique().tolist())
        g_map = {c: i for i, c in enumerate(all_cls)}
        design_cls[dname] = len(all_cls)

        for k, tr_df, _, te_df, _ in folds:
            tr_c, fold_cls = _filter_classes(tr_df, "all_ge3_sources", tactic_map)
            if len(fold_cls) < 2:
                continue
            f_map = {c: i for i, c in enumerate(fold_cls)}
            tr_f = tr_c[tr_c["label"].isin(fold_cls)].copy()
            te_f = te_df[te_df["label"].isin(fold_cls)].copy()
            if len(te_f) == 0:
                continue

            y_tr = tr_f["label"].map(f_map).to_numpy()
            y_te_loc = te_f["label"].map(f_map).to_numpy()
            y_te_glob = te_f["label"].map(g_map).to_numpy()
            w_bal = compute_source_balanced_weights(te_f)

            # Ours
            X_tr_o, X_te_o, _ = build_feature_matrices(tr_f, te_f, feature_set="full")
            # Theirs (base-paper features + training-only random undersampling <= 500/class)
            X_tr_b, X_te_b = _build_base_paper_features(tr_f, te_f)
            u_idx = []
            for c in np.unique(y_tr):
                ci = np.where(y_tr == c)[0]
                u_idx.append(rng.choice(ci, size=min(500, len(ci)), replace=False))
            u_idx = np.sort(np.concatenate(u_idx))

            for mname in MODELS:
                clf_o = make_estimator(mname, seed=SEED)
                clf_o.fit(X_tr_o, y_tr)
                p_o = clf_o.predict_proba(X_te_o).argmax(axis=1)
                pred_o_glob = np.array([g_map[fold_cls[int(p)]] for p in p_o])
                pooled_ours.setdefault((dname, mname), []).append(pd.DataFrame({
                    "source_id": te_f["source_id"].to_numpy(), "y_true": y_te_glob, "y_pred": pred_o_glob,
                }))

                clf_b = _make_base_paper_estimator(mname, seed=SEED)
                clf_b.fit(X_tr_b[u_idx], y_tr[u_idx])
                prob_b = clf_b.predict_proba(X_te_b)
                p_b = prob_b.argmax(axis=1)
                pred_b_glob = np.array([g_map[fold_cls[int(p)]] for p in p_b])
                pooled_theirs.setdefault((dname, mname), []).append(pd.DataFrame({
                    "source_id": te_f["source_id"].to_numpy(), "y_true": y_te_glob, "y_pred": pred_b_glob,
                }))

                mr = _all_metrics(y_te_loc, p_b, prob_b, len(fold_cls), None)
                mb = _all_metrics(y_te_loc, p_b, prob_b, len(fold_cls), w_bal)
                bp_fold_rows.append({
                    "design": dname, "model": mname, "fold": k, "n_test": len(te_f),
                    "raw_macro_f1": mr["macro_f1"], "raw_balanced_accuracy": mr["balanced_accuracy"], "raw_mcc": mr["mcc"],
                    "srcbal_macro_f1": mb["macro_f1"], "srcbal_balanced_accuracy": mb["balanced_accuracy"], "srcbal_mcc": mb["mcc"],
                })

    df_bp_folds = pd.DataFrame(bp_fold_rows)
    df_bp_sum = df_bp_folds.groupby(["design", "model"])[["raw_macro_f1", "raw_balanced_accuracy", "raw_mcc", "srcbal_macro_f1", "srcbal_balanced_accuracy", "srcbal_mcc"]].agg(["mean", "std"]).reset_index()
    df_bp_sum.columns = [f"{c}_{s}" if s else c for c, s in df_bp_sum.columns]
    df_bp_sum.to_csv(OUT_DIR / "head_to_head_base_models.csv", index=False)

    # Paired source-level bootstrap (n=1000) differences: ours - theirs
    diff_rows = []
    for dname in designs:
        n_cls = design_cls[dname]
        labels = list(range(n_cls))
        for mname in MODELS:
            po = pd.concat(pooled_ours[(dname, mname)], axis=0).reset_index(drop=True)
            pt = pd.concat(pooled_theirs[(dname, mname)], axis=0).reset_index(drop=True)
            cm_ro, cm_bo = _per_source_cms(po, n_cls)
            cm_rt, cm_bt = _per_source_cms(pt, n_cls)
            n_s = len(cm_ro)
            b_rng = np.random.default_rng(SEED)
            d_raw = {"macro_f1": [], "balanced_accuracy": [], "mcc": []}
            d_bal = {"macro_f1": [], "balanced_accuracy": [], "mcc": []}
            for _ in range(1000):
                pick = b_rng.integers(0, n_s, size=n_s)
                m_ro = _metrics_from_cm(cm_ro[pick].sum(axis=0))
                m_rt = _metrics_from_cm(cm_rt[pick].sum(axis=0))
                m_bo = _metrics_from_cm(cm_bo[pick].sum(axis=0))
                m_bt = _metrics_from_cm(cm_bt[pick].sum(axis=0))
                for met in ("macro_f1", "balanced_accuracy", "mcc"):
                    d_raw[met].append(m_ro[met] - m_rt[met])
                    d_bal[met].append(m_bo[met] - m_bt[met])

            for met in ["macro_f1", "balanced_accuracy", "mcc"]:
                lo_r, hi_r = float(np.percentile(d_raw[met], 2.5)), float(np.percentile(d_raw[met], 97.5))
                lo_b, hi_b = float(np.percentile(d_bal[met], 2.5)), float(np.percentile(d_bal[met], 97.5))
                v_r = "OUTPERFORMS" if lo_r > 0 else ("UNDERPERFORMS" if hi_r < 0 else "NO SIGNIFICANT DIFFERENCE")
                v_b = "OUTPERFORMS" if lo_b > 0 else ("UNDERPERFORMS" if hi_b < 0 else "NO SIGNIFICANT DIFFERENCE")
                diff_rows.append({
                    "design": dname, "model": mname, "metric": met,
                    "raw_diff_mean": float(np.mean(d_raw[met])), "raw_ci95_lo": lo_r, "raw_ci95_hi": hi_r, "raw_verdict": v_r,
                    "srcbal_diff_mean": float(np.mean(d_bal[met])), "srcbal_ci95_lo": lo_b, "srcbal_ci95_hi": hi_b, "srcbal_verdict": v_b,
                })

    df_diffs = pd.DataFrame(diff_rows)
    df_diffs.to_csv(OUT_DIR / "tier1_paired_diffs.csv", index=False)

    # Overall Tier 1 verdict on best-per-design primary cells (macro_f1 & balanced_accuracy)
    # Use best canonical model per design (RF for rolling_accept_any, XGBoost/LightGBM for asn_accept_any)
    primary_map = {
        ("rolling_accept_any", "macro_f1"): "random_forest",
        ("rolling_accept_any", "balanced_accuracy"): "random_forest",
        ("asn_accept_any", "macro_f1"): "xgboost",
        ("asn_accept_any", "balanced_accuracy"): "lightgbm",
    }
    p_cells = []
    for (dn, mt), mn in primary_map.items():
        r = df_diffs[(df_diffs["design"] == dn) & (df_diffs["model"] == mn) & (df_diffs["metric"] == mt)].iloc[0]
        p_cells.append(r["raw_verdict"])
    if all(v == "OUTPERFORMS" for v in p_cells):
        overall = "OUTPERFORMS"
    elif any(v == "UNDERPERFORMS" for v in p_cells):
        overall = "UNDERPERFORMS"
    elif any(v == "OUTPERFORMS" for v in p_cells):
        overall = "MIXED"
    else:
        overall = "NOT DEMONSTRATED"

    verdict_obj = {"primary_cells_raw": dict(zip([f"{d}:{m}" for d, m in primary_map], p_cells)), "overall_tier1_verdict": overall}
    with open(OUT_DIR / "tier1_verdict.json", "w", encoding="utf-8") as f:
        json.dump(verdict_obj, f, indent=2)

    # Tier 2 informational table (published ranges from base_paper_reference.csv, NEVER labeled 'outperforms')
    ref = pd.read_csv(OUT_DIR / "base_paper_reference.csv")
    sup_ref = ref[ref["section"] == "supervised"]
    t2_rows = []
    for m_disp, m_key in [("Random Forest", "random_forest"), ("XGBoost", "xgboost"), ("LightGBM", "lightgbm"), ("CatBoost", "catboost")]:
        for met in ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]:
            sub_ref = sup_ref[(sup_ref["model_or_scenario"] == m_disp) & (sup_ref["metric"] == met)]
            bp_lo, bp_hi = float(sub_ref["value"].min()), float(sub_ref["value"].max())
            for dn in ["rolling_accept_any", "asn_accept_any"]:
                row_our = our_grid[(our_grid["design"] == dn) & (our_grid["class_set"] == "all_ge3_sources") & (our_grid["model"] == m_key)].iloc[0]
                ci_lo, ci_hi = float(row_our[f"raw_{met}_ci95_lo"]), float(row_our[f"raw_{met}_ci95_hi"])
                pos = "ABOVE" if ci_lo > bp_hi else ("BELOW" if ci_hi < bp_lo else "WITHIN")
                t2_rows.append({
                    "design": dn, "model": m_disp, "metric": met,
                    "our_raw_mean": float(row_our[f"raw_{met}_mean"]),
                    "our_raw_ci95": f"[{ci_lo:.4f}, {hi:.4f}]" if (hi := ci_hi) is not None else "",
                    "base_paper_range": f"[{bp_lo:.4f}, {bp_hi:.4f}]",
                    "ci_position": pos,
                    "comparability": "NOT COMPARABLE (different dataset, labels, n_classes, and protocol)",
                })
    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(OUT_DIR / "tier2_informational.csv", index=False)
    return df_bp_sum, df_diffs, verdict_obj, df_t2


def run_step4_clustering_replay() -> pd.DataFrame:
    """STEP 4(a): Replay base paper's 5 clustering scenarios on 6,000 stratified sessions (3 equal periods)."""
    df_aa = load_ml_dataset("accept_any", shell_available=True).sort_values("start_time").reset_index(drop=True)
    # 3 equal time periods, 2,000 each
    n = len(df_aa)
    p_len = n // 3
    rng = np.random.default_rng(SEED)
    parts = [df_aa.iloc[i * p_len:(i + 1) * p_len if i < 2 else n].sample(n=2000, random_state=SEED + i) for i in range(3)]
    samp = pd.concat(parts, axis=0).reset_index(drop=True)

    scenarios = {
        "S1_Comprehensive": (["hour_sin", "hour_cos", "duration_s"], ["client_version", "source_country", "protocol"]),
        "S2_Temporal_Patterns": (["hour_sin", "hour_cos", "duration_s"], ["source_asn"]),
        "S3_Infrastructure_Focus": ([], ["client_version", "source_country", "hassh"]),
        "S4_Victim_Targeting": ([], ["protocol", "source_country"]),
        "S5_Time_Agent_Corr": (["hour_sin", "hour_cos"], ["client_version", "hassh"]),
    }

    pd.DataFrame([
        {"scenario": k, "num_cols": ",".join(v[0]), "cat_cols": ",".join(v[1])}
        for k, v in scenarios.items()
    ]).to_csv(OUT_DIR / "clustering_scenario_map.csv", index=False)

    rows = []
    for sname, (num_c, cat_c) in scenarios.items():
        mats = []
        if num_c:
            mats.append(StandardScaler().fit_transform(samp[num_c].fillna(0.0).to_numpy(dtype=np.float64)))
        if cat_c:
            ohe = OneHotEncoder(max_categories=25, handle_unknown="infrequent_if_exist", sparse_output=False)
            mats.append(ohe.fit_transform(samp[cat_c].fillna("MISSING").astype(str)))
        X_s = np.hstack(mats).astype(np.float64)

        # Elbow K selection over [5, 10, 15, 20, 30, 40, 50]
        ks = [5, 10, 15, 20, 30, 40, 50]
        inertias = [KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(X_s).inertia_ for k in ks]
        # Simple max-curvature / second-difference elbow
        diffs2 = np.diff(inertias, n=2)
        k_elbow = ks[int(np.argmax(diffs2)) + 1] if len(diffs2) > 0 else 15

        for mname, fn in [
            ("KMeans_K40", lambda e: KMeans(n_clusters=40, n_init=10, random_state=SEED).fit_predict(e)),
            (f"KMeans_Elbow_K{k_elbow}", lambda e, ke=k_elbow: KMeans(n_clusters=ke, n_init=10, random_state=SEED).fit_predict(e)),
            ("HDBSCAN_base_params", lambda e: hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5, metric="euclidean", cluster_selection_method="eom").fit_predict(e)),
        ]:
            t0 = time.perf_counter()
            lbls = fn(X_s)
            rt = time.perf_counter() - t0
            nn = lbls != -1
            n_cl = len(set(lbls[nn]))
            sil_nn = float(silhouette_score(X_s[nn], lbls[nn])) if n_cl >= 2 and nn.sum() > n_cl else float("nan")
            sil_all = float(silhouette_score(X_s, lbls)) if len(set(lbls)) >= 2 else float("nan")
            dbcv = float("nan")
            if n_cl >= 2 and nn.sum() > n_cl:
                try:
                    vals, cnts = np.unique(lbls[nn], return_counts=True)
                    keep = set(vals[cnts >= 2])
                    mdb = np.isin(lbls, list(keep))
                    if len(keep) >= 2 and mdb.sum() > len(keep):
                        _, remap = np.unique(lbls[mdb], return_inverse=True)
                        dbcv = float(validity_index(X_s[mdb], remap))
                except Exception:
                    dbcv = float("nan")
            aris = []
            for _ in range(20):
                bi = rng.choice(len(X_s), size=int(0.8 * len(X_s)), replace=False)
                aris.append(float(adjusted_rand_score(lbls[bi], fn(X_s[bi]))))
            rows.append({
                "scenario": sname, "method": mname, "n_samples": len(X_s),
                "n_clusters": n_cl, "noise_ratio": float((~nn).mean()),
                "sil_non_noise": sil_nn, "sil_noise_inclusive": sil_all,
                "dbcv_non_noise": dbcv, "bootstrap_ari_mean": float(np.mean(aris)),
                "runtime_s": rt,
            })
    df_c = pd.DataFrame(rows)
    df_c.to_csv(OUT_DIR / "clustering_scenario_replay.csv", index=False)
    return df_c


def write_step5_limitations() -> pd.DataFrame:
    """STEP 5: Limitations coverage matrix against base paper Sec 6.5, Sec 7.2, and our review."""
    rows = [
        {"source": "Base Paper Sec 6.5", "item": "IP-to-location accuracy / AS reputation", "status": "Covered", "evidence_file": "results/ablations/geo_sensitivity.csv", "caveat": "Explicitly quantified AS-registration country vs ASN ablation."},
        {"source": "Base Paper Sec 6.5", "item": "Dynamic feature cardinality (embeddings)", "status": "Partly", "evidence_file": "src/features.py", "caveat": "Used frequency + rare grouping + UMAP 5D; did not train Word2Vec/Transformer log embeddings."},
        {"source": "Base Paper Sec 6.5", "item": "Class imbalance & random undersampling optimism", "status": "Covered", "evidence_file": "results/base_protocol_replay/ablation_ladder.csv", "caveat": "Test set never resampled; quantified undersampling inflation (0.972 -> 0.737)."},
        {"source": "Base Paper Sec 7.2", "item": "Transition to real-time streaming", "status": "Not covered", "evidence_file": "NA (offline batch pipeline)", "caveat": "All evaluation is offline batch replay."},
        {"source": "Base Paper Sec 7.2", "item": "Automated model selection", "status": "Partly", "evidence_file": "results/cascade/calibration_summary.csv", "caveat": "Calibrator and tau selected on val; classifier family compared across folds."},
        {"source": "Base Paper Sec 7.2", "item": "Cascaded pipeline integration (confidence gate -> HDBSCAN)", "status": "Covered", "evidence_file": "results/cascade/cascade_tau_sweep.csv", "caveat": "Non-degenerate on root_only_fallback; degenerate at tau=0.30 on accept_any."},
        {"source": "Base Paper Sec 7.2", "item": "Explainable AI (SHAP + LLM)", "status": "Covered", "evidence_file": "results/explain/shap_global_importance.csv", "caveat": "TreeExplainer SHAP across folds; LLM reply router hit Groq rate limits on 2nd run."},
        {"source": "Base Paper Sec 7.2", "item": "Advanced Transformer log embeddings", "status": "Not covered", "evidence_file": "NA", "caveat": "Tabular + UMAP embeddings used instead."},
        {"source": "Base Paper Sec 7.2", "item": "STIX 2.1 bundle export", "status": "Covered", "evidence_file": "results/stix/summary_bundle.json", "caveat": "20 cluster bundles + summary bundle validated with stix2-validator."},
        {"source": "Our Review", "item": "Source/temporal leakage in random splits", "status": "Covered", "evidence_file": "results/splits/splits_summary.json", "caveat": "Enforced zero source overlap + rolling-origin & ASN-grouped folds."},
        {"source": "Our Review", "item": "Label-feature circularity", "status": "Covered", "evidence_file": "tests/test_features.py", "caveat": "Empty intersection between model inputs and label-rule inputs."},
        {"source": "Our Review", "item": "Missing MCC, PR-AUC, and source-level CIs", "status": "Covered", "evidence_file": "results/base_paper_comparison/our_full_metric_grid.csv", "caveat": "Reported all 6 metrics + 200/1000-resample source bootstrap CIs."},
    ]
    df_lim = pd.DataFrame(rows)
    df_lim.to_csv(OUT_DIR / "limitations_coverage.csv", index=False)
    return df_lim


def run_all() -> Dict[str, object]:
    our_grid, _, our_lat = run_step2_full_grid()
    bp_sum, diffs, verdict, tier2 = run_step3_head_to_head(our_grid)
    clust = run_step4_clustering_replay()
    lim = write_step5_limitations()
    return {
        "our_grid_rows": len(our_grid),
        "head_to_head_rows": len(bp_sum),
        "paired_diff_rows": len(diffs),
        "tier1_verdict": verdict,
        "tier2_rows": len(tier2),
        "clustering_rows": len(clust),
        "limitations_rows": len(lim),
        "latency_rows": len(our_lat),
    }


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2))
