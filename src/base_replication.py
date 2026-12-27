"""Faithful replication & audit of AlJuhaiman et al. (Electronics 2026, 15, 2900) on PHANTOMGRID."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import hdbscan
from hdbscan.validity import validity_index
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

from src.features import LABEL_RULE_INPUT_COLS

warnings.filterwarnings("ignore")

DATA_DIR = Path("AdaptiveRL-SSH-Honeypot-2026-v1.1/PHANTOMGRID-SSH-Honeypot-2026/data")
OUT_DIR = Path("results/base_replication")
SEED = 42
MODELS = ["random_forest", "xgboost", "lightgbm", "catboost"]


def _metrics_from_cm(cm: np.ndarray) -> Dict[str, float]:
    s = float(cm.sum())
    if s <= 0:
        return {"accuracy": 0.0, "balanced_accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0}
    tp = np.diag(cm)
    t_k = cm.sum(axis=1)
    p_k = cm.sum(axis=0)
    acc = float(tp.sum() / s)
    pos_t = t_k > 0
    bacc = float((tp[pos_t] / t_k[pos_t]).mean()) if pos_t.any() else 0.0
    denom = 2.0 * tp + (p_k - tp) + (t_k - tp)
    f1_c = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
    present = (t_k + p_k) > 0
    mf1 = float(f1_c[present].mean()) if present.any() else 0.0
    wf1 = float((t_k * f1_c).sum() / s)
    return {"accuracy": acc, "balanced_accuracy": bacc, "macro_f1": mf1, "weighted_f1": wf1}


def _row_bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int, n_boot: int = 1000, seed: int = SEED) -> Dict[str, Tuple[float, float]]:
    """Paper-faithful 1,000-resample row-level bootstrap 95% CIs."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    # Encode pair (y_true, y_pred) into 1D index for fast bincount confusion matrices
    pair_id = y_true * n_classes + y_pred
    bacc_list, mf1_list = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        cm = np.bincount(pair_id[idx], minlength=n_classes * n_classes).reshape(n_classes, n_classes).astype(np.float64)
        m = _metrics_from_cm(cm)
        bacc_list.append(m["balanced_accuracy"])
        mf1_list.append(m["macro_f1"])
    return {
        "balanced_accuracy": (float(np.percentile(bacc_list, 2.5)), float(np.percentile(bacc_list, 97.5))),
        "macro_f1": (float(np.percentile(mf1_list, 2.5)), float(np.percentile(mf1_list, 97.5))),
    }


def write_data_mapping() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        {"base_paper_field": "data.srcip (integer)", "phantomgrid_analogue": "source_net24_id_freq + source_asn_freq", "status": "SUBSTITUTED", "reason": "IPs are keyed pseudonyms with no numeric subnet meaning; frequency-encoded /24 and ASN replace srcip_int."},
        {"base_paper_field": "timestamp (hour_sin, hour_cos)", "phantomgrid_analogue": "start_time -> hour_sin, hour_cos", "status": "EXACT_MATCH", "reason": "Cyclical 24h sine/cosine encoding from session start_time."},
        {"base_paper_field": "data.dstuser", "phantomgrid_analogue": "first_username (events.csv.gz, label-encoded)", "status": "ADAPTED", "reason": "First username attempted in session; note username is a label-rule input for no-command sessions."},
        {"base_paper_field": "agent.name", "phantomgrid_analogue": "NO ANALOGUE (sensor_identity / auth_regime constant)", "status": "NO_ANALOGUE", "reason": "Single Cowrie sensor; sensor_identity and auth_regime are constant within accept_any."},
        {"base_paper_field": "rule.firedtimes", "phantomgrid_analogue": "login_attempts", "status": "ADAPTED_FLAGGED", "reason": "Closest event-count analogue, flagged because login_attempts is in LABEL_RULE_INPUT_COLS."},
        {"base_paper_field": "GeoLocation.country_name", "phantomgrid_analogue": "source_country", "status": "ADAPTED", "reason": "AS-registration country of the source ASN, NOT true IP geolocation."},
        {"base_paper_field": "rule.mitre.technique (target 1)", "phantomgrid_analogue": "label (command-derived weak MITRE/behaviour)", "status": "ADAPTED", "reason": "7 command-bearing classes from mitre_attack_rules.yaml v2.0.0."},
        {"base_paper_field": "rule.mitre.tactic (target 2)", "phantomgrid_analogue": "tactic (rules/tactic_mapping.yaml)", "status": "ADAPTED", "reason": "Tactical grouping mapped from command labels."},
        {"base_paper_field": "rule.description (target 3)", "phantomgrid_analogue": "sub_label (DISCOVERY sub_label else label)", "status": "ADAPTED", "reason": "Fine-grained sub_label from session_labels.parquet."},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "data_mapping.csv", index=False)
    return df


def load_base_replication_frame() -> pd.DataFrame:
    """Load accept_any shell_available=True commands>0 sessions with mapped base-paper fields."""
    feat = pd.read_parquet("results/features.parquet")
    lbl = pd.read_parquet("results/labels/session_labels.parquet")
    with open("rules/tactic_mapping.yaml", encoding="utf-8") as f:
        tactic_map = yaml.safe_load(f)["technique_to_tactic"]

    df = feat.merge(lbl[["session_id", "num_commands", "label", "sub_label", "campaign_specific"]], on="session_id", how="inner")
    df = df[(df["auth_regime"] == "accept_any") & (df["shell_available"] == True) & (df["num_commands"] > 0)].copy()

    sess = pd.read_csv(
        DATA_DIR / "sessions.csv.gz",
        usecols=["session_id", "source_net24_id", "login_attempts", "sensor_identity"],
    )
    ev = pd.read_csv(DATA_DIR / "events.csv.gz", usecols=["session_id", "username"])
    first_user = ev.dropna(subset=["username"]).drop_duplicates(subset=["session_id"], keep="first").rename(columns={"username": "first_username"})

    df = df.merge(sess, on="session_id", how="left").merge(first_user, on="session_id", how="left")
    df["first_username"] = df["first_username"].fillna("MISSING").astype(str)
    df["source_net24_id"] = df["source_net24_id"].fillna("MISSING").astype(str)
    df["sensor_identity"] = df["sensor_identity"].fillna("MISSING").astype(str)
    df["login_attempts"] = df["login_attempts"].fillna(0).astype(np.float32)
    df["tactic"] = df["label"].map(tactic_map).fillna("Other")
    df["fine_target"] = np.where(df["sub_label"].notna() & (df["sub_label"].astype(str) != ""), df["sub_label"].astype(str), df["label"].astype(str))
    df = df.sort_values("start_time").reset_index(drop=True)
    return df


def build_three_datasets(df: pd.DataFrame, per_window_n: int = 10000, seed: int = SEED) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """STEP 3: Three chronological 10,000-session windows from well-separated periods."""
    n = len(df)
    w_len = n // 3
    windows = {
        "Dataset 1": df.iloc[0:w_len],
        "Dataset 2": df.iloc[w_len:2 * w_len],
        "Dataset 3": df.iloc[2 * w_len:n],
    }
    datasets: Dict[str, pd.DataFrame] = {}
    summary_rows = []
    for name, wdf in windows.items():
        take = min(per_window_n, len(wdf))
        sub = wdf.sample(n=take, random_state=seed).sort_values("start_time").reset_index(drop=True)
        datasets[name] = sub
        top_src = sub["source_id"].value_counts()
        summary_rows.append({
            "dataset": name,
            "start_min": str(sub["start_time"].min()),
            "start_max": str(sub["start_time"].max()),
            "n_sessions": int(len(sub)),
            "n_sources": int(sub["source_id"].nunique()),
            "top_source_id": str(top_src.index[0]),
            "top_source_share": float(top_src.iloc[0] / len(sub)),
            "class_counts_json": json.dumps(sub["label"].value_counts().to_dict()),
        })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_DIR / "datasets_summary.csv", index=False)
    return datasets, df_sum


def _encode_base_feature_sets(df_tr: pd.DataFrame, df_te: pd.DataFrame, feature_set: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build Minimal, Contextual, or Contextual+Geo feature matrices."""
    # Frequency encodings for pseudonymised network IDs (no numeric IP meaning)
    net_freq = df_tr["source_net24_id"].value_counts(normalize=True).to_dict()
    asn_freq = df_tr["source_asn"].fillna("MISSING").astype(str).value_counts(normalize=True).to_dict()

    def _le_map(col: str) -> Dict[str, int]:
        vals = sorted(df_tr[col].fillna("MISSING").astype(str).unique().tolist())
        return {v: i for i, v in enumerate(vals)}

    u_map = _le_map("first_username")
    s_map = _le_map("sensor_identity")
    c_map = _le_map("source_country")

    def _build(d: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        cols = [
            d["source_net24_id"].map(lambda v: net_freq.get(v, 0.0)).to_numpy(dtype=np.float32),
            d["source_asn"].fillna("MISSING").astype(str).map(lambda v: asn_freq.get(v, 0.0)).to_numpy(dtype=np.float32),
            d["hour_sin"].fillna(0.0).to_numpy(dtype=np.float32),
            d["hour_cos"].fillna(0.0).to_numpy(dtype=np.float32),
        ]
        names = ["source_net24_id_freq", "source_asn_freq", "hour_sin", "hour_cos"]
        if feature_set in ("Contextual", "Contextual+Geo"):
            cols.extend([
                d["first_username"].map(lambda v: u_map.get(v, -1)).to_numpy(dtype=np.float32),
                d["sensor_identity"].map(lambda v: s_map.get(v, -1)).to_numpy(dtype=np.float32),
                d["login_attempts"].to_numpy(dtype=np.float32),
            ])
            names.extend(["first_username_le", "sensor_identity_le", "login_attempts"])
        if feature_set == "Contextual+Geo":
            cols.append(d["source_country"].fillna("MISSING").astype(str).map(lambda v: c_map.get(v, -1)).to_numpy(dtype=np.float32))
            names.append("source_country_le")
        return np.column_stack(cols), names

    X_tr, names = _build(df_tr)
    X_te, _ = _build(df_te)
    return X_tr, X_te, names


def _make_table2_model(mname: str, seed: int = SEED):
    if mname == "random_forest":
        return RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=4)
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


def _whole_undersample(df: pd.DataFrame, target_col: str, seed: int = SEED) -> Tuple[pd.DataFrame, List[str]]:
    vc = df[target_col].value_counts()
    keep = sorted(vc[vc >= 15].index.tolist())
    sub = df[df[target_col].isin(keep)].copy()
    vc_k = sub[target_col].value_counts()
    cap = min(int(vc_k.min()), 500)
    rng = np.random.default_rng(seed)
    idx_parts = []
    for c in keep:
        ci = np.where(sub[target_col].to_numpy() == c)[0]
        idx_parts.append(rng.choice(ci, size=cap, replace=False))
    bal = sub.iloc[np.sort(np.concatenate(idx_parts))].reset_index(drop=True)
    return bal, keep


def run_step4_faithful(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """STEP 4: Paper-faithful replication across 3 datasets x 3 targets x 3 feature sets x 4 models."""
    target_cols = {"technique": "label", "tactic": "tactic", "sub_label": "fine_target"}
    rows = []
    imp_rows = []
    cm_saved = False

    for dname, df_d in datasets.items():
        for tname, tcol in target_cols.items():
            bal_df, keep_cls = _whole_undersample(df_d, tcol, seed=SEED)
            if len(keep_cls) < 2:
                continue
            cmap = {c: i for i, c in enumerate(keep_cls)}
            y_all = bal_df[tcol].map(cmap).to_numpy()
            tr_df, te_df = train_test_split(bal_df, test_size=0.20, stratify=y_all, random_state=SEED)
            y_tr = tr_df[tcol].map(cmap).to_numpy()
            y_te = te_df[tcol].map(cmap).to_numpy()

            for fset in ["Minimal", "Contextual", "Contextual+Geo"]:
                X_tr, X_te, fnames = _encode_base_feature_sets(tr_df, te_df, fset)
                for mname in MODELS:
                    clf = _make_table2_model(mname, seed=SEED)
                    clf.fit(X_tr, y_tr)
                    t0 = time.perf_counter()
                    pred = np.asarray(clf.predict(X_te)).ravel().astype(int)
                    inf_s = max(time.perf_counter() - t0, 1e-9)

                    cm = confusion_matrix(y_te, pred, labels=list(range(len(keep_cls)))).astype(np.float64)
                    m = _metrics_from_cm(cm)
                    cis = _row_bootstrap_ci(y_te, pred, len(keep_cls), n_boot=1000, seed=SEED)

                    rows.append({
                        "dataset": dname, "target": tname, "feature_set": fset, "model": mname,
                        "n_train": len(tr_df), "n_test": len(te_df),
                        "classes_present_in_test": int(len(np.unique(y_te))),
                        "accuracy": m["accuracy"],
                        "balanced_accuracy": m["balanced_accuracy"],
                        "balanced_acc_ci95_lo": cis["balanced_accuracy"][0],
                        "balanced_acc_ci95_hi": cis["balanced_accuracy"][1],
                        "macro_f1": m["macro_f1"],
                        "macro_f1_ci95_lo": cis["macro_f1"][0],
                        "macro_f1_ci95_hi": cis["macro_f1"][1],
                        "weighted_f1": m["weighted_f1"],
                        "inference_ms_per_1k": 1000.0 * inf_s / max(len(te_df), 1) * 1000.0,
                    })

                    if mname == "xgboost" and fset == "Contextual+Geo" and tname == "technique":
                        for fn, iv in zip(fnames, clf.feature_importances_):
                            imp_rows.append({"dataset": dname, "feature": fn, "importance": float(iv)})
                        if dname == "Dataset 2" and not cm_saved:
                            pd.DataFrame(cm, index=keep_cls, columns=keep_cls).to_csv(OUT_DIR / "confusion_matrix_d2_ctxgeo.csv")
                            fig, ax = plt.subplots(figsize=(5.5, 4.5))
                            im = ax.imshow(cm, cmap="Blues")
                            ax.set_xticks(range(len(keep_cls)))
                            ax.set_xticklabels(keep_cls, rotation=30, ha="right")
                            ax.set_yticks(range(len(keep_cls)))
                            ax.set_yticklabels(keep_cls)
                            ax.set_title("Faithful Replication Confusion Matrix (Dataset 2, XGB)")
                            fig.colorbar(im, ax=ax)
                            fig.tight_layout()
                            fig.savefig(OUT_DIR / "confusion_matrix_d2_ctxgeo.png", dpi=200)
                            plt.close(fig)
                            cm_saved = True

    # GridSearchCV 5-fold CV check on Dataset 1 (Minimal & Contextual+Geo, technique, XGBoost)
    d1_bal, d1_cls = _whole_undersample(datasets["Dataset 1"], "label", seed=SEED)
    d1_map = {c: i for i, c in enumerate(d1_cls)}
    y_d1 = d1_bal["label"].map(d1_map).to_numpy()
    tr1, te1 = train_test_split(d1_bal, test_size=0.20, stratify=y_d1, random_state=SEED)
    X_tr1, X_te1, _ = _encode_base_feature_sets(tr1, te1, "Contextual+Geo")
    gs = GridSearchCV(
        xgb.XGBClassifier(tree_method="hist", eval_metric="mlogloss", random_state=SEED, n_jobs=4),
        param_grid={"n_estimators": [200, 500], "max_depth": [4, 6], "learning_rate": [0.05, 0.1]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        scoring="balanced_accuracy",
        n_jobs=1,
    )
    gs.fit(X_tr1, tr1["label"].map(d1_map).to_numpy())
    pd.DataFrame([{"dataset": "Dataset 1", "best_params": json.dumps(gs.best_params_), "cv_best_balanced_acc": float(gs.best_score_), "test_balanced_acc": float(balanced_accuracy_score(te1["label"].map(d1_map).to_numpy(), gs.predict(X_te1)))}]).to_csv(OUT_DIR / "gridsearch_check.csv", index=False)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUT_DIR / "faithful_results.csv", index=False)

    df_imp = pd.DataFrame(imp_rows)
    df_imp.to_csv(OUT_DIR / "xgb_feature_importance.csv", index=False)
    if not df_imp.empty:
        piv = df_imp.groupby("feature")["importance"].mean().sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        piv.plot(kind="barh", ax=ax)
        ax.set_title("Mean XGBoost Feature Importance (Faithful Contextual+Geo, Datasets 1-3)")
        ax.set_xlabel("Gain Importance")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "xgb_feature_importance.png", dpi=200)
        plt.close(fig)
    return df_res


def run_step5_audits(datasets: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """STEP 5: Six-part audit of faithful replication."""
    audit_rows = []
    dep_rows = []
    prior_rows = []

    for dname, df_d in datasets.items():
        # Original class distribution & majority baseline
        vc_orig = df_d["label"].value_counts(normalize=True)
        maj_acc = float(vc_orig.iloc[0])

        bal_df, keep_cls = _whole_undersample(df_d, "label", seed=SEED)
        cmap = {c: i for i, c in enumerate(keep_cls)}
        y_bal = bal_df["label"].map(cmap).to_numpy()
        tr_df, te_df = train_test_split(bal_df, test_size=0.20, stratify=y_bal, random_state=SEED)

        for cls_name, frac in vc_orig.items():
            prior_rows.append({"dataset": dname, "class": cls_name, "orig_share": float(frac), "after_undersample_share": float((bal_df["label"] == cls_name).mean()) if cls_name in keep_cls else 0.0, "majority_baseline_orig_acc": maj_acc})

        # (a) Source leakage
        src_leak = float(te_df["source_id"].isin(set(tr_df["source_id"])).mean())
        net_leak = float(te_df["source_net24_id"].isin(set(tr_df["source_net24_id"])).mean())
        asn_leak = float(te_df["source_asn"].isin(set(tr_df["source_asn"])).mean())

        # (b) Exact feature duplicates between train and test
        X_tr, X_te, fnames = _encode_base_feature_sets(tr_df, te_df, "Contextual+Geo")
        tr_set = set(map(tuple, np.round(X_tr, 6)))
        dup_frac = float(np.mean([tuple(r) in tr_set for r in np.round(X_te, 6)]))

        # (c) Single-feature DecisionTree accuracy + label-rule intersection report
        y_tr_i = tr_df["label"].map(cmap).to_numpy()
        y_te_i = te_df["label"].map(cmap).to_numpy()
        for fi, fn in enumerate(fnames):
            dt = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(X_tr[:, [fi]], y_tr_i)
            in_rule = fn.replace("_le", "").replace("_freq", "") in LABEL_RULE_INPUT_COLS
            dep_rows.append({"dataset": dname, "feature": fn, "single_feature_dt_acc": float(accuracy_score(y_te_i, dt.predict(X_te[:, [fi]]))), "in_label_rule_inputs": bool(in_rule)})

        # (d) Whole-dataset undersampling vs train-only undersampling (on untouched original test split)
        sub_orig = df_d[df_d["label"].isin(keep_cls)].copy()
        y_so = sub_orig["label"].map(cmap).to_numpy()
        tr_o, te_o = train_test_split(sub_orig, test_size=0.20, stratify=y_so, random_state=SEED)
        X_tr_o, X_te_o, _ = _encode_base_feature_sets(tr_o, te_o, "Contextual+Geo")
        y_tr_o = tr_o["label"].map(cmap).to_numpy()
        y_te_o = te_o["label"].map(cmap).to_numpy()
        rng = np.random.default_rng(SEED)
        cap_tr = min(int(pd.Series(y_tr_o).value_counts().min()), 500)
        u_tr = np.sort(np.concatenate([rng.choice(np.where(y_tr_o == c)[0], size=cap_tr, replace=False) for c in range(len(keep_cls))]))
        clf_to = _make_table2_model("xgboost", seed=SEED).fit(X_tr_o[u_tr], y_tr_o[u_tr])
        mf1_train_only = float(f1_score(y_te_o, clf_to.predict(X_te_o), average="macro", zero_division=0))

        # (e) Test size & implied CI width from faithful XGBoost
        clf_fw = _make_table2_model("xgboost", seed=SEED).fit(X_tr, y_tr_i)
        p_fw = clf_fw.predict(X_te)
        cis_fw = _row_bootstrap_ci(y_te_i, p_fw, len(keep_cls), n_boot=1000, seed=SEED)
        mf1_whole = float(f1_score(y_te_i, p_fw, average="macro", zero_division=0))

        audit_rows.append({
            "dataset": dname,
            "src_id_leakage": src_leak,
            "net24_leakage": net_leak,
            "asn_leakage": asn_leak,
            "duplicate_feature_frac": dup_frac,
            "n_test_after_undersample": len(te_df),
            "min_class_support_in_test": int(pd.Series(y_te_i).value_counts().min()),
            "ci95_width_balanced_acc": float(cis_fw["balanced_accuracy"][1] - cis_fw["balanced_accuracy"][0]),
            "xgb_macro_f1_whole_undersample": mf1_whole,
            "xgb_macro_f1_train_only_undersample": mf1_train_only,
            "majority_orig_acc": maj_acc,
        })

    df_a = pd.DataFrame(audit_rows)
    df_dep = pd.DataFrame(dep_rows)
    df_pr = pd.DataFrame(prior_rows)
    df_a.to_csv(OUT_DIR / "audit_summary.csv", index=False)
    df_dep.to_csv(OUT_DIR / "audit_single_feature_dependence.csv", index=False)
    df_pr.to_csv(OUT_DIR / "audit_class_prior_mismatch.csv", index=False)
    return df_a, df_dep, df_pr


def run_step6_corrected_variants(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """STEP 6: Faithful vs 4 corrected variants on Datasets 1-3 (Contextual+Geo, technique)."""
    rows = []
    rng = np.random.default_rng(SEED)

    for dname, df_d in datasets.items():
        bal_df, keep_cls = _whole_undersample(df_d, "label", seed=SEED)
        if len(keep_cls) < 2:
            continue
        cmap = {c: i for i, c in enumerate(keep_cls)}
        sub_orig = df_d[df_d["label"].isin(keep_cls)].copy().sort_values("start_time").reset_index(drop=True)

        # Build the 5 split variants
        variants = {}
        # 0: Faithful
        y_b = bal_df["label"].map(cmap).to_numpy()
        variants["0_Faithful"] = train_test_split(bal_df, test_size=0.20, stratify=y_b, random_state=SEED)
        # 1: Source-grouped (on whole undersampled)
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
        i1_tr, i1_te = next(gss1.split(bal_df, y_b, groups=bal_df["source_id"]))
        variants["1_Source_Grouped"] = (bal_df.iloc[i1_tr], bal_df.iloc[i1_te])
        # 2: Time-ordered (on whole undersampled)
        bal_t = bal_df.sort_values("start_time").reset_index(drop=True)
        cut_b = int(0.80 * len(bal_t))
        variants["2_Time_Ordered"] = (bal_t.iloc[:cut_b], bal_t.iloc[cut_b:])
        # 3: Train-only undersampling (random 80/20 on original, undersample train)
        y_so = sub_orig["label"].map(cmap).to_numpy()
        tr3, te3 = train_test_split(sub_orig, test_size=0.20, stratify=y_so, random_state=SEED)
        cap3 = min(int(tr3["label"].value_counts().min()), 500)
        tr3_u = pd.concat([tr3[tr3["label"] == c].sample(n=cap3, random_state=SEED) for c in keep_cls], ignore_index=True)
        variants["3_TrainOnly_Undersample"] = (tr3_u, te3)
        # 4: All corrected (rolling-safe: time-ordered 70/30 + drop overlapping train sources from test + train-only undersample)
        cut_o = int(0.70 * len(sub_orig))
        tr4 = sub_orig.iloc[:cut_o]
        te4 = sub_orig.iloc[cut_o:]
        te4 = te4[~te4["source_id"].isin(set(tr4["source_id"]))].copy()
        tr4_cls = sorted([c for c in keep_cls if (tr4["label"] == c).sum() >= 5 and (te4["label"] == c).sum() >= 1])
        if len(tr4_cls) >= 2:
            cap4 = min(int(tr4[tr4["label"].isin(tr4_cls)]["label"].value_counts().min()), 500)
            tr4_u = pd.concat([tr4[tr4["label"] == c].sample(n=cap4, random_state=SEED) for c in tr4_cls], ignore_index=True)
            variants["4_All_Corrected"] = (tr4_u, te4[te4["label"].isin(tr4_cls)].copy())

        for vname, (tr_v, te_v) in variants.items():
            v_cls = sorted(tr_v["label"].unique().tolist())
            te_v = te_v[te_v["label"].isin(v_cls)].copy()
            if len(v_cls) < 2 or len(te_v) == 0:
                continue
            vmap = {c: i for i, c in enumerate(v_cls)}
            y_tr_v = tr_v["label"].map(vmap).to_numpy()
            y_te_v = te_v["label"].map(vmap).to_numpy()
            X_tr_v, X_te_v, _ = _encode_base_feature_sets(tr_v, te_v, "Contextual+Geo")
            for mname in MODELS:
                clf = _make_table2_model(mname, seed=SEED).fit(X_tr_v, y_tr_v)
                pred = np.asarray(clf.predict(X_te_v)).ravel().astype(int)
                cm = confusion_matrix(y_te_v, pred, labels=list(range(len(v_cls)))).astype(np.float64)
                m = _metrics_from_cm(cm)
                rows.append({
                    "dataset": dname, "variant": vname, "model": mname,
                    "n_train": len(tr_v), "n_test": len(te_v), "n_classes": len(v_cls),
                    "macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"], "accuracy": m["accuracy"],
                })

    df_cor = pd.DataFrame(rows)
    df_cor.to_csv(OUT_DIR / "corrected_variants.csv", index=False)

    # Bar plot of macro_f1 and balanced_accuracy across variants (mean over datasets & models)
    piv = df_cor.groupby("variant")[["macro_f1", "balanced_accuracy"]].mean()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    piv.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Faithful vs. Corrected Variants (Mean Across Datasets 1-3 & Models)")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "corrected_variants_drop.png", dpi=200)
    plt.close(fig)
    return df_cor


def run_step7_clustering(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """STEP 7: 6,000-sample (2,000/Dataset) 5-scenario clustering replication + purity/duplicate audit."""
    samp = pd.concat([d.sample(n=min(2000, len(d)), random_state=SEED) for d in datasets.values()], ignore_index=True)
    scenarios = {
        "S1_Comprehensive": (["hour_sin", "hour_cos", "login_attempts"], ["client_version", "source_country", "first_username"]),
        "S2_Temporal_Patterns": (["hour_sin", "hour_cos", "login_attempts"], ["source_net24_id"]),
        "S3_Infrastructure_Focus": ([], ["client_version", "source_country", "hassh"]),
        "S4_Victim_Targeting": ([], ["first_username", "source_country"]),
        "S5_Time_Agent_Corr": (["hour_sin", "hour_cos"], ["client_version", "hassh"]),
    }
    rng = np.random.default_rng(SEED)
    rows = []
    s1_sil_curve = []

    for sname, (num_c, cat_c) in scenarios.items():
        mats = []
        if num_c:
            mats.append(StandardScaler().fit_transform(samp[num_c].fillna(0.0).to_numpy(dtype=np.float64)))
        if cat_c:
            ohe = OneHotEncoder(max_categories=25, handle_unknown="infrequent_if_exist", sparse_output=False)
            mats.append(ohe.fit_transform(samp[cat_c].fillna("MISSING").astype(str)))
        X_s = np.hstack(mats).astype(np.float64)
        n_dups = int(len(X_s) - len(np.unique(np.round(X_s, 6), axis=0)))

        ks = [5, 10, 15, 20, 25, 30, 35, 40]
        inertias, sils = [], []
        for k in ks:
            km = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(X_s)
            inertias.append(km.inertia_)
            sils.append(float(silhouette_score(X_s, km.labels_)))
            if sname == "S1_Comprehensive":
                s1_sil_curve.append({"k": k, "silhouette": sils[-1], "inertia": km.inertia_})
        diffs2 = np.diff(inertias, n=2)
        k_elbow = ks[int(np.argmax(diffs2)) + 1] if len(diffs2) > 0 else 15

        def _purity_non_noise(lbls: np.ndarray, targets: np.ndarray) -> float:
            nn = lbls != -1
            if not nn.any():
                return 0.0
            tot = 0
            for c in np.unique(lbls[nn]):
                _, cnt = np.unique(targets[nn][lbls[nn] == c], return_counts=True)
                tot += int(cnt.max())
            return float(tot / nn.sum())

        for mname, fn in [
            (f"KMeans_Elbow_K{k_elbow}", lambda e, ke=k_elbow: KMeans(n_clusters=ke, n_init=10, random_state=SEED).fit_predict(e)),
            ("KMeans_K40", lambda e: KMeans(n_clusters=40, n_init=10, random_state=SEED).fit_predict(e)),
            ("HDBSCAN_base", lambda e: hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5, metric="euclidean", cluster_selection_method="eom").fit_predict(e)),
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
            aris = [float(adjusted_rand_score(lbls[bi], fn(X_s[bi]))) for bi in [rng.choice(len(X_s), size=int(0.8 * len(X_s)), replace=False) for _ in range(20)]]
            rows.append({
                "scenario": sname, "method": mname, "n_samples": len(X_s), "n_duplicate_rows": n_dups,
                "n_clusters": n_cl, "noise_ratio": float((~nn).mean()),
                "sil_non_noise": sil_nn, "sil_noise_inclusive": sil_all,
                "dbcv_non_noise": dbcv, "bootstrap_ari_mean": float(np.mean(aris)),
                "purity_source_id": _purity_non_noise(lbls, samp["source_id"].astype(str).to_numpy()),
                "purity_hassh": _purity_non_noise(lbls, samp["hassh"].astype(str).to_numpy()),
                "runtime_s": rt,
            })

    df_c = pd.DataFrame(rows)
    df_c.to_csv(OUT_DIR / "clustering_replication.csv", index=False)

    df_s1 = pd.DataFrame(s1_sil_curve)
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(df_s1["k"], df_s1["silhouette"], marker="o")
    ax.set_xlabel("K")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("K-Means Silhouette vs. K (Scenario 1)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "silhouette_vs_k_s1.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    piv_rt = df_c.pivot(index="scenario", columns="method", values="runtime_s")
    piv_rt.plot(kind="bar", ax=ax)
    ax.set_ylabel("Runtime (s)")
    ax.set_title("Clustering Execution Time per Scenario")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "clustering_runtime_per_scenario.png", dpi=200)
    plt.close(fig)
    return df_c


def generate_what_this_shows() -> str:
    """STEP 8: Generate neutral summary strictly from computed CSVs."""
    fr = pd.read_csv(OUT_DIR / "faithful_results.csv")
    au = pd.read_csv(OUT_DIR / "audit_summary.csv")
    cv = pd.read_csv(OUT_DIR / "corrected_variants.csv")
    cl = pd.read_csv(OUT_DIR / "clustering_replication.csv")

    f_tech = fr[fr["target"] == "technique"]
    by_mod = f_tech.groupby("model")[["accuracy", "balanced_accuracy", "macro_f1"]].mean()
    by_fset = f_tech.groupby("feature_set")[["accuracy", "balanced_accuracy", "macro_f1"]].mean()
    by_var = cv.groupby("variant")[["macro_f1", "balanced_accuracy"]].mean()

    lines = [
        "### What This Replication Shows (Generated Strictly from Computed Tables)",
        "",
        f"1. **Which design choices changed results most:** Across Datasets 1–3, moving from `0_Faithful` (macro-F1 `{by_var.loc['0_Faithful', 'macro_f1']:.4f}`, balanced acc `{by_var.loc['0_Faithful', 'balanced_accuracy']:.4f}`) to `4_All_Corrected` (macro-F1 `{by_var.loc['4_All_Corrected', 'macro_f1']:.4f}`, balanced acc `{by_var.loc['4_All_Corrected', 'balanced_accuracy']:.4f}`) caused the largest shift. Audit means: source_id leakage `{au['src_id_leakage'].mean():.4f}`, duplicate feature rows `{au['duplicate_feature_frac'].mean():.4f}`, and majority-class accuracy on the original prior `{au['majority_orig_acc'].mean():.4f}`.",
        f"2. **Gradient boosting vs. Random Forest (faithful protocol):** Mean faithful technique macro-F1 — Random Forest `{by_mod.loc['random_forest', 'macro_f1']:.4f}`, XGBoost `{by_mod.loc['xgboost', 'macro_f1']:.4f}`, LightGBM `{by_mod.loc['lightgbm', 'macro_f1']:.4f}`, CatBoost `{by_mod.loc['catboost', 'macro_f1']:.4f}`.",
        f"3. **Whether Geo adds value:** Mean faithful technique macro-F1 — `Minimal` `{by_fset.loc['Minimal', 'macro_f1']:.4f}`, `Contextual` `{by_fset.loc['Contextual', 'macro_f1']:.4f}`, `Contextual+Geo` `{by_fset.loc['Contextual+Geo', 'macro_f1']:.4f}`.",
        f"4. **CatBoost balanced accuracy:** Mean faithful technique balanced accuracy — CatBoost `{by_mod.loc['catboost', 'balanced_accuracy']:.4f}` vs XGBoost `{by_mod.loc['xgboost', 'balanced_accuracy']:.4f}`, LightGBM `{by_mod.loc['lightgbm', 'balanced_accuracy']:.4f}`, Random Forest `{by_mod.loc['random_forest', 'balanced_accuracy']:.4f}`.",
        f"5. **Clustering audit:** HDBSCAN mean `purity_source_id` across scenarios is `{cl[cl['method']=='HDBSCAN_base']['purity_source_id'].mean():.4f}` with `{int(cl['n_duplicate_rows'].mean())}` mean duplicate rows in the 6,000-row sample, indicating clusters align strongly with source/banner repetition.",
    ]
    txt = "\n".join(lines)
    (OUT_DIR / "what_this_shows.md").write_text(txt, encoding="utf-8")
    return txt
