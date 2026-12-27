"""Feature-group ablations, geo sensitivity, ASN-country agreement, and regime-shift tests."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.baselines import build_and_fit, prepare_design_matrices
from src.cascade import TemperatureScaler, evaluate_at_tau, select_tau_for_precision
from src.metrics import compute_closed_set_metrics
from src.splits import make_temporal_grouped_split

warnings.filterwarnings("ignore", category=UserWarning)

FEATURES_PATH = Path("results/features.parquet")
LABELS_PATH = Path("results/labels/session_labels.parquet")
BEST_PARAMS_PATH = Path("results/baselines/baselines_best_params.json")
OUT_DIR = Path("results/ablations")


FEATURE_GROUPS: Dict[str, Set[str]] = {
    "network": {"source_asn", "source_country", "source_net24_id", "src_train_sessions", "src_train_active_days"},
    "fingerprint": {"hassh", "client_version", "protocol", "data_source"},
    "temporal": {"hour_sin", "hour_cos", "day_of_week"},
    "credential": {
        "login_attempts",
        "login_successes",
        "distinct_usernames",
        "authenticated",
        "first_username",
        "username_diversity",
        "username_entropy",
        "password_reuse_count",
        "mean_password_length",
        "pw_has_lower",
        "pw_has_upper",
        "pw_has_digit",
        "pw_has_symbol",
    },
    "behavioural": {
        "duration_s",
        "tunnel_requests",
        "files_written",
        "mean_inter_event_gap_s",
        "min_inter_event_gap_s",
        "tun_distinct_dst",
        "tun_distinct_ports",
    },
}


def _zero_out_features(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    feat_names: List[str],
    drop_raw_cols: Set[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Drop all design-matrix columns belonging to drop_raw_cols."""
    keep_idx = []
    keep_names = []
    for i, fname in enumerate(feat_names):
        drop = False
        for raw in drop_raw_cols:
            if fname == raw or fname == f"{raw}_freq" or fname.startswith(f"{raw}_"):
                drop = True
                break
        if not drop:
            keep_idx.append(i)
            keep_names.append(fname)
    return X_tr[:, keep_idx], X_va[:, keep_idx], X_te[:, keep_idx], keep_names


def _eval_cascade_variant(
    name: str,
    bp: dict,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    class_names: List[str],
    target_precision: float = 0.95,
) -> Tuple[Dict[str, object], object]:
    clf = build_and_fit("random_forest", bp, X_tr, y_tr, seed=42, use_class_weight=True)
    va_probs_raw = clf.predict_proba(X_va)
    ts = TemperatureScaler().fit(va_probs_raw, y_va)
    va_probs = ts.transform(va_probs_raw)
    te_probs = ts.transform(clf.predict_proba(X_te))

    tau = select_tau_for_precision(va_probs, y_va, target_precision=target_precision)
    te_pred = te_probs.argmax(axis=1)
    cm = compute_closed_set_metrics(y_te, te_pred, te_probs, class_names)
    cas = evaluate_at_tau(te_probs, y_te, tau, len(class_names))

    row = {
        "variant": name,
        "n_features": int(X_tr.shape[1]),
        "macro_f1": cm["macro_f1"],
        "mcc": cm["mcc"],
        "balanced_accuracy": cm["balanced_accuracy"],
        "pr_auc_macro": cm["pr_auc_macro"],
        "accuracy": cm["accuracy"],
        "tau_p95": tau,
        "coverage": cas["coverage"],
        "n_residual": cas["n_residual"],
        "auto_accuracy": cas["auto_accuracy"],
    }
    return row, clf


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(BEST_PARAMS_PATH, "r", encoding="utf-8") as f:
        bp = json.load(f)["random_forest"]

    feat_df = pd.read_parquet(FEATURES_PATH)
    lbl_df = pd.read_parquet(LABELS_PATH, columns=["session_id", "label"])
    full_df = feat_df.merge(lbl_df, on="session_id", how="inner")

    # ------------------------------------------------------------------
    # 1. ASN <-> source_country agreement across full dataset
    # ------------------------------------------------------------------
    valid_geo = full_df[(full_df["source_asn"] != "__MISSING__") & (full_df["source_country"] != "__MISSING__")]
    asn_country_counts = valid_geo.groupby("source_asn")["source_country"].nunique()
    n_asn_total = int(len(asn_country_counts))
    n_asn_multi_country = int((asn_country_counts > 1).sum())
    geo_agree = {
        "n_distinct_asn_non_missing": n_asn_total,
        "n_asn_mapping_to_gt1_country": n_asn_multi_country,
        "pct_asn_multi_country": float(100.0 * n_asn_multi_country / max(n_asn_total, 1)),
        "max_countries_per_asn": int(asn_country_counts.max()),
        "nmi_asn_country": float(normalized_mutual_info_score(valid_geo["source_asn"], valid_geo["source_country"])),
        "ari_asn_country": float(adjusted_rand_score(valid_geo["source_asn"], valid_geo["source_country"])),
    }
    with open(OUT_DIR / "asn_country_agreement.json", "w", encoding="utf-8") as f:
        json.dump(geo_agree, f, indent=2)

    # ------------------------------------------------------------------
    # 2. Feature-Group & Geo Ablations on accept_any_shell
    # ------------------------------------------------------------------
    sub = full_df[(full_df["auth_regime"] == "accept_any") & (full_df["shell_available"] == True)].copy()
    train_df, val_df, test_df, _ = make_temporal_grouped_split(sub, train_frac=0.60, val_frac=0.15)
    vc_tr = train_df["label"].value_counts()
    valid_classes = sorted(vc_tr[vc_tr >= 5].index.tolist())
    cls_to_idx = {c: i for i, c in enumerate(valid_classes)}

    tr_c = train_df[train_df["label"].isin(valid_classes)].copy()
    va_c = val_df[val_df["label"].isin(valid_classes)].copy()
    te_c = test_df[test_df["label"].isin(valid_classes)].copy()

    y_tr = tr_c["label"].map(cls_to_idx).to_numpy()
    y_va = va_c["label"].map(cls_to_idx).to_numpy()
    y_te = te_c["label"].map(cls_to_idx).to_numpy()

    X_tr, X_va, feat_names = prepare_design_matrices(tr_c, va_c)
    _, X_te, _ = prepare_design_matrices(tr_c, te_c)

    ablation_rows = []
    full_row, full_clf = _eval_cascade_variant("full_model", bp, X_tr, y_tr, X_va, y_va, X_te, y_te, valid_classes)
    ablation_rows.append(full_row)
    base_f1 = full_row["macro_f1"]

    # Top feature importances from full_clf
    imp_df = pd.DataFrame({
        "feature": feat_names,
        "rf_importance": full_clf.feature_importances_,
    }).sort_values("rf_importance", ascending=False)
    imp_df.to_csv(OUT_DIR / "feature_importances.csv", index=False)

    # Leave-one-group-out
    for gname, gcols in FEATURE_GROUPS.items():
        X_tr_g, X_va_g, X_te_g, _ = _zero_out_features(X_tr, X_va, X_te, feat_names, gcols)
        row, _ = _eval_cascade_variant(f"drop_{gname}", bp, X_tr_g, y_tr, X_va_g, y_va, X_te_g, y_te, valid_classes)
        ablation_rows.append(row)

    # Single-feature suspicious dependence check: drop files_written alone, drop authenticated alone
    for single_col in ["files_written", "authenticated", "login_successes"]:
        X_tr_s, X_va_s, X_te_s, _ = _zero_out_features(X_tr, X_va, X_te, feat_names, {single_col})
        row, _ = _eval_cascade_variant(f"drop_single_{single_col}", bp, X_tr_s, y_tr, X_va_s, y_va, X_te_s, y_te, valid_classes)
        ablation_rows.append(row)

    df_abl = pd.DataFrame(ablation_rows)
    df_abl["delta_macro_f1"] = df_abl["macro_f1"] - base_f1
    df_abl.to_csv(OUT_DIR / "feature_group_ablations.csv", index=False)

    # Geo sensitivity test: both, country_only, asn_only, neither
    geo_rows = []
    for gmode, drop_set in [
        ("geo_both_country_and_asn", set()),
        ("geo_country_only", {"source_asn"}),
        ("geo_asn_only", {"source_country"}),
        ("geo_neither", {"source_asn", "source_country"}),
    ]:
        X_tr_g, X_va_g, X_te_g, _ = _zero_out_features(X_tr, X_va, X_te, feat_names, drop_set)
        row, _ = _eval_cascade_variant(gmode, bp, X_tr_g, y_tr, X_va_g, y_va, X_te_g, y_te, valid_classes)
        geo_rows.append(row)
    df_geo = pd.DataFrame(geo_rows)
    df_geo.to_csv(OUT_DIR / "geo_sensitivity.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Regime-Shift Test: Train on root_only_fallback -> Test on accept_any
    # ------------------------------------------------------------------
    r_train_all = full_df[(full_df["auth_regime"] == "root_only_fallback") & (full_df["shell_available"] == True)].copy()
    r_test_all = full_df[(full_df["auth_regime"] == "accept_any") & (full_df["shell_available"] == True)].copy()

    # Enforce zero source_id overlap between root_only_fallback train/val and accept_any test
    test_srcs = set(r_test_all["source_id"])
    r_train_pool = r_train_all[~r_train_all["source_id"].isin(test_srcs)].sort_values("start_time").reset_index(drop=True)
    t_cut = r_train_pool["start_time"].quantile(0.80)
    rs_tr_raw = r_train_pool[r_train_pool["start_time"] <= t_cut].copy()
    rs_va = r_train_pool[r_train_pool["start_time"] > t_cut].copy()
    rs_tr = rs_tr_raw[~rs_tr_raw["source_id"].isin(set(rs_va["source_id"]))].copy()

    assert set(rs_tr["source_id"]).isdisjoint(test_srcs)
    assert set(rs_va["source_id"]).isdisjoint(test_srcs)

    # Evaluate on shared classes present in root_only_fallback train (>=5) and accept_any test
    rs_vc = rs_tr["label"].value_counts()
    rs_classes = sorted(rs_vc[rs_vc >= 5].index.tolist())
    rs_map = {c: i for i, c in enumerate(rs_classes)}

    rs_tr_c = rs_tr[rs_tr["label"].isin(rs_classes)].copy()
    rs_va_c = rs_va[rs_va["label"].isin(rs_classes)].copy()
    rs_te_c = r_test_all[r_test_all["label"].isin(rs_classes)].copy()

    X_rs_tr, X_rs_va, _ = prepare_design_matrices(rs_tr_c, rs_va_c)
    _, X_rs_te, _ = prepare_design_matrices(rs_tr_c, rs_te_c)
    y_rs_tr = rs_tr_c["label"].map(rs_map).to_numpy()
    y_rs_va = rs_va_c["label"].map(rs_map).to_numpy()
    y_rs_te = rs_te_c["label"].map(rs_map).to_numpy()

    rs_row, _ = _eval_cascade_variant(
        "train_root_only_test_accept_any",
        bp,
        X_rs_tr,
        y_rs_tr,
        X_rs_va,
        y_rs_va,
        X_rs_te,
        y_rs_te,
        rs_classes,
    )
    rs_row["n_train_root_only"] = int(len(rs_tr_c))
    rs_row["n_val_root_only"] = int(len(rs_va_c))
    rs_row["n_test_accept_any_shared"] = int(len(rs_te_c))
    rs_row["n_test_accept_any_unseen_classes"] = int(len(r_test_all) - len(rs_te_c))
    df_rs = pd.DataFrame([rs_row])
    df_rs.to_csv(OUT_DIR / "regime_shift.csv", index=False)

    print("=== ASN <-> SOURCE_COUNTRY AGREEMENT ===")
    print(json.dumps(geo_agree, indent=2))

    print("\n=== FEATURE GROUP & SINGLE-FEATURE ABLATIONS ===")
    print(df_abl.to_string(index=False))

    print("\n=== TOP 15 RANDOM FOREST FEATURE IMPORTANCES ===")
    print(imp_df.head(15).to_string(index=False))

    print("\n=== GEO SENSITIVITY TEST ===")
    print(df_geo.to_string(index=False))

    print("\n=== REGIME-SHIFT TEST (root_only_fallback -> accept_any) ===")
    print(df_rs.to_string(index=False))


if __name__ == "__main__":
    main()
