"""Validation-only calibration (including prior-shift correction) and full-range tau cascade."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from src.baselines import fit_model
from src.cascade_helpers import PlattCalibrator, TemperatureScaler, multiclass_brier, select_tau_for_precision
from src.features import build_feature_matrices
from src.metrics import compute_ece
from src.splits import (
    compute_source_balanced_weights,
    load_ml_dataset,
    make_asn_group_folds,
    make_rolling_origin_folds,
)
from src.stage1_models import IsotonicCalibrator

warnings.filterwarnings("ignore", category=UserWarning)

OUT_DIR = Path("results/cascade")
TAU_GRID = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]


def apply_prior_shift_correction(
    probs: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Re-weight calibrated probs by smoothed train/val class prior ratio."""
    tr_cnt = np.bincount(y_train, minlength=n_classes).astype(np.float64) + 1.0
    va_cnt = np.bincount(y_val, minlength=n_classes).astype(np.float64) + 1.0
    pi_tr = tr_cnt / tr_cnt.sum()
    pi_va = va_cnt / va_cnt.sum()
    ratio = pi_tr / np.maximum(pi_va, 1e-8)
    adj = probs * ratio[None, :]
    return adj / np.maximum(adj.sum(axis=1, keepdims=True), 1e-12)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_aa = load_ml_dataset("accept_any", shell_available=True)
    df_ro = load_ml_dataset("root_only_fallback", shell_available=True)

    designs = {
        "rolling_accept_any": make_rolling_origin_folds(df_aa, n_blocks=5),
        "rolling_root_only": make_rolling_origin_folds(df_ro, n_blocks=5),
        "asn_accept_any": make_asn_group_folds(df_aa, n_splits=4),
    }

    cal_rows: List[Dict[str, object]] = []
    sweep_rows: List[Dict[str, object]] = []
    op_rows: List[Dict[str, object]] = []

    for dname, folds in designs.items():
        for k, tr_df, va_df, te_df, _ in folds:
            vc_tr = tr_df["label"].value_counts()
            fold_cls = sorted(vc_tr[vc_tr >= 2].index.tolist())
            if len(fold_cls) < 2:
                continue
            f_map = {c: i for i, c in enumerate(fold_cls)}
            tr_f = tr_df[tr_df["label"].isin(fold_cls)].copy()
            va_f = va_df[va_df["label"].isin(fold_cls)].copy()
            te_f = te_df[te_df["label"].isin(fold_cls)].copy()
            if len(va_f) < 10 or len(te_f) == 0:
                continue

            y_tr = tr_f["label"].map(f_map).to_numpy()
            y_va = va_f["label"].map(f_map).to_numpy()
            y_te = te_f["label"].map(f_map).to_numpy()
            w_te = compute_source_balanced_weights(te_f)
            n_cls = len(fold_cls)

            X_tr, X_va, _ = build_feature_matrices(tr_f, va_f, feature_set="full")
            _, X_te, _ = build_feature_matrices(tr_f, te_f, feature_set="full")

            clf = fit_model("random_forest", X_tr, y_tr, seed=42)
            va_raw = clf.predict_proba(X_va)
            te_raw = clf.predict_proba(X_te)

            # Unbiased 3-fold CV on val for calibrator selection (never touches test)
            n_sp = min(3, int(np.bincount(y_va).min())) if np.bincount(y_va).min() >= 2 else 2
            skf = StratifiedKFold(n_splits=max(2, n_sp), shuffle=True, random_state=42)
            va_iso_cv = np.zeros_like(va_raw)
            va_platt_cv = np.zeros_like(va_raw)
            va_temp_cv = np.zeros_like(va_raw)
            for f_tr, f_te in skf.split(va_raw, y_va):
                va_iso_cv[f_te] = IsotonicCalibrator(n_cls).fit(va_raw[f_tr], y_va[f_tr]).transform(va_raw[f_te])
                va_platt_cv[f_te] = PlattCalibrator(n_cls).fit(va_raw[f_tr], y_va[f_tr]).transform(va_raw[f_te])
                va_temp_cv[f_te] = TemperatureScaler().fit(va_raw[f_tr], y_va[f_tr]).transform(va_raw[f_te])

            iso_full = IsotonicCalibrator(n_cls).fit(va_raw, y_va)
            platt_full = PlattCalibrator(n_cls).fit(va_raw, y_va)
            temp_full = TemperatureScaler().fit(va_raw, y_va)

            te_iso = iso_full.transform(te_raw)
            te_platt = platt_full.transform(te_raw)
            te_temp = temp_full.transform(te_raw)
            te_prior_platt = apply_prior_shift_correction(te_platt, y_tr, y_va, n_cls)
            va_prior_platt = apply_prior_shift_correction(va_platt_cv, y_tr, y_va, n_cls)

            cands = {
                "raw": (va_raw, te_raw),
                "temperature": (va_temp_cv, te_temp),
                "isotonic": (va_iso_cv, te_iso),
                "platt": (va_platt_cv, te_platt),
                "platt_prior_corrected": (va_prior_platt, te_prior_platt),
            }

            best_cname = "temperature"
            best_val_brier = 1e9
            for cname, (vp, tp) in cands.items():
                vb = multiclass_brier(y_va, vp, n_cls)
                ve = compute_ece(y_va, vp)
                tb = multiclass_brier(y_te, tp, n_cls)
                te_ece = compute_ece(y_te, tp)
                tacc_raw = float(accuracy_score(y_te, tp.argmax(axis=1)))
                tacc_bal = float(accuracy_score(y_te, tp.argmax(axis=1), sample_weight=w_te))
                cal_rows.append({
                    "design": dname,
                    "fold": k,
                    "method": cname,
                    "val_ece": ve,
                    "val_brier": vb,
                    "test_ece": te_ece,
                    "test_brier": tb,
                    "test_acc_raw": tacc_raw,
                    "test_acc_srcbal": tacc_bal,
                })
                if cname != "raw" and vb < best_val_brier:
                    best_val_brier = vb
                    best_cname = cname

            # Use validation-selected calibrator for tau sweep & operating points
            vp_sel, tp_sel = cands[best_cname]
            te_conf = tp_sel.max(axis=1)
            te_pred = tp_sel.argmax(axis=1)

            for tau in TAU_GRID:
                auto = te_conf >= tau
                cov = float(auto.mean())
                n_res = int((~auto).sum())
                sel_acc_raw = float(accuracy_score(y_te[auto], te_pred[auto])) if auto.sum() > 0 else float("nan")
                sel_acc_bal = float(accuracy_score(y_te[auto], te_pred[auto], sample_weight=w_te[auto])) if auto.sum() > 0 else float("nan")
                sweep_rows.append({
                    "design": dname,
                    "fold": k,
                    "val_selected_cal": best_cname,
                    "tau": tau,
                    "coverage": cov,
                    "n_test": len(y_te),
                    "events_to_hdbscan": n_res,
                    "hdbscan_reduction_pct": 100.0 * cov,
                    "sel_acc_raw": sel_acc_raw,
                    "sel_acc_srcbal": sel_acc_bal,
                })

            for target_p in [0.90, 0.95, 0.99]:
                tau_v = select_tau_for_precision(vp_sel, y_va, target_p)
                auto = te_conf >= tau_v
                op_rows.append({
                    "design": dname,
                    "fold": k,
                    "val_selected_cal": best_cname,
                    "target_precision": target_p,
                    "tau_val": tau_v,
                    "coverage": float(auto.mean()),
                    "events_to_hdbscan": int((~auto).sum()),
                    "sel_acc_raw": float(accuracy_score(y_te[auto], te_pred[auto])) if auto.sum() > 0 else float("nan"),
                    "sel_acc_srcbal": float(accuracy_score(y_te[auto], te_pred[auto], sample_weight=w_te[auto])) if auto.sum() > 0 else float("nan"),
                })

    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(OUT_DIR / "calibration_by_fold.csv", index=False)
    df_cal_sum = df_cal.groupby(["design", "method"])[["val_ece", "val_brier", "test_ece", "test_brier", "test_acc_raw", "test_acc_srcbal"]].agg(["mean", "std"]).reset_index()
    df_cal_sum.columns = [f"{c}_{s}" if s else c for c, s in df_cal_sum.columns]
    df_cal_sum.to_csv(OUT_DIR / "calibration_summary.csv", index=False)

    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(OUT_DIR / "tau_sweep_by_fold.csv", index=False)
    df_sweep_sum = df_sweep.groupby(["design", "tau"])[["coverage", "events_to_hdbscan", "hdbscan_reduction_pct", "sel_acc_raw", "sel_acc_srcbal"]].agg(["mean", "std"]).reset_index()
    df_sweep_sum.columns = [f"{c}_{s}" if s else c for c, s in df_sweep_sum.columns]
    df_sweep_sum.to_csv(OUT_DIR / "tau_sweep_summary.csv", index=False)

    df_op = pd.DataFrame(op_rows)
    df_op.to_csv(OUT_DIR / "operating_points_by_fold.csv", index=False)
    df_op_sum = df_op.groupby(["design", "target_precision"])[["tau_val", "coverage", "events_to_hdbscan", "sel_acc_raw", "sel_acc_srcbal"]].agg(["mean", "std"]).reset_index()
    df_op_sum.columns = [f"{c}_{s}" if s else c for c, s in df_op_sum.columns]
    df_op_sum.to_csv(OUT_DIR / "operating_points_summary.csv", index=False)

    # Plot Coverage vs Selective Accuracy & Workload with +/- 1 std bands across folds
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for dname in ["rolling_accept_any", "rolling_root_only", "asn_accept_any"]:
        sub = df_sweep_sum[df_sweep_sum["design"] == dname].sort_values("tau")
        axes[0].errorbar(sub["coverage_mean"], sub["sel_acc_raw_mean"], yerr=sub["sel_acc_raw_std"].fillna(0), marker="o", capsize=3, label=f"{dname} (raw)")
        axes[1].errorbar(sub["tau"], sub["events_to_hdbscan_mean"], yerr=sub["events_to_hdbscan_std"].fillna(0), marker="o", capsize=3, label=dname)
    axes[0].set_xlabel("Coverage (Fraction Auto-Handled)")
    axes[0].set_ylabel("Selective Accuracy (Raw)")
    axes[0].set_title("Coverage vs. Selective Accuracy Across Tau")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Confidence Threshold (tau)")
    axes[1].set_ylabel("Residual Events to HDBSCAN")
    axes[1].set_title("HDBSCAN Workload vs. Tau (Fold Mean ± Std)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "cascade_curves_with_ci.png", dpi=300)
    plt.close(fig)

    print("=== CALIBRATION SUMMARY (VAL-SELECTED, REPORTED ON TEST) ===")
    print(df_cal_sum.to_string(index=False))
    print("\n=== OPERATING POINTS SUMMARY ===")
    print(df_op_sum.to_string(index=False))


if __name__ == "__main__":
    main()
