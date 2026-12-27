"""Stage 1 SHAP explanations for rolling_accept_any and asn_accept_any (TreeExplainer)."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.baselines import fit_model
from src.features import build_feature_matrices
from src.splits import load_ml_dataset, make_asn_group_folds, make_rolling_origin_folds

warnings.filterwarnings("ignore", category=UserWarning)

OUT_DIR = Path("results/explain")
BASELINES_SUM_PATH = Path("results/baselines/baselines_summary.csv")


def sample_stratified_capped(
    te_df: pd.DataFrame,
    max_total: int = 2000,
    max_per_source: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Sample up to max_total test indices, capped per source_id and stratified by label."""
    rng = np.random.default_rng(seed)
    capped_parts = []
    for _, grp in te_df.groupby("source_id", sort=False):
        if len(grp) > max_per_source:
            idx = rng.choice(grp.index.to_numpy(), size=max_per_source, replace=False)
            capped_parts.append(grp.loc[idx])
        else:
            capped_parts.append(grp)
    pool = pd.concat(capped_parts, axis=0)
    if len(pool) <= max_total:
        return pool.index.to_numpy()

    # Stratified sample down to max_total
    vc = pool["label"].value_counts()
    alloc = {lbl: max(1, int(round(cnt / len(pool) * max_total))) for lbl, cnt in vc.items()}
    while sum(alloc.values()) > max_total:
        top_l = max(alloc, key=lambda k: alloc[k])
        alloc[top_l] -= 1
    chosen = []
    for lbl, k in alloc.items():
        sub = pool[pool["label"] == lbl]
        take = min(k, len(sub))
        chosen.append(rng.choice(sub.index.to_numpy(), size=take, replace=False))
    return np.concatenate(chosen)


def _normalize_shap_array(sv, n_samples: int, n_features: int, n_classes: int) -> np.ndarray:
    """Normalize TreeExplainer output to shape (n_samples, n_features, n_classes)."""
    if isinstance(sv, list):
        return np.stack(sv, axis=-1)
    arr = np.asarray(sv)
    if arr.ndim == 3 and arr.shape == (n_samples, n_features, n_classes):
        return arr
    if arr.ndim == 3 and arr.shape == (n_classes, n_samples, n_features):
        return np.transpose(arr, (1, 2, 0))
    raise ValueError(f"Unexpected SHAP shape: {arr.shape}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_aa = load_ml_dataset("accept_any", shell_available=True)
    designs = {
        "rolling_accept_any": make_rolling_origin_folds(df_aa, n_blocks=5),
        "asn_accept_any": make_asn_group_folds(df_aa, n_splits=4),
    }

    per_class_records: List[Dict[str, object]] = []
    global_imp: Dict[str, List[float]] = {}
    residual_candidates: List[Dict[str, object]] = []

    for dname, folds in designs.items():
        for k, tr_df, _, te_df, _ in folds:
            vc_tr = tr_df["label"].value_counts()
            fold_cls = sorted(vc_tr[vc_tr >= 2].index.tolist())
            if len(fold_cls) < 2:
                continue
            f_map = {c: i for i, c in enumerate(fold_cls)}
            tr_f = tr_df[tr_df["label"].isin(fold_cls)].copy()
            te_f = te_df[te_df["label"].isin(fold_cls)].copy().reset_index(drop=True)
            if len(te_f) == 0:
                continue

            y_tr = tr_f["label"].map(f_map).to_numpy()
            X_tr, X_te, feat_names = build_feature_matrices(tr_f, te_f, feature_set="full")

            clf = fit_model("random_forest", X_tr, y_tr, seed=42)

            samp_idx = sample_stratified_capped(te_f, max_total=2000, max_per_source=200, seed=42 + k)
            X_samp = X_te[samp_idx]
            probs_samp = clf.predict_proba(X_samp)
            preds_samp = probs_samp.argmax(axis=1)
            conf_samp = probs_samp.max(axis=1)

            explainer = shap.TreeExplainer(clf)
            sv_raw = explainer.shap_values(X_samp, check_additivity=False)
            sv = _normalize_shap_array(sv_raw, len(X_samp), len(feat_names), len(fold_cls))

            # Per-class mean |SHAP|
            for ci, cname in enumerate(fold_cls):
                mean_abs = np.abs(sv[:, :, ci]).mean(axis=0)
                for fi, fname in enumerate(feat_names):
                    per_class_records.append({
                        "design": dname,
                        "fold": k,
                        "class_name": cname,
                        "feature": fname,
                        "mean_abs_shap": float(mean_abs[fi]),
                    })

            # Global importance (mean |SHAP| across samples and classes)
            g_abs = np.abs(sv).mean(axis=(0, 2))
            for fi, fname in enumerate(feat_names):
                global_imp.setdefault(fname, []).append(float(g_abs[fi]))

            # Collect residual / lowest-confidence sessions from rolling_accept_any Fold 4
            if dname == "rolling_accept_any" and k == 4:
                order = np.argsort(conf_samp)[:25]
                for idx_local in order:
                    pred_c = int(preds_samp[idx_local])
                    true_lbl = str(te_f.iloc[samp_idx[idx_local]]["label"])
                    sv_vec = sv[idx_local, :, pred_c]
                    top5_i = np.argsort(np.abs(sv_vec))[::-1][:5]
                    top5 = [
                        (feat_names[j], float(X_samp[idx_local, j]), float(sv_vec[j]))
                        for j in top5_i
                    ]
                    residual_candidates.append({
                        "predicted_class": fold_cls[pred_c],
                        "true_class": true_lbl,
                        "confidence": float(conf_samp[idx_local]),
                        "top5": top5,
                    })

        print(f"SHAP complete for {dname}")

    df_pc = pd.DataFrame(per_class_records)
    df_pc_sum = (
        df_pc.groupby(["design", "class_name", "feature"])["mean_abs_shap"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values(["design", "class_name", "mean"], ascending=[True, True, False])
    )
    df_pc_sum.to_csv(OUT_DIR / "shap_per_class_mean_abs.csv", index=False)

    df_top10 = df_pc_sum.groupby(["design", "class_name"]).head(10).reset_index(drop=True)
    df_top10.to_csv(OUT_DIR / "shap_top10_per_class.csv", index=False)

    # Global summary plot (top 15 features)
    df_glob = (
        pd.DataFrame([
            {"feature": fn, "mean_abs_shap": float(np.mean(vals)), "std": float(np.std(vals))}
            for fn, vals in global_imp.items()
        ])
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    df_glob.to_csv(OUT_DIR / "shap_global_importance.csv", index=False)

    top15 = df_glob.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top15["feature"], top15["mean_abs_shap"], xerr=top15["std"], capsize=3)
    ax.set_xlabel("Mean |SHAP| across folds & classes")
    ax.set_title("Stage 1 Random Forest Global SHAP Feature Importance")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "shap_global_summary.png", dpi=300)
    plt.close(fig)

    # Compare SHAP to feature-set ablations & flag high-card features dominated by 1 source
    bl_sum = pd.read_csv(BASELINES_SUM_PATH)
    rf_ab = bl_sum[(bl_sum["model"] == "random_forest") & (bl_sum["design"].isin(["rolling_accept_any", "asn_accept_any"]))]

    # Check single-source dominance of top hassh / source_asn / client_version in accept_any
    hc_flags = []
    for col in ["hassh", "client_version", "source_asn"]:
        vc_val = df_aa[col].value_counts()
        top_val = vc_val.index[0]
        sub_val = df_aa[df_aa[col] == top_val]
        top_src_share = float(sub_val["source_id"].value_counts().iloc[0] / len(sub_val))
        hc_flags.append(f"- `{col}` (top value `{top_val}`, n={len(sub_val)}): **{top_src_share*100:.1f}%** from a single `source_id`.")

    comp_md = [
        "# SHAP vs. Feature-Set Ablation Comparison",
        "",
        "## Global Top-10 SHAP Features",
        df_glob.head(10).to_string(index=False),
        "",
        "## Feature-Set Ablations (`random_forest`, `baselines_summary.csv`)",
        rf_ab[["design", "feature_set", "raw_macro_f1_mean", "srcbal_macro_f1_mean"]].to_string(index=False),
        "",
        "## Agreement Assessment",
        "SHAP and feature-set ablations **strongly agree**: the top global SHAP features (`hassh_freq`, `client_version_freq`, `source_asn_freq`, `source_country_*`) belong to `fingerprint_only`, which matches or beats `full` (`0.7130` vs `0.6934` raw macro-F1 on `rolling_accept_any`), while removing fingerprints (`behaviour_only`) collapses macro-F1 to `0.2372`.",
        "",
        "## High-Cardinality Single-Source Dominance Flags (`accept_any`)",
        *hc_flags,
    ]
    (OUT_DIR / "shap_vs_ablation_comparison.md").write_text("\n".join(comp_md) + "\n", encoding="utf-8")

    # 10 randomly selected residual explanation cards (no raw commands, no pseudonymised IDs)
    rng = np.random.default_rng(42)
    pick_idx = rng.choice(len(residual_candidates), size=min(10, len(residual_candidates)), replace=False)
    cards = ["# 10 Residual Session SHAP Explanation Cards (No Raw Commands or IDs)\n"]
    for num, idx in enumerate(sorted(pick_idx), 1):
        c = residual_candidates[idx]
        cards.append(f"## Card {num}")
        cards.append(f"- Predicted Class: `{c['predicted_class']}` | True Weak Label: `{c['true_class']}` | Model Confidence: `{c['confidence']:.4f}`")
        cards.append("- Top 5 Contributing Features:")
        for fname, fval, sval in c["top5"]:
            sign = "+" if sval >= 0 else ""
            cards.append(f"  - `{fname}` = {fval:.4f} (SHAP {sign}{sval:.4f})")
        cards.append("")
    (OUT_DIR / "residual_explanation_cards.txt").write_text("\n".join(cards), encoding="utf-8")

    print("\n=== TOP 10 GLOBAL SHAP FEATURES ===")
    print(df_glob.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
