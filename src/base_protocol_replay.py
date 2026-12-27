"""Side-by-side comparison of the base paper protocol (AlJuhaiman et al. 2026) vs. ours."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.baselines import fit_model
from src.features import build_feature_matrices
from src.splits import compute_source_balanced_weights, load_ml_dataset, make_rolling_origin_folds

OUT_DIR = Path("results/base_protocol_replay")


def run_comparison() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_ml_dataset("accept_any", shell_available=True)
    vc = df["label"].value_counts()
    keep_cls = sorted(vc[vc >= 5].index.tolist())
    df = df[df["label"].isin(keep_cls)].copy()
    cls_map = {c: i for i, c in enumerate(keep_cls)}
    y_all = df["label"].map(cls_map).to_numpy()

    ladder_rows = []
    rng = np.random.default_rng(42)

    def _eval_step(name: str, tr_df: pd.DataFrame, te_df: pd.DataFrame) -> None:
        vc_tr = tr_df["label"].value_counts()
        keep = sorted(vc_tr[vc_tr >= 2].index.tolist())
        tr_f = tr_df[tr_df["label"].isin(keep)].copy()
        te_f = te_df[te_df["label"].isin(keep)].copy()
        cmap = {c: i for i, c in enumerate(keep)}
        X_tr, X_te, _ = build_feature_matrices(tr_f, te_f, feature_set="full")
        clf = fit_model("random_forest", X_tr, tr_f["label"].map(cmap).to_numpy(), seed=42)
        pred = clf.predict(X_te)
        y_te = te_f["label"].map(cmap).to_numpy()
        w = compute_source_balanced_weights(te_f)
        ladder_rows.append({
            "step": name,
            "raw_macro_f1": float(f1_score(y_te, pred, average="macro", zero_division=0)),
            "srcbal_macro_f1": float(f1_score(y_te, pred, average="macro", sample_weight=w, zero_division=0)),
            "raw_mcc": float(matthews_corrcoef(y_te, pred)),
            "n_test": int(len(te_f)),
            "test_sources": int(te_f["source_id"].nunique()),
        })

    # Base-paper step: Undersample WHOLE dataset (500/class) BEFORE splitting 75/25
    u_whole_idx = []
    for c in np.unique(y_all):
        ci = np.where(y_all == c)[0]
        u_whole_idx.append(rng.choice(ci, size=min(500, len(ci)), replace=False))
    df_whole_u = df.iloc[np.sort(np.concatenate(u_whole_idx))].copy()
    tr_wu, te_wu = train_test_split(df_whole_u, test_size=0.25, stratify=df_whole_u["label"], random_state=42)
    _eval_step("0_Whole_Undersample + Random_Split (base)", tr_wu, te_wu)

    # (a) Random 75/25 split (allows same source_id in train & test, no temporal order)
    tr_a, te_a = train_test_split(df, test_size=0.25, stratify=y_all, random_state=42)
    _eval_step("(a) Random_Split (no source group)", tr_a, te_a)

    # (b) Random split + source grouping
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx_b, te_idx_b = next(gss.split(df, y_all, groups=df["source_id"]))
    _eval_step("(b) Random_Split + Source_Group", df.iloc[tr_idx_b], df.iloc[te_idx_b])

    # (c) Time split without source grouping (earliest 75% train, latest 25% test)
    df_t = df.sort_values("start_time").reset_index(drop=True)
    cut = int(0.75 * len(df_t))
    tr_c, te_c = df_t.iloc[:cut], df_t.iloc[cut:]
    _eval_step("(c) Time_Split (no source group)", tr_c, te_c)

    # (d) Time split + source grouping (drop overlapping train sources from test)
    tr_srcs = set(tr_c["source_id"].unique())
    te_d = te_c[~te_c["source_id"].isin(tr_srcs)].copy()
    _eval_step("(d) Time_Split + Source_Group", tr_c, te_d)

    # (e) Our zero-circularity rolling-origin temporal + source-grouped folds
    bl_sum = pd.read_csv("results/baselines/baselines_summary.csv")
    bl_folds = pd.read_csv("results/baselines/baselines_folds.csv")
    rf_our = bl_sum[(bl_sum["design"] == "rolling_accept_any") & (bl_sum["feature_set"] == "full") & (bl_sum["model"] == "random_forest")].iloc[0]
    rf_f = bl_folds[(bl_folds["design"] == "rolling_accept_any") & (bl_folds["feature_set"] == "full") & (bl_folds["model"] == "random_forest")]
    ladder_rows.append({
        "step": "(e) Rolling_Origin + Source_Group (ours)",
        "raw_macro_f1": float(rf_our["raw_macro_f1_mean"]),
        "srcbal_macro_f1": float(rf_our["srcbal_macro_f1_mean"]),
        "raw_mcc": float(rf_our["raw_mcc_mean"]),
        "n_test": int(round(rf_f["n_test"].mean())),
        "test_sources": int(round(rf_f["test_sources"].mean())),
    })

    df_lad = pd.DataFrame(ladder_rows)
    df_lad.to_csv(OUT_DIR / "ablation_ladder.csv", index=False)

    # Side-by-side protocol table
    proto = pd.DataFrame([
        {"aspect": "Split Strategy", "base_paper_protocol": "Random / non-source-grouped split", "our_protocol": "Rolling-origin temporal (4 folds) + ASN-grouped (4 folds), zero source overlap"},
        {"aspect": "Imbalance Handling", "base_paper_protocol": "Training undersampling", "our_protocol": "Balanced class weights (test untouched) + source-balanced evaluation"},
        {"aspect": "Feature Scope", "base_paper_protocol": "All session/event features", "our_protocol": "Zero-circularity pre-command features only (commands > 0 ML scope)"},
        {"aspect": "Stage 2 Execution", "base_paper_protocol": "Parallel on all data", "our_protocol": "Confidence-gated residual only (non-degenerate on root_only_fallback)"},
    ])
    proto.to_csv(OUT_DIR / "protocol_comparison.csv", index=False)

    # Ablation ladder plot
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(df_lad))
    w = 0.32
    ax.bar(x - w / 2, df_lad["raw_macro_f1"], width=w, label="Raw Macro-F1")
    ax.bar(x + w / 2, df_lad["srcbal_macro_f1"], width=w, label="Source-Balanced Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(df_lad["step"], rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Protocol Ablation Ladder: Base-Style Random Split vs. Source-Grouped Rolling-Origin")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ablation_ladder.png", dpi=300)
    plt.close(fig)
    return df_lad


def main() -> None:
    df = run_comparison()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
