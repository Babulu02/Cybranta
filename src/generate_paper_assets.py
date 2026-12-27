"""Generate publication-ready figures and summary tables from results/ CSVs."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"


def plot_stage1_comparison(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    regimes = ["root_only_fallback", "accept_any"]
    metrics = [("macro_f1", "Macro-F1"), ("mcc", "MCC"), ("balanced_accuracy", "Balanced Acc")]
    model_order = ["lightgbm", "xgboost", "hist_gb", "random_forest", "logreg"]

    for ax, reg in zip(axes, regimes):
        sub = df[df["regime"] == reg].set_index("model").reindex(model_order).reset_index()
        x = np.arange(len(sub))
        w = 0.25
        for idx, (m, label) in enumerate(metrics):
            means = sub[f"{m}_mean"].to_numpy()
            stds = sub[f"{m}_std"].fillna(0.0).to_numpy()
            ax.bar(x + (idx - 1) * w, means, width=w, yerr=stds, capsize=3, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["model"], rotation=20, ha="right")
        ax.set_title(f"Regime: {reg}")
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Score (5-seed mean ± std)")
    axes[1].legend(loc="lower right", frameon=True)
    fig.suptitle("Stage 1 Closed-Set Performance (Grouped-Temporal Split)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_stage1_comparison.png", dpi=300)
    plt.close(fig)


def plot_calibration_and_imbalance(df_s1: pd.DataFrame, df_imb: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: ECE raw vs calibrated
    regimes = ["root_only_fallback", "accept_any"]
    x = np.arange(len(regimes))
    w = 0.32
    lgb_sub = df_s1[df_s1["model"] == "lightgbm"].set_index("regime").reindex(regimes)
    axes[0].bar(x - w / 2, lgb_sub["ece_raw_mean"], width=w, yerr=lgb_sub["ece_raw_std"].fillna(0), capsize=3, label="Raw")
    axes[0].bar(x + w / 2, lgb_sub["ece_cal_mean"], width=w, yerr=lgb_sub["ece_cal_std"].fillna(0), capsize=3, label="Isotonic Calibrated")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regimes)
    axes[0].set_ylabel("Expected Calibration Error (ECE ↓)")
    axes[0].set_title("LightGBM Calibration (Val-Only Isotonic)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Right: Imbalance ablation (Macro-F1)
    strats = ["none", "class_weight", "cap_per_source_train_only"]
    x2 = np.arange(len(strats))
    for i, reg in enumerate(regimes):
        sub = df_imb[df_imb["regime"] == reg].set_index("strategy").reindex(strats)
        axes[1].bar(x2 + (i - 0.5) * w, sub["macro_f1_mean"], width=w, yerr=sub["macro_f1_std"].fillna(0), capsize=3, label=reg)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Unweighted", "Class Weight", "Source-Cap + CW"], rotation=15, ha="right")
    axes[1].set_ylabel("Macro-F1 (↑)")
    axes[1].set_title("Train-Only Imbalance & Source-Cap Ablation")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_calibration_and_imbalance.png", dpi=300)
    plt.close(fig)


def plot_openset_tradeoff(df_sweep: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    regimes = ["root_only_fallback", "accept_any"]
    for ax, reg in zip(axes, regimes):
        sub = df_sweep[df_sweep["regime"] == reg]
        for proto, grp in sub.groupby("protocol"):
            grp = grp.sort_values("tau")
            ax.plot(
                grp["known_retention_rate_mean"],
                grp["novel_capture_rate_mean"],
                marker="o",
                label=proto,
            )
        ax.set_xlabel("Known-Class Retention Rate (1 - FPR_known)")
        ax.set_title(f"Regime: {reg}")
        ax.set_xlim(0.0, 1.05)
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Novel/Unseen Capture Rate (TPR_novel)")
    axes[1].legend(loc="lower left", frameon=True)
    fig.suptitle("Stage 1 Confidence Gating Trade-off Across τ ∈ [0.50, 0.95]")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_openset_tradeoff.png", dpi=300)
    plt.close(fig)


def plot_stage2_clustering(df_s2: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    regimes = ["root_only_fallback", "accept_any"]
    methods = ["umap_hdbscan", "hdbscan_raw", "umap_kmeans"]
    for ax, reg in zip(axes, regimes):
        sub = df_s2[(df_s2["regime"] == reg) & (df_s2["protocol"] == "loco_system_recon")].set_index("method").reindex(methods)
        x = np.arange(len(methods))
        w = 0.25
        for idx, (m, lbl) in enumerate([("silhouette", "Silhouette"), ("nmi", "NMI"), ("cluster_purity", "Purity")]):
            vals = sub[f"{m}_mean"].fillna(0.0).to_numpy()
            errs = sub[f"{m}_std"].fillna(0.0).to_numpy()
            ax.bar(x + (idx - 1) * w, vals, width=w, yerr=errs, capsize=3, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(["UMAP+HDBSCAN", "HDBSCAN (raw)", "UMAP+KMeans"], rotation=15, ha="right")
        ax.set_title(f"Regime: {reg} (LOCO: system_recon)")
        ax.set_ylim(-0.1, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Clustering Quality (5-seed mean ± std)")
    axes[1].legend(loc="upper right", frameon=True)
    fig.suptitle("Stage 2 Novelty Discovery on Confidence-Gated Sessions")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_stage2_clustering.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_s1 = pd.read_csv(RESULTS_DIR / "stage1_closed_set_summary.csv")
    df_imb = pd.read_csv(RESULTS_DIR / "ablation_imbalance_summary.csv")
    df_gate = pd.read_csv(RESULTS_DIR / "openset_gating_summary.csv")
    df_sweep = pd.read_csv(RESULTS_DIR / "openset_threshold_sweep.csv")
    df_s2 = pd.read_csv(RESULTS_DIR / "stage2_clustering_summary.csv")

    plot_stage1_comparison(df_s1)
    plot_calibration_and_imbalance(df_s1, df_imb)
    plot_openset_tradeoff(df_sweep)
    plot_stage2_clustering(df_s2)

    print("=== STAGE 1 CLOSED-SET SUMMARY ===")
    cols_s1 = ["regime", "model", "macro_f1_mean", "macro_f1_std", "mcc_mean", "balanced_accuracy_mean", "pr_auc_macro_mean", "accuracy_mean", "ece_raw_mean", "ece_cal_mean"]
    print(df_s1[cols_s1].to_string(index=False))

    print("\n=== IMBALANCE ABLATION SUMMARY ===")
    cols_imb = ["regime", "strategy", "macro_f1_mean", "mcc_mean", "balanced_accuracy_mean", "pr_auc_macro_mean"]
    print(df_imb[cols_imb].to_string(index=False))

    print("\n=== OPEN-SET GATING SUMMARY (tau=0.80) ===")
    print(df_gate.to_string(index=False))

    print("\n=== STAGE 2 CLUSTERING SUMMARY ===")
    cols_s2 = ["regime", "protocol", "method", "n_gated_mean", "n_clusters_mean", "noise_fraction_mean", "silhouette_mean", "nmi_mean", "ari_mean", "cluster_purity_mean"]
    print(df_s2[cols_s2].to_string(index=False))


if __name__ == "__main__":
    main()
