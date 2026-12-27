"""Main 5-seed experiment runner for Cascaded Open-Set Triage on PHANTOMGRID 2026 v1.1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import yaml

from src.data_loader import get_feature_columns, grouped_temporal_split, load_regime_dataset
from src.metrics import (
    compute_closed_set_metrics,
    compute_clustering_metrics,
    compute_ece,
    compute_ood_gating_metrics,
)
from src.preprocessing import SessionPreprocessor, cap_train_by_source
from src.stage1_models import TREE_MODELS, fit_and_predict_stage1
from src.stage2_novelty import run_hdbscan_raw, run_umap_hdbscan, run_umap_kmeans


def _prep_matrices(prep: SessionPreprocessor, df: pd.DataFrame, model_name: str):
    return prep.transform_tree(df) if model_name in TREE_MODELS else prep.transform_dense(df)


def _summarize(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    num_cols = [c for c in df.columns if c not in group_cols and c != "seed" and pd.api.types.is_numeric_dtype(df[c])]
    agg_dict = {c: ["mean", "std"] for c in num_cols}
    out = df.groupby(group_cols, dropna=False).agg(agg_dict)
    out.columns = [f"{c}_{stat}" for c, stat in out.columns]
    return out.reset_index()


def main() -> None:
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    seeds: List[int] = cfg["seeds"]
    natural_novel = cfg["open_set"]["natural_novel_class"]

    top_k_map = {
        "source_asn": cfg["features"]["top_k_asn"],
        "source_country": cfg["features"]["top_k_country"],
        "client_version": cfg["features"]["top_k_client_version"],
        "hassh": cfg["features"]["top_k_hassh"],
        "ev_first_username": cfg["features"]["top_k_username"],
    }

    split_meta_all: Dict[str, object] = {}
    stage1_rows: List[Dict[str, object]] = []
    imbalance_rows: List[Dict[str, object]] = []
    gating_rows: List[Dict[str, object]] = []
    sweep_rows: List[Dict[str, object]] = []
    stage2_rows: List[Dict[str, object]] = []

    for reg_name, reg_cfg in cfg["data"]["regimes"].items():
        print(f"\n==================== REGIME: {reg_name} ====================")
        df = load_regime_dataset(
            cfg["data"]["dir"],
            auth_regime=reg_cfg["auth_regime"],
            shell_available=reg_cfg["shell_available"],
        )
        num_cols, cat_cols = get_feature_columns(df)
        train_df, val_df, test_df, meta = grouped_temporal_split(
            df,
            test_quantile=reg_cfg["test_temporal_quantile"],
            val_quantile=reg_cfg["val_temporal_quantile"],
        )
        meta["train_labels"] = train_df["label"].value_counts().to_dict()
        meta["val_labels"] = val_df["label"].value_counts().to_dict()
        meta["test_labels"] = test_df["label"].value_counts().to_dict()
        split_meta_all[reg_name] = meta
        print(f"Split meta: train={meta['n_train']}, val={meta['n_val']}, test={meta['n_test']}")

        # ------------------------------------------------------------------
        # 1. Closed-Set Stage 1 Benchmark (exclude natural_novel from train/val)
        # ------------------------------------------------------------------
        tr_known = train_df[train_df["label"] != natural_novel].copy()
        va_known = val_df[val_df["label"] != natural_novel].copy()
        te_known_mask = (test_df["label"] != natural_novel).to_numpy()
        te_known = test_df[te_known_mask].copy()

        known_classes = sorted(tr_known["label"].unique().tolist())
        cls_to_idx = {c: i for i, c in enumerate(known_classes)}
        y_tr = tr_known["label"].map(cls_to_idx).to_numpy()
        y_va = va_known["label"].map(cls_to_idx).to_numpy()
        y_te_known = te_known["label"].map(cls_to_idx).to_numpy()

        prep = SessionPreprocessor(num_cols, cat_cols, top_k_map).fit(tr_known)

        for model_name in cfg["stage1"]["models"]:
            X_tr = _prep_matrices(prep, tr_known, model_name)
            X_va = _prep_matrices(prep, va_known, model_name)
            X_te_k = _prep_matrices(prep, te_known, model_name)

            for seed in seeds:
                res = fit_and_predict_stage1(
                    model_name=model_name,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_val=X_va,
                    y_val=y_va,
                    X_test=X_te_k,
                    seed=seed,
                    n_classes=len(known_classes),
                    imbalance_strategy=cfg["stage1"]["imbalance_strategy"],
                    calibrate=True,
                )
                y_pred = res["test_probs"].argmax(axis=1)
                m = compute_closed_set_metrics(y_te_known, y_pred, res["test_probs"], known_classes)
                ece_raw = compute_ece(y_te_known, res["test_probs_raw"])
                ece_cal = compute_ece(y_te_known, res["test_probs"])

                row = {
                    "regime": reg_name,
                    "model": model_name,
                    "seed": seed,
                    "macro_f1": m["macro_f1"],
                    "mcc": m["mcc"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "pr_auc_macro": m["pr_auc_macro"],
                    "accuracy": m["accuracy"],
                    "ece_raw": ece_raw,
                    "ece_cal": ece_cal,
                }
                for cname, rval in m["per_class_recall"].items():
                    row[f"recall_{cname}"] = rval
                for cname, pval in m["per_class_pr_auc"].items():
                    row[f"prauc_{cname}"] = pval
                stage1_rows.append(row)
            print(f"  [Closed-set] {model_name} done (5 seeds)")

        # ------------------------------------------------------------------
        # 2. Train-Only Imbalance & Source-Cap Ablation (Primary Model)
        # ------------------------------------------------------------------
        primary = cfg["stage1"]["primary_model"]
        for strat in ["none", "class_weight", "cap_per_source_train_only"]:
            for seed in seeds:
                if strat == "cap_per_source_train_only":
                    tr_sub = cap_train_by_source(
                        tr_known,
                        max_per_source=cfg["stage1"]["max_train_sessions_per_source"],
                        seed=seed,
                    )
                    eff_strat = "class_weight"
                else:
                    tr_sub = tr_known
                    eff_strat = strat

                y_tr_sub = tr_sub["label"].map(cls_to_idx).to_numpy()
                prep_sub = SessionPreprocessor(num_cols, cat_cols, top_k_map).fit(tr_sub)
                X_tr_s = _prep_matrices(prep_sub, tr_sub, primary)
                X_va_s = _prep_matrices(prep_sub, va_known, primary)
                X_te_s = _prep_matrices(prep_sub, te_known, primary)

                res = fit_and_predict_stage1(
                    model_name=primary,
                    X_train=X_tr_s,
                    y_train=y_tr_sub,
                    X_val=X_va_s,
                    y_val=y_va,
                    X_test=X_te_s,
                    seed=seed,
                    n_classes=len(known_classes),
                    imbalance_strategy=eff_strat,
                    calibrate=True,
                )
                y_pred = res["test_probs"].argmax(axis=1)
                m = compute_closed_set_metrics(y_te_known, y_pred, res["test_probs"], known_classes)
                row = {
                    "regime": reg_name,
                    "strategy": strat,
                    "seed": seed,
                    "n_train_used": len(tr_sub),
                    "macro_f1": m["macro_f1"],
                    "mcc": m["mcc"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "pr_auc_macro": m["pr_auc_macro"],
                    "accuracy": m["accuracy"],
                }
                for cname, rval in m["per_class_recall"].items():
                    row[f"recall_{cname}"] = rval
                imbalance_rows.append(row)
            print(f"  [Ablation imbalance] {strat} done (5 seeds)")

        # ------------------------------------------------------------------
        # 3. Open-Set Cascade (LOCO + Natural) -> Stage 1 Gate + Stage 2
        # ------------------------------------------------------------------
        protocols = [("natural_other_rare", [natural_novel])] + [
            (f"loco_{hc}", [hc, natural_novel]) for hc in cfg["open_set"]["loco_held_out_classes"]
        ]

        default_tau = cfg["stage1"]["default_tau"]
        taus = cfg["stage1"]["confidence_thresholds"]

        for proto_name, novel_labels in protocols:
            tr_p = train_df[~train_df["label"].isin(novel_labels)].copy()
            va_p = val_df[~val_df["label"].isin(novel_labels)].copy()
            p_classes = sorted(tr_p["label"].unique().tolist())
            p_map = {c: i for i, c in enumerate(p_classes)}
            y_tr_p = tr_p["label"].map(p_map).to_numpy()
            y_va_p = va_p["label"].map(p_map).to_numpy()

            prep_p = SessionPreprocessor(num_cols, cat_cols, top_k_map).fit(tr_p)
            X_tr_p = _prep_matrices(prep_p, tr_p, primary)
            X_va_p = _prep_matrices(prep_p, va_p, primary)
            X_te_all_tree = _prep_matrices(prep_p, test_df, primary)
            X_te_all_dense = prep_p.transform_dense(test_df)

            is_novel_test = test_df["label"].isin(novel_labels).to_numpy()
            y_test_str = test_df["label"].to_numpy()

            for seed in seeds:
                res = fit_and_predict_stage1(
                    model_name=primary,
                    X_train=X_tr_p,
                    y_train=y_tr_p,
                    X_val=X_va_p,
                    y_val=y_va_p,
                    X_test=X_te_all_tree,
                    seed=seed,
                    n_classes=len(p_classes),
                    imbalance_strategy=cfg["stage1"]["imbalance_strategy"],
                    calibrate=True,
                )
                max_prob = res["test_probs"].max(axis=1)

                # Default tau gating metrics
                gm = compute_ood_gating_metrics(is_novel_test, max_prob, default_tau)
                gating_rows.append({
                    "regime": reg_name,
                    "protocol": proto_name,
                    "seed": seed,
                    "tau": default_tau,
                    **gm,
                })

                # Threshold sweep
                for tau in taus:
                    sm = compute_ood_gating_metrics(is_novel_test, max_prob, tau)
                    sweep_rows.append({
                        "regime": reg_name,
                        "protocol": proto_name,
                        "seed": seed,
                        "tau": tau,
                        "novel_capture_rate": sm["novel_capture_rate"],
                        "known_retention_rate": sm["known_retention_rate"],
                        "gated_fraction": sm["gated_fraction"],
                    })

                # Stage 2 on confidence-gated test sessions
                gated_mask = max_prob < default_tau
                X_gated = X_te_all_dense[gated_mask]
                y_gated_true = y_test_str[gated_mask]

                # Cap only if extremely large? No, Hard Rule 1 says never resample test set.
                # Check size first; gated pool is typically a few thousand sessions.
                u_res = run_umap_hdbscan(
                    X_gated,
                    seed=seed,
                    n_neighbors=cfg["stage2"]["umap"]["n_neighbors"],
                    min_dist=cfg["stage2"]["umap"]["min_dist"],
                    n_components=cfg["stage2"]["umap"]["n_components"],
                    min_cluster_size=cfg["stage2"]["hdbscan"]["min_cluster_size"],
                    min_samples=cfg["stage2"]["hdbscan"]["min_samples"],
                )
                cm_umap = compute_clustering_metrics(u_res["embedding"], u_res["labels"], y_gated_true)
                stage2_rows.append({
                    "regime": reg_name,
                    "protocol": proto_name,
                    "method": "umap_hdbscan",
                    "seed": seed,
                    "n_novel_in_gated": int(is_novel_test[gated_mask].sum()),
                    **cm_umap,
                })

                # Ablation: HDBSCAN raw (no UMAP)
                raw_res = run_hdbscan_raw(
                    X_gated,
                    min_cluster_size=cfg["stage2"]["hdbscan"]["min_cluster_size"],
                    min_samples=cfg["stage2"]["hdbscan"]["min_samples"],
                )
                cm_raw = compute_clustering_metrics(raw_res["embedding"], raw_res["labels"], y_gated_true)
                stage2_rows.append({
                    "regime": reg_name,
                    "protocol": proto_name,
                    "method": "hdbscan_raw",
                    "seed": seed,
                    "n_novel_in_gated": int(is_novel_test[gated_mask].sum()),
                    **cm_raw,
                })

                # Ablation: UMAP + K-Means (using same k as UMAP+HDBSCAN non-noise clusters, min 2)
                k_km = max(2, cm_umap["n_clusters"])
                km_labels = run_umap_kmeans(u_res["embedding"], n_clusters=k_km, seed=seed)
                cm_km = compute_clustering_metrics(u_res["embedding"], km_labels, y_gated_true)
                stage2_rows.append({
                    "regime": reg_name,
                    "protocol": proto_name,
                    "method": "umap_kmeans",
                    "seed": seed,
                    "n_novel_in_gated": int(is_novel_test[gated_mask].sum()),
                    **cm_km,
                })
            print(f"  [Open-set] {proto_name} done (5 seeds)")

    # Save all CSVs and JSON
    with open(results_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(split_meta_all, f, indent=2, default=str)

    df_s1 = pd.DataFrame(stage1_rows)
    df_s1.to_csv(results_dir / "stage1_closed_set_seeds.csv", index=False)
    _summarize(df_s1, ["regime", "model"]).to_csv(results_dir / "stage1_closed_set_summary.csv", index=False)

    df_imb = pd.DataFrame(imbalance_rows)
    df_imb.to_csv(results_dir / "ablation_imbalance_seeds.csv", index=False)
    _summarize(df_imb, ["regime", "strategy"]).to_csv(results_dir / "ablation_imbalance_summary.csv", index=False)

    df_gate = pd.DataFrame(gating_rows)
    df_gate.to_csv(results_dir / "openset_gating_seeds.csv", index=False)
    _summarize(df_gate, ["regime", "protocol", "tau"]).to_csv(results_dir / "openset_gating_summary.csv", index=False)

    df_sweep = pd.DataFrame(sweep_rows)
    _summarize(df_sweep, ["regime", "protocol", "tau"]).to_csv(results_dir / "openset_threshold_sweep.csv", index=False)

    df_s2 = pd.DataFrame(stage2_rows)
    df_s2.to_csv(results_dir / "stage2_clustering_seeds.csv", index=False)
    _summarize(df_s2, ["regime", "protocol", "method"]).to_csv(results_dir / "stage2_clustering_summary.csv", index=False)

    print("\nAll experiment results saved to results/ successfully!")


if __name__ == "__main__":
    main()
