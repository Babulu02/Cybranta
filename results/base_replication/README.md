# Base Paper Replication Outputs (`results/base_replication/`)

Replicates AlJuhaiman et al. (*Electronics* 2026, 15, 2900) on PHANTOMGRID SSH Honeypot 2026 v1.1 (`accept_any`, `shell_available=True`, `commands > 0`) and audits source leakage, duplicate rows, label-feature dependence, under-sampling placement, and corrected split variants.

## How to Run

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/16_base_paper_replication.ipynb
```

Observed CPU runtime (`SAMPLE = False`, `SEED = 42`): **`981.76 s`** (~16.4 min).

## Output Files

| File | Description |
|---|---|
| `data_mapping.csv` | Field-by-field mapping from base paper Table 1 / Fig. 4 to PHANTOMGRID with substitution/no-analogue flags. |
| `datasets_summary.csv` | Three chronological 10,000-session windows (`Dataset 1–3`), dates, source counts, top-source shares, class counts. |
| `faithful_results.csv` | Paper-faithful replication across 3 datasets × 3 targets (`technique`, `tactic`, `sub_label`) × 3 feature sets × 4 models + 1,000-resample 95% bootstrap CIs. |
| `gridsearch_check.csv` | 5-fold `GridSearchCV` check on Dataset 1 (`Contextual+Geo`, `technique`, XGBoost). |
| `xgb_feature_importance.csv` / `.png` | Mean XGBoost gain feature importances across Datasets 1–3 (`Contextual+Geo`). |
| `confusion_matrix_d2_ctxgeo.csv` / `.png` | Faithful replication confusion matrix on Dataset 2 (`Contextual+Geo`, XGBoost). |
| `audit_summary.csv` | Source/ASN/`/24` leakage, duplicate feature fraction, post-undersampling test size, CI width, whole vs. train-only under-sampling, majority baseline. |
| `audit_single_feature_dependence.csv` | Single-feature `DecisionTreeClassifier` accuracy predicting `label` + `LABEL_RULE_INPUT_COLS` overlap flag. |
| `audit_class_prior_mismatch.csv` | Original vs. post-undersampling class shares per dataset. |
| `corrected_variants.csv` / `corrected_variants_drop.png` | Side-by-side comparison of `0_Faithful` vs. `1_Source_Grouped`, `2_Time_Ordered`, `3_TrainOnly_Undersample`, and `4_All_Corrected`. |
| `clustering_replication.csv` | 6,000-sample (2,000/Dataset) 5-scenario K-Means (`Elbow`, `K=40`) & HDBSCAN replication + `source_id`/`hassh` purity and duplicate counts. |
| `silhouette_vs_k_s1.png` | K-Means silhouette vs. `K` (`5..40`) for Scenario 1 (`S1_Comprehensive`). |
| `clustering_runtime_per_scenario.png` | Clustering execution time per scenario across methods. |
| `what_this_shows.md` | Neutral summary generated strictly from the computed CSVs. |
