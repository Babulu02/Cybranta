# Base Paper Comparison Report

**Comparison Target:** AlJuhaiman, H.A., et al., *Electronics* 2026, 15, 2900 (`refs/base_paper.pdf`) vs. our zero-circularity cascaded triage pipeline on PHANTOMGRID SSH Honeypot 2026 v1.1.  
**Pre-Registration:** [preregistration.md](preregistration.md) (locked before execution; zero post-hoc changes).  
**Reproducibility:** Executed via [notebooks/15_base_paper_comparison.ipynb](../../notebooks/15_base_paper_comparison.ipynb) (`950.85 s`, `exit=0`) importing [src/base_paper_comparison.py](../../src/base_paper_comparison.py).

---

## 1. Plain Verdict (Tier 1 Rule)

Under the pre-registered Tier 1 verdict rules on identical PHANTOMGRID test sessions, the overall verdict is **`MIXED`**. On the four primary raw cells, our pipeline **OUTPERFORMS** the faithful base-paper re-implementation on `balanced_accuracy` for both `rolling_accept_any` (`random_forest`, `+0.1195`, 95% CI `[+0.0051, +0.2184]`) and `asn_accept_any` (`lightgbm`, `+0.2334`, 95% CI `[+0.0124, +0.4107]`), while showing **`NO SIGNIFICANT DIFFERENCE`** on raw `macro_f1` for `rolling_accept_any` (`random_forest`, `+0.0943`, 95% CI `[-0.1565, +0.5006]`) and `asn_accept_any` (`xgboost`, `+0.0810`, 95% CI `[-0.0795, +0.2450]`). Notably, our `catboost` model **UNDERPERFORMS** the base-paper `catboost` re-implementation on `rolling_accept_any` raw `balanced_accuracy` (`-0.2052`, CI `[-0.2721, -0.0030]`) and raw `mcc` (`-0.4521`, CI `[-0.5845, -0.0181]`).

---

## 2. Tier 1: Valid Head-to-Head on Identical PHANTOMGRID Test Sessions

Source: `tier1_paired_diffs.csv`, `tier1_verdict.json`, `head_to_head_base_models.csv`, `feature_adaptation_map.csv` (`n_boot = 1000`, `ours - theirs`).

| Design | Model | Metric | Raw Diff Mean (95% CI) | Raw Verdict | SrcBal Diff Mean (95% CI) | SrcBal Verdict |
|---|---|---|---|---|---|---|
| `rolling_accept_any` | `random_forest` | `macro_f1` *(primary)* | `+0.0943` `[-0.1565, +0.5006]` | `NO SIGNIFICANT DIFFERENCE` | `-0.0761` `[-0.2036, +0.2098]` | `NO SIGNIFICANT DIFFERENCE` |
| `rolling_accept_any` | `random_forest` | `balanced_accuracy` *(primary)* | `+0.1195` `[+0.0051, +0.2184]` | `OUTPERFORMS` | `+0.0327` `[-0.0166, +0.0865]` | `NO SIGNIFICANT DIFFERENCE` |
| `rolling_accept_any` | `random_forest` | `mcc` | `+0.3276` `[-0.0278, +0.7896]` | `NO SIGNIFICANT DIFFERENCE` | `-0.0046` `[-0.0715, +0.0698]` | `NO SIGNIFICANT DIFFERENCE` |
| `rolling_accept_any` | `xgboost` | `macro_f1` | `+0.0557` `[-0.2441, +0.3543]` | `NO SIGNIFICANT DIFFERENCE` | `+0.0424` `[-0.1608, +0.2808]` | `NO SIGNIFICANT DIFFERENCE` |
| `rolling_accept_any` | `xgboost` | `balanced_accuracy` | `+0.1125` `[-0.1060, +0.2932]` | `NO SIGNIFICANT DIFFERENCE` | `+0.1194` `[-0.0296, +0.2980]` | `NO SIGNIFICANT DIFFERENCE` |
| `rolling_accept_any` | `lightgbm` | `macro_f1` | `+0.1032` `[-0.1217, +0.3655]` | `NO SIGNIFICANT DIFFERENCE` | `+0.1289` `[+0.0044, +0.2611]` | `OUTPERFORMS` |
| `rolling_accept_any` | `catboost` | `balanced_accuracy` | `-0.2052` `[-0.2721, -0.0030]` | `UNDERPERFORMS` | `-0.1074` `[-0.1546, +0.0326]` | `NO SIGNIFICANT DIFFERENCE` |
| `rolling_accept_any` | `catboost` | `mcc` | `-0.4521` `[-0.5845, -0.0181]` | `UNDERPERFORMS` | `-0.0379` `[-0.1188, +0.0321]` | `NO SIGNIFICANT DIFFERENCE` |
| `asn_accept_any` | `xgboost` | `macro_f1` *(primary)* | `+0.0810` `[-0.0795, +0.2450]` | `NO SIGNIFICANT DIFFERENCE` | `+0.1501` `[+0.0252, +0.2634]` | `OUTPERFORMS` |
| `asn_accept_any` | `lightgbm` | `balanced_accuracy` *(primary)* | `+0.2334` `[+0.0124, +0.4107]` | `OUTPERFORMS` | `+0.2761` `[+0.1042, +0.4502]` | `OUTPERFORMS` |
| `asn_accept_any` | `lightgbm` | `macro_f1` | `+0.1597` `[-0.0346, +0.3054]` | `NO SIGNIFICANT DIFFERENCE` | `+0.2146` `[+0.0919, +0.3419]` | `OUTPERFORMS` |
| `asn_accept_any` | `lightgbm` | `mcc` | `+0.2318` `[-0.4135, +0.6489]` | `NO SIGNIFICANT DIFFERENCE` | `+0.1814` `[+0.1264, +0.2379]` | `OUTPERFORMS` |

---

## 3. Tier 2: Published Base-Paper Numbers (Informational Only — NOT COMPARABLE)

Source: `tier2_informational.csv` and `base_paper_reference.csv` (base paper Table 4, p. 11, 8 classes). **Every row below is `NOT COMPARABLE` due to different dataset, label taxonomy, class count, and split protocol.**

| Design | Model | Metric | Our Raw Mean (95% CI) | Base Paper Range | CI Position | Comparability |
|---|---|---|---|---|---|---|
| `rolling_accept_any` | `Random Forest` | `accuracy` | `0.7346` `[0.4004, 0.9971]` | `[0.5540, 0.7271]` | `WITHIN` | `NOT COMPARABLE` |
| `rolling_accept_any` | `Random Forest` | `balanced_accuracy` | `0.9124` `[0.7416, 0.9925]` | `[0.5898, 0.6481]` | `ABOVE` | `NOT COMPARABLE` |
| `rolling_accept_any` | `Random Forest` | `macro_f1` | `0.7370` `[0.5011, 0.9486]` | `[0.5739, 0.6458]` | `WITHIN` | `NOT COMPARABLE` |
| `rolling_accept_any` | `XGBoost` | `balanced_accuracy` | `0.7654` `[0.6083, 0.9668]` | `[0.7212, 0.7652]` | `WITHIN` | `NOT COMPARABLE` |
| `rolling_accept_any` | `LightGBM` | `macro_f1` | `0.4233` `[0.3087, 0.9064]` | `[0.6522, 0.7087]` | `WITHIN` | `NOT COMPARABLE` |
| `rolling_accept_any` | `CatBoost` | `balanced_accuracy` | `0.7994` `[0.5778, 0.8356]` | `[0.7693, 0.8178]` | `WITHIN` | `NOT COMPARABLE` |
| `asn_accept_any` | `XGBoost` | `macro_f1` | `0.5215` `[0.3630, 0.6341]` | `[0.6462, 0.7183]` | `BELOW` | `NOT COMPARABLE` |
| `asn_accept_any` | `LightGBM` | `macro_f1` | `0.5016` `[0.3543, 0.6354]` | `[0.6522, 0.7087]` | `BELOW` | `NOT COMPARABLE` |
| `asn_accept_any` | `CatBoost` | `balanced_accuracy` | `0.4935` `[0.3341, 0.6393]` | `[0.7693, 0.8178]` | `BELOW` | `NOT COMPARABLE` |

---

## 4. Clustering Comparison

### 4(a). Base-Paper 5-Scenario Replay on PHANTOMGRID (`n = 6,000`, 3 equal time periods)
Source: `clustering_scenario_replay.csv`, `clustering_scenario_map.csv`.

| Scenario | Method | Clusters | Noise | Sil (non-noise) | Sil (noise-incl.) | DBCV | Bootstrap ARI | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_Comprehensive` | `KMeans_K40` / `HDBSCAN` | `40` / `34` | `0.000` / `0.036` | `0.5395` / `0.2877` | `0.5395` / `0.2565` | `-0.4527` / `0.7760` | `0.7093` / `0.9908` | `0.550` / `1.079` |
| `S2_Temporal_Patterns` | `KMeans_K40` / `HDBSCAN` | `40` / `32` | `0.000` / `0.031` | `0.5349` / `0.2834` | `0.5349` / `0.2545` | `-0.5427` / `0.8049` | `0.7820` / `0.9887` | `0.494` / `0.936` |
| `S3_Infrastructure_Focus` | `KMeans_K40` / `HDBSCAN` | `39` / `13` | `0.000` / `0.011` | `0.9990` / `0.9972` | `0.9990` / `0.9856` | `1.0000` / `0.9816` | `1.0000` / `0.9992` | `0.390` / `1.045` |
| `S4_Victim_Targeting` | `KMeans_K40` / `HDBSCAN` | `25` / `10` | `0.000` / `0.008` | `0.9998` / `0.9997` | `0.9998` / `0.9922` | `1.0000` / `0.6765` | `1.0000` / `0.9969` | `0.460` / `1.081` |
| `S5_Time_Agent_Corr` | `KMeans_K40` / `HDBSCAN` | `40` / `231` | `0.000` / `0.120` | `0.5399` / `0.5623` | `0.5399` / `0.3789` | `-0.3693` / `0.6192` | `0.7681` / `0.3553` | `0.421` / `0.542` |

### 4(b). Our Stage 2 Residual Clustering (`results/brf_optics/optics_vs_hdbscan.csv`, `n_residual = 12,025`)

| Method | Clusters | Coverage | Noise Ratio | DBCV (non-noise) | Sil (non-noise / incl.) | Bootstrap ARI | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OPTICS_xi` | `136` | `0.3390` | `0.6610` | `0.6463` | `0.7920` / `-0.3798` | `0.6143` | `44.27` |
| `HDBSCAN` (natural) | `191` | `0.7221` | `0.2779` | `0.4247` | `0.5974` / `+0.1562` | `0.6903` | `0.56` |
| `HDBSCAN_matched_coverage` | `171` | `0.3390` | `0.6610` | `0.7676` | `0.7434` / `-0.4036` | `NA` | `0.56` |

---

## 5. CPU Inference Latency (`our_latency.csv`)

| Design | Model | ms per 1,000 Sessions (mean ± std) | Sessions / sec (mean) |
|---|---|---:|---:|
| `rolling_accept_any` | `catboost` | `2.07 ± 1.59` | `666,265` |
| `rolling_accept_any` | `xgboost` | `6.37 ± 3.08` | `226,889` |
| `rolling_accept_any` | `random_forest` | `32.86 ± 43.90` | `73,878` |
| `rolling_accept_any` | `lightgbm` | `36.93 ± 27.03` | `92,989` |
| `asn_accept_any` | `catboost` | `1.88 ± 1.13` | `645,352` |
| `asn_accept_any` | `xgboost` | `10.95 ± 1.59` | `92,941` |
| `asn_accept_any` | `random_forest` | `26.56 ± 34.57` | `85,158` |
| `asn_accept_any` | `lightgbm` | `70.56 ± 9.31` | `14,374` |

---

## 6. Limitations Coverage (`limitations_coverage.csv`)

| Source | Item | Status | Evidence File | Caveat |
|---|---|---|---|---|
| Base Paper Sec 6.5 | IP-to-location accuracy / AS reputation | Covered | `results/ablations/geo_sensitivity.csv` | Quantified AS-registration country vs ASN ablation. |
| Base Paper Sec 6.5 | Dynamic feature cardinality (embeddings) | Partly | `src/features.py` | Frequency + rare grouping + UMAP 5D; no Word2Vec/Transformer embeddings. |
| Base Paper Sec 6.5 | Class imbalance & undersampling optimism | Covered | `results/base_protocol_replay/ablation_ladder.csv` | Test never resampled; quantified `0.972 -> 0.737` inflation. |
| Base Paper Sec 7.2 | Transition to real-time streaming | Not covered | `NA` | Offline batch replay only. |
| Base Paper Sec 7.2 | Automated model selection | Partly | `results/cascade/calibration_summary.csv` | Val-selected calibrator and `tau`; fixed model families. |
| Base Paper Sec 7.2 | Cascaded gate -> HDBSCAN | Covered | `results/cascade/cascade_tau_sweep.csv` | Non-degenerate on `root_only_fallback`; degenerate on `accept_any`. |
| Base Paper Sec 7.2 | Explainable AI (SHAP + LLM) | Covered | `results/explain/shap_global_importance.csv` | TreeExplainer SHAP; LLM router hit Groq rate limits on 2nd run. |
| Base Paper Sec 7.2 | Advanced Transformer log embeddings | Not covered | `NA` | Tabular + UMAP embeddings used instead. |
| Base Paper Sec 7.2 | STIX 2.1 bundle export | Covered | `results/stix/summary_bundle.json` | 20 cluster bundles + summary validated with `stix2-validator`. |
| Our Review | Source/temporal leakage in random splits | Covered | `results/splits/splits_summary.json` | Zero source overlap + rolling-origin & ASN-grouped folds. |
| Our Review | Label-feature circularity | Covered | `tests/test_features.py` | Empty intersection between model inputs and label-rule inputs. |
| Our Review | Missing MCC, PR-AUC, and source-level CIs | Covered | `results/base_paper_comparison/our_full_metric_grid.csv` | All 6 metrics + 200/1000-resample source bootstrap CIs reported. |

---

## 7. Unfavourable Results & Non-Improvements

1. **CatBoost underperforms on `rolling_accept_any`:** Our CatBoost configuration significantly **UNDERPERFORMS** the base-paper CatBoost re-implementation on raw `balanced_accuracy` (`-0.2052`, CI `[-0.2721, -0.0030]`) and raw `mcc` (`-0.4521`, CI `[-0.5845, -0.0181]`).
2. **Wide Macro-F1 CIs crossing zero:** All four models show `NO SIGNIFICANT DIFFERENCE` on raw `macro_f1` in Tier 1 on both `rolling_accept_any` and `asn_accept_any` due to fold-to-fold source concentration (`test_sources` as low as 1–2 for `EXEC_CHECK` on Fold 4).
3. **RF source-balanced Macro-F1 & MCC on `rolling_accept_any`:** Negative point estimates (`-0.0761` Macro-F1, `-0.0046` MCC) with CIs crossing zero.
4. **Degenerate cascade gate on `accept_any`:** Stage 1 calibration gate collapses to `tau = 0.30` (100% coverage, 0% workload reduction) on `accept_any`, only operating non-degenerately on `rolling_root_only`.
5. **High-noise clustering in `S5_Time_Agent_Corr`:** HDBSCAN fragments into `231` clusters with `0.3553` bootstrap ARI, and `S3`/`S4` K-Means (`0.999` silhouette) reflect one-hot categorical partitions rather than continuous density structure.
6. **LLM fallback rate-limit failure on 2nd run:** Back-to-back notebook execution hit Groq free-tier rate limits (`1/67 = 1.49%` fallback success vs `58/67 = 86.57%` on the prior CLI run).

---

## 8. Caveats

1. **Unvalidated weak labels:** `validation_sheet.csv` (`100` sessions) has `0/100` manual labels filled; all labels are regex/rule-derived weak labels.
2. **Single sensor:** PHANTOMGRID is collected from a single Cowrie SSH/Telnet honeypot sensor over 81 days, not multi-sensor enterprise SIEM telemetry.
3. **Fewer classes:** Our command-bearing ML scope has `7` classes (`6` after excluding `< 3`-source `JUNK_INPUT`), vs `8` MITRE classes in the base paper.
4. **Feature adaptation differences:** PHANTOMGRID lacks `agent.name`, true IPv4 integers (pseudonymised), Wazuh `rule.firedtimes`, and non-leaking `dstuser` (username is a label-rule input for no-command sessions).
5. **Small fold counts:** `rolling_accept_any` and `asn_accept_any` have `4` folds (`rolling_root_only` has `2` valid folds), limiting statistical power for fold-level stds.
