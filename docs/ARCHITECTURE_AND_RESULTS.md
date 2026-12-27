# System Architecture & Verified Implementation Summary

## 1. End-to-End Pipeline
1. **Data Audit (`src/data_audit.py` → `results/audit/`):** Verifies all 7 PHANTOMGRID tables (201,112 sessions; 1,394,981 events; 125,314 commands) against the README (0 mismatches).
2. **Weak Labelling (`rules/mitre_attack_rules.yaml` v2.0.0, `src/labels.py` → `results/labels/`):**
   - Command-bearing ML scope (`commands > 0`, 115,252 sessions): `EXEC_CHECK` (95,583), `DISCOVERY` (13,527, `sub_label` preserved), `T1098_T1136` (6,008), `T1105` (113), `RECON_PROTOCOL_PROBE` (16), `MANUAL_INTERACTIVE` (4), `JUNK_INPUT` (1, `<3` sources → `campaign_specific=True`, excluded from closed-set ML).
   - No-command sessions (`commands == 0`, 85,860 sessions): handled outside ML (`CREDENTIAL_STUFFING` 40,956; `SCAN_ONLY` 13,937; `AUTH_NO_CMD` 12,591; `BRUTE_FORCE` 10,096; `T1572_T1090_TUNNEL_ONLY` 8,280).
3. **Zero-Circularity Features (`src/features.py` → `results/features.parquet`):** 14 raw non-command features (`behaviour_only`, `fingerprint_only`, `full`), verified disjoint from `LABEL_RULE_INPUT_COLS` via `pytest` (`6/6` tests passing).
4. **Leak-Free Splits (`src/splits.py` → `results/splits/`):** 4 rolling-origin temporal folds (`accept_any`), 2 valid rolling-origin folds (`root_only_fallback`), and 4 ASN-grouped folds (`accept_any`), with zero `source_id`/`source_asn` overlap and untouched test sets.
5. **Stage 1 Baselines (`src/baselines.py` → `results/baselines/`):** Random Forest, LightGBM, XGBoost, and CatBoost across all folds and feature sets, reporting raw and source-balanced ($1/n_{\text{source}}$) metrics with 500-resample source-level group bootstrap 95% CIs.
6. **Calibration & Cascade (`src/cascade.py` → `results/cascade/`):** Compares `raw`, `temperature`, `isotonic`, `platt`, and `platt_prior_corrected` (selected on validation only) and sweeps $\tau \in [0.20, 0.95]$ across every fold.
7. **Open-Set Novelty (`src/novelty.py` → `results/novelty/`):** Source/campaign and technique holdouts ($\ge 100$ test sessions) using train-fit UMAP + HDBSCAN with DBCV, non-noise silhouette + coverage, 20-bootstrap ARI, and purity vs. `label`, `source_id`, and `hassh`.
8. **Offline LLM Router (`src/llm_router/` → `results/llm_router/`):** In-memory Debian 12 `ShellState` + top-50 regex rules (`96.03%` hit rate, `0.0458 ms`) + live Groq `openai/gpt-oss-20b` fallback (`18/23` succeeded, `939.63 ms`, `471.44` tokens, `$0.001446`, `4/4` consistency checks).
9. **Static Dashboard (`dashboard/`, `scripts/build_dashboard_data.py`, `scripts/verify_dashboard_qa.py`):** Offline HTML/CSS/JS/SVG site backed strictly by `results/` (`7/7` QA traceability & sanitization checks passed).
