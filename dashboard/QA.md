# Dashboard QA & Traceability Checklist

- **Sanitization Check:** PASSED (0 occurrences of `session_id, representative_commands, password_digest, top_usernames, C:\Users, gsk_` across 10 JSON files).
- **Traceability Assertions:** 8/8 PASSED.

| Section | JSON File | JSON Field | Results Source | Verified Value | Status |
|---|---|---|---|---|---|
| Dataset | `dataset.json` | `row_counts[sessions].actual_rows` | `results/audit/row_counts_vs_readme.csv` | `201112` | PASS |
| Labels | `labels.json` | `class_source_concentration[0].sessions` | `results/labels/class_source_concentration.csv` | `95583` | PASS |
| Baselines | `baselines.json` | `summary[0].raw_macro_f1_mean` | `results/baselines/baselines_summary.csv` | `0.35313594686124417` | PASS |
| Cascade | `cascade.json` | `tau_sweep_summary[0].coverage_mean` | `results/cascade/tau_sweep_summary.csv` | `1.0` | PASS |
| Novelty | `novelty.json` | `source_and_technique[0].auroc` | `results/novelty/novelty_source_and_technique.csv` | `0.9769089016646526` | PASS |
| Ablations | `ablations.json` | `feature_group_ablations[0].macro_f1` | `results/ablations/feature_group_ablations.csv` | `0.9859998157870499` | PASS |
| LLM Router | `llm_router.json` | `replay_summary.status` | `results/llm_router/replay_summary.json` | `EVALUATED` | PASS |
| SHAP | `explain.json` | `global_importance[0].mean_abs_shap` | `results/explain/shap_global_importance.csv` | `0.10498177899086088` | PASS |
