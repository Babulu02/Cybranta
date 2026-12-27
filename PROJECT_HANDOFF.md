# Project Handoff Report (Post-Circularity-Fix Audit)

*Verbatim config/YAML dumps and CSV tables are in [PROJECT_HANDOFF_APPENDIX.md](PROJECT_HANDOFF_APPENDIX.md) and [RESULTS_MANIFEST.md](RESULTS_MANIFEST.md).*

## Summary of Methodology Fixes Applied
1. **Zero Label/Feature Circularity (`src/features.py`, `tests/test_features.py`):** Removed `tunnel_requests`, `tun_distinct_dst`, `tun_distinct_ports`, `login_attempts`, `login_successes`, `distinct_usernames`, `authenticated`, `password_reuse_count`, `files_written`, `first_username`, `username_diversity`, `username_entropy`, `mean_password_length`, `pw_has_*`, `src_train_sessions`, and `src_train_active_days`. Verified empty intersection (`set(FULL_MODEL_COLS).isdisjoint(LABEL_RULE_INPUT_COLS)`) via `pytest`.
2. **ML Scope & Labels (`rules/mitre_attack_rules.yaml` v2.0.0, `src/labels.py`):** Restricted ML to `commands > 0` (`115,252` sessions); `85,860` no-command sessions handled outside ML. Added `EXEC_CHECK`, `MANUAL_INTERACTIVE`, `DISCOVERY` (with `sub_label`), and `JUNK_INPUT` (flagged `campaign_specific`, `<3` sources, excluded from closed-set ML). Removed `UNMATCHED_CMD`.
3. **Rolling-Origin & ASN Splits (`src/splits.py`):** 4 rolling-origin folds (`accept_any`), 2 valid rolling-origin folds (`root_only_fallback`), and 4 ASN-grouped folds (`accept_any`). Both raw and source-balanced (`1 / sessions_of_its_source`) metrics reported with 500-resample source-level group bootstrap CIs (`src/baselines.py`).
4. **Validation-Only Calibration & Cascade (`src/cascade.py`):** Added `platt_prior_corrected`; swept $\tau \in [0.20, 0.95]$ across all folds with CI plots (`cascade_curves_with_ci.png`).
5. **Novelty Holdouts (`src/novelty.py`):** Source/campaign and technique holdouts ($\ge 100$ test sessions) with purity vs. `label`, `source_id`, and `hassh`.
6. **LLM Router (`src/llm_router/run_replay.py`):** Marked `NOT_EVALUATED_NO_API_KEY` with `groq_model: null` and `run_utc: null`.
7. **Tests (`pytest -v`):** 6/6 tests passed in `10.48s`.
