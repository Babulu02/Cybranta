# Cascaded Open-Set Triage of SSH Honeypot Logs

**PHANTOMGRID SSH Honeypot Dataset 2026 (v1.1)** — CPU-only, Python 3.11 reproducible research codebase.

## Architecture

1. **Stage 1 (Confidence-Gated Gradient Boosting):**
   - Classifiers: LightGBM (primary), XGBoost, HistGradientBoosting, Random Forest, Logistic Regression.
   - Trained strictly on non-leaking session, handshake, authentication, and tunnel-metadata features (never command text, `commands` counts, `files_written`, `injected_ssh_keys`, or `policy_decisions`).
   - One-vs-rest isotonic probability calibration fit strictly on the validation fold.
   - Confidence gate: sessions with `max(P(y|x)) < tau` are quarantined to Stage 2.

2. **Stage 2 (Density-Based Novelty Discovery):**
   - UMAP (`n_components=5`, `n_neighbors=15`, `min_dist=0.05`) + HDBSCAN (`min_cluster_size=15`, `min_samples=5`) on confidence-gated sessions.
   - Compared against HDBSCAN on raw scaled features (`hdbscan_raw`) and UMAP + K-Means (`umap_kmeans`).

## Rigor & Anti-Leakage Guarantees

- **Read-only dataset:** `.csv.gz` files in `AdaptiveRL-SSH-Honeypot-2026-v1.1/PHANTOMGRID-SSH-Honeypot-2026/data/` are read directly by `pandas` and never modified or extracted.
- **Regime stratification:** `root_only_fallback` (`shell_available=True`) and `accept_any` (`shell_available=True`) are evaluated separately.
- **Grouped + Temporal splits:** Zero `source_id` overlap across `train`, `val`, and `test`; all `train` sessions precede `val`, and all `val` sessions precede `test`.
- **Untouched test set:** Never resampled, deduplicated, or reweighted. All encoders, scalers, and calibrators are fit on `train` (or `val` for calibration) only.
- **5-seed reproducibility:** Seeds `[42, 101, 202, 303, 404]` configured in `config.yaml`.

## Directory Structure

```text
├── config.yaml                  # All hyperparameters, regimes, split quantiles, and seeds
├── src/
│   ├── eda.py                   # Exploratory data analysis -> results/eda_summary.json
│   ├── data_loader.py           # Non-leaking feature extraction & grouped-temporal splits
│   ├── preprocessing.py         # Train-only encoders, imputers, scalers, source-cap helper
│   ├── metrics.py               # Closed-set, calibration, OOD gating, and clustering metrics
│   ├── stage1_models.py         # Stage 1 classifiers & validation-only isotonic calibration
│   ├── stage2_novelty.py        # UMAP+HDBSCAN & clustering ablations
│   ├── run_experiments.py       # Full 5-seed experiment runner -> results/*.csv, *.json
│   └── generate_paper_assets.py # Summary tables & 300-DPI figures -> results/figures/
└── results/                     # Saved CSVs, JSONs, and figures
```

## How to Rerun

```powershell
# 1. Create and activate Python 3.11 virtual environment
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe pandas numpy scipy scikit-learn lightgbm xgboost umap-learn hdbscan pyyaml matplotlib seaborn

# 2. Run exploratory data analysis
.\.venv\Scripts\python.exe -m src.eda

# 3. Run full 5-seed experiments (saves CSVs and JSONs to results/)
.\.venv\Scripts\python.exe -u -m src.run_experiments

# 4. Generate summary tables and figures
.\.venv\Scripts\python.exe -m src.generate_paper_assets
```
