### What This Replication Shows (Generated Strictly from Computed Tables)

1. **Which design choices changed results most:** Across Datasets 1–3, moving from `0_Faithful` (macro-F1 `0.9959`, balanced acc `0.9958`) to `4_All_Corrected` (macro-F1 `0.2589`, balanced acc `0.3914`) caused the largest shift. Audit means: source_id leakage `0.7247`, duplicate feature rows `0.0000`, and majority-class accuracy on the original prior `0.7609`.
2. **Gradient boosting vs. Random Forest (faithful protocol):** Mean faithful technique macro-F1 — Random Forest `0.9961`, XGBoost `0.9957`, LightGBM `0.9944`, CatBoost `0.9950`.
3. **Whether Geo adds value:** Mean faithful technique macro-F1 — `Minimal` `0.9938`, `Contextual` `0.9962`, `Contextual+Geo` `0.9959`.
4. **CatBoost balanced accuracy:** Mean faithful technique balanced accuracy — CatBoost `0.9950` vs XGBoost `0.9956`, LightGBM `0.9944`, Random Forest `0.9961`.
5. **Clustering audit:** HDBSCAN mean `purity_source_id` across scenarios is `0.9309` with `2400` mean duplicate rows in the 6,000-row sample, indicating clusters align strongly with source/banner repetition.