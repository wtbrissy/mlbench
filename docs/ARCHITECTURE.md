# Experiment architecture

Input validation → exact-row deduplication → stratified train/holdout split → per-fold preprocessing + training → rank by CV macro F1 → fit winner on training data → one held-out evaluation.

All transformations are fitted inside sklearn pipelines. Fold scores, seed, class-aware metrics and software versions are persisted. The leaderboard uses CV only; the holdout is not used for model selection. Conflicting feature duplicates are rejected. Suspect feature names are advisory, not proof of leakage.

Scope: tabular classification with i.i.d. random splitting. Grouped observations, temporal data, high-cardinality features, causal leakage, model calibration, nested tuning and production monitoring need separate treatment.
