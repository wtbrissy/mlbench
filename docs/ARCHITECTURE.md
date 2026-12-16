# Experiment architecture

Input validation → exact-row deduplication → stratified random or group-isolated holdout → per-fold preprocessing + training → rank by CV macro F1 → fit winner on training data → one held-out evaluation.

All transformations are fitted inside sklearn pipelines. Group-aware mode uses GroupShuffleSplit and StratifiedGroupKFold, excludes the group identifier from features, rejects train/holdout or fold overlap, and requires class representation in all folds. Results include software versions, seeds, fold-level scores, row counts and optional quality gate. Repeated evaluation on one holdout can itself overfit; use a separate final test set for important decisions.

Scope: tabular classification. Temporal/causal leakage, nested tuning, calibration, fairness evaluation, deployment and production monitoring are separate tasks. Exact duplicate removal and feature-name warnings are safeguards, not complete leakage detection.
