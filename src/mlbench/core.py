"""Leakage-aware tabular classification experiments."""
from __future__ import annotations

import platform
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GroupShuffleSplit, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def demo_dataset(name: str = "iris") -> tuple[pd.DataFrame, str]:
    loader = {"iris": load_iris, "wine": load_wine}[name]
    result = loader(as_frame=True)
    return result.frame, "target"


def benchmark(frame: pd.DataFrame, target: str, seed: int = 42,
              folds: int = 5, test_size: float = 0.25, group_column: str | None = None) -> dict[str, Any]:
    """Run stratified CV on training data; evaluate only the CV winner on holdout."""
    if target not in frame:
        raise ValueError(f"Target column not found: {target}")
    if not frame.columns.is_unique or len(frame.columns) < 2:
        raise ValueError("Need unique column names and at least one feature")
    if folds < 2 or not 0 < test_size < 1:
        raise ValueError("Require folds >= 2 and 0 < test_size < 1")
    df = frame.copy()
    if df[target].isna().any():
        raise ValueError("Target contains missing values")
    if group_column is not None:
        if group_column == target or group_column not in df or df[group_column].isna().any():
            raise ValueError("Group column must exist, differ from the target and have no missing values")
    features = [c for c in df.columns if c not in {target, group_column}]
    if not features:
        raise ValueError("At least one non-group feature is required")
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates()
    # Identical feature rows with different labels may cross a split. Require reconciliation.
    if df.duplicated(subset=features).any():
        raise ValueError("Identical feature records (possibly conflicting labels); reconcile them before benchmarking")
    y = df[target]
    if y.nunique() < 2:
        raise ValueError("Classification requires at least two classes")
    if y.value_counts().min() < 2:
        raise ValueError("Each class needs at least two examples")
    X = df[features]
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in features if c not in numeric]
    if numeric and np.isinf(X[numeric].to_numpy(dtype=float)).any():
        raise ValueError("Infinite numeric features are not supported")
    # Missing categorical values and mixed Python types need consistent strings.
    for col in categorical:
        X = X.copy()
        X[col] = X[col].map(lambda x: str(x) if pd.notna(x) else np.nan)
    warning_names = [str(c) for c in features if any(t in str(c).lower() for t in
                     ("outcome", "future", "post_event", "label", "target"))]
    groups_train = None
    group_overlap = None
    if group_column:
        groups = df[group_column]
        if groups.nunique() <= folds:
            raise ValueError("Group split requires more distinct groups than CV folds")
        # Try a bounded set of deterministic group partitions; no holdout metric is used.
        for train_idx, test_idx in GroupShuffleSplit(n_splits=32, test_size=test_size, random_state=seed).split(X, y, groups):
            tr, te = y.iloc[train_idx], y.iloc[test_idx]
            if tr.nunique() == y.nunique() and te.nunique() == y.nunique():
                X_train, X_test, y_train, y_test = X.iloc[train_idx], X.iloc[test_idx], tr, te
                groups_train = groups.iloc[train_idx]
                group_overlap = len(set(groups_train) & set(groups.iloc[test_idx]))
                if group_overlap == 0 and groups_train.nunique() >= folds:
                    break
        else:
            raise ValueError("No valid group holdout split found; adjust test size or groups")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y)
    if y_train.value_counts().min() < folds or y_test.nunique() < y.nunique():
        raise ValueError("Split has too few examples per class; reduce folds or adjust test size")
    transforms = []
    if numeric:
        transforms.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler())
        ]), numeric))
    if categorical:
        transforms.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    cv = (StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
          if group_column else StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed))
    cv_splits = list(cv.split(X_train, y_train, groups_train)) if group_column else list(cv.split(X_train, y_train))
    if any(y_train.iloc[tr].nunique() < y.nunique() or y_train.iloc[va].nunique() < y.nunique()
           for tr, va in cv_splits):
        raise ValueError("At least one training or validation fold lacks a class; adjust groups/folds")
    if group_column and any(set(groups_train.iloc[tr]) & set(groups_train.iloc[va]) for tr, va in cv_splits):
        raise ValueError("Unexpected group overlap in cross-validation")
    scorers = {"accuracy": "accuracy", "macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy"}
    # Avoid KNN failure for very small training folds.
    min_fold_train = min(len(tr) for tr, _ in cv_splits)
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1),
        "knn": KNeighborsClassifier(n_neighbors=max(1, min(5, min_fold_train))),
    }
    rows = []
    pipelines = {}
    from sklearn.base import clone
    for name, model in models.items():
        pre = ColumnTransformer(transforms)
        pipeline = Pipeline([("preprocess", clone(pre)), ("model", model)])
        scores = cross_validate(pipeline, X_train, y_train, cv=cv_splits, scoring=scorers, error_score="raise")
        rows.append({
            "model": name,
            **{f"{metric}_mean": float(np.mean(scores[f"test_{metric}"])) for metric in scorers},
            "macro_f1_std": float(np.std(scores["test_macro_f1"])),
            "fold_macro_f1": [float(x) for x in scores["test_macro_f1"]],
        })
        pipelines[name] = pipeline
    rows.sort(key=lambda r: (-r["macro_f1_mean"], r["model"]))
    winner = rows[0]["model"]
    pred = pipelines[winner].fit(X_train, y_train).predict(X_test)
    return {
        "version": "0.2.0", "seed": seed, "folds": folds, "target": target,
        "selection_metric": "macro_f1", "rows_original": len(frame),
        "rows_after_exact_deduplication": len(df), "train_rows": len(X_train), "holdout_rows": len(X_test),
        "numeric_features": numeric, "categorical_features": categorical,
        "checks": {"exact_duplicates_removed": duplicate_rows, "review_potential_leakage_names": warning_names,
                   "preprocessing_fit_scope": "training fold only",
                   "split": "group holdout / stratified group CV" if group_column else "stratified random",
                   "group_column": group_column, "holdout_group_overlap": group_overlap},
        "cv_leaderboard": rows, "selected_model": winner,
        "holdout": {"accuracy": float(accuracy_score(y_test, pred)),
                    "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
                    "balanced_accuracy": float(balanced_accuracy_score(y_test, pred))},
        "feature_count": len(features),
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
    }
