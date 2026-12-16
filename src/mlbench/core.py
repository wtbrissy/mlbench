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
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def demo_dataset(name: str = "iris") -> tuple[pd.DataFrame, str]:
    loader = {"iris": load_iris, "wine": load_wine}[name]
    result = loader(as_frame=True)
    return result.frame, "target"


def benchmark(frame: pd.DataFrame, target: str, seed: int = 42,
              folds: int = 5, test_size: float = 0.25) -> dict[str, Any]:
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
    features = df.columns.drop(target).tolist()
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates()
    # Identical feature rows with different labels may cross a split. Require reconciliation.
    if df.duplicated(subset=features).any():
        raise ValueError("Identical feature records with conflicting labels; reconcile them before benchmarking")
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
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scorers = {"accuracy": "accuracy", "macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy"}
    # Avoid KNN failure for very small training folds.
    min_fold_train = len(X_train) - int(np.ceil(len(X_train) / folds))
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
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scorers, error_score="raise")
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
        "version": "0.1.0", "seed": seed, "folds": folds, "target": target,
        "selection_metric": "macro_f1", "rows_original": len(frame),
        "rows_after_exact_deduplication": len(df), "train_rows": len(X_train), "holdout_rows": len(X_test),
        "numeric_features": numeric, "categorical_features": categorical,
        "checks": {"exact_duplicates_removed": duplicate_rows, "review_potential_leakage_names": warning_names,
                   "preprocessing_fit_scope": "training fold only", "split": "stratified random"},
        "cv_leaderboard": rows, "selected_model": winner,
        "holdout": {"accuracy": float(accuracy_score(y_test, pred)),
                    "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
                    "balanced_accuracy": float(balanced_accuracy_score(y_test, pred))},
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
    }
