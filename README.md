# MLBench

**A reproducible baseline before the next model.**

[![CI](https://github.com/wtbrissy/mlbench/actions/workflows/ci.yml/badge.svg)](https://github.com/wtbrissy/mlbench/actions/workflows/ci.yml)

![Actual generated dashboard](docs/demo/screenshot.png)

**[Download the interactive or standalone demo and packages from Releases](https://github.com/wtbrissy/mlbench/releases/latest).**



MLBench compares practical tabular classifiers with a fixed stratified holdout, train-only cross-validation, fold-local preprocessing, and transparent metrics.

## Quick start

```bash
pip install .
mlbench --demo iris --seed 42 --folds 5 --html benchmark.html
mlbench --csv my-data.csv --target label --output results.json --html results.html
```

Open the generated HTML report; JSON includes fold-level macro F1, CV mean and standard deviation, selected model, held-out metrics, seed, row counts and library versions.

```mermaid
flowchart LR
  A[Tabular data] --> B[Duplicate and target checks]
  B --> C[Stratified split]
  C --> D[Train-only cross validation]
  D --> E[Select CV winner]
  C --> F[Untouched holdout]
  E --> G[Final evaluation]
  F --> G
```

## What v0.2 includes

- Logistic regression, random forest and k-nearest neighbors.
- Numerical imputation/scaling, categorical imputation and one-hot encoding inside pipelines.
- Exact duplicate removal, conflicting feature duplicate rejection, potential leakage-name warnings.
- Deterministic seeds, JSON results and standalone HTML report.
- Offline bundled scikit-learn datasets for reproducible examples.

Accuracy or F1 from a toy dataset is not a claim of real-world performance. The current split is random; time series and grouped data require their own splitting strategy. Warning names are heuristics, not complete leakage detection.

## v0.2: Group isolation and quality gates

```bash
mlbench --csv my-data.csv --target label --group-column subject_id --folds 3 --html report.html
mlbench --demo wine --min-holdout-f1 0.75 --html benchmark.html
```

Grouped mode excludes the group ID from features and validates train/holdout and CV group separation. Quality gate failure exits with code 1. The demo dashboard uses the built-in wine dataset and actual model output; its performance is illustrative, not production validation.

Rebuild the dashboard with `python docs/demo/build.py` after installation.

## Development

```bash
python -m unittest discover -s tests -v
```

[Architecture and limitations](docs/ARCHITECTURE.md)

MIT licensed, v0.2 · limited-scope open-source release.
