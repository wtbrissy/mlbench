# MLBench

**A reproducible baseline before the next model.**

[![CI](https://github.com/wtbrissy/mlbench/actions/workflows/ci.yml/badge.svg)](https://github.com/wtbrissy/mlbench/actions/workflows/ci.yml)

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

## What v0.1 includes

- Logistic regression, random forest and k-nearest neighbors.
- Numerical imputation/scaling, categorical imputation and one-hot encoding inside pipelines.
- Exact duplicate removal, conflicting feature duplicate rejection, potential leakage-name warnings.
- Deterministic seeds, JSON results and standalone HTML report.
- Offline bundled scikit-learn datasets for reproducible examples.

Accuracy or F1 from a toy dataset is not a claim of real-world performance. The current split is random; time series and grouped data require their own splitting strategy. Warning names are heuristics, not complete leakage detection.

## Development

```bash
python -m unittest discover -s tests -v
```

[Architecture and limitations](docs/ARCHITECTURE.md)

MIT licensed, experimental v0.1.
