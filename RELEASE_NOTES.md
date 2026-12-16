# mlbench 0.2.0

## v0.2: Group isolation and quality gates

```bash
mlbench --csv my-data.csv --target label --group-column subject_id --folds 3 --html report.html
mlbench --demo wine --min-holdout-f1 0.75 --html benchmark.html
```

Grouped mode excludes the group ID from features and validates train/holdout and CV group separation. Quality gate failure exits with code 1. The demo dashboard uses the built-in wine dataset and actual model output; its performance is illustrative, not production validation.

Rebuild the dashboard with `python docs/demo/build.py` after installation.


Release scope: local, single-operator workflows. Browser demo checks, package builds and cross-version unit tests run in CI. Not a certification of enterprise deployments, security or production performance. See README and architecture documentation for limitations.
