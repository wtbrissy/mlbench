"""Self-contained HTML benchmark report."""
from html import escape


def render_html(report: dict) -> str:
    rows = []
    for row in report["cv_leaderboard"]:
        score = row["macro_f1_mean"]
        bars = f'<span class="track"><span style="width:{score * 100:.2f}%"></span></span>'
        rows.append(f'<tr><td>{escape(row["model"])}</td><td>{bars} {score:.3f}</td>'
                    f'<td>{row["macro_f1_std"]:.3f}</td><td>{row["accuracy_mean"]:.3f}</td></tr>')
    winner = escape(report["selected_model"])
    holdout = report["holdout"]
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>MLBench experiment</title><style>
body{{font:15px system-ui;margin:40px auto;max-width:900px;padding:0 20px;color:#172438;background:#f5f7fa}}
section{{background:white;border:1px solid #d7e0eb;border-radius:12px;padding:24px;margin:18px 0}}
table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;padding:12px;border-bottom:1px solid #ddd}}
.track{{display:inline-block;width:100px;background:#e5edf8;height:8px;border-radius:9px}}
.track span{{display:block;background:#2163b4;height:100%;border-radius:9px}}
h1,h2{{letter-spacing:-.03em}} small{{color:#546477}}
</style><h1>MLBench · experiment</h1><small>Seed {report["seed"]} · {report["folds"]} folds · {report["train_rows"]} train / {report["holdout_rows"]} holdout rows</small>
<section><h2>Cross-validation leaderboard</h2><table><thead><tr><th>Model</th><th>Macro F1</th><th>Std dev</th><th>Accuracy</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section>
<section><h2>Held-out evaluation</h2><p>Selected model: <strong>{winner}</strong></p>
<p>Macro F1 {holdout["macro_f1"]:.3f} · Accuracy {holdout["accuracy"]:.3f} · Balanced accuracy {holdout["balanced_accuracy"]:.3f}</p>
<small>Only the CV winner is evaluated on the holdout. Random splits do not protect against temporal or group leakage.</small></section></html>"""
