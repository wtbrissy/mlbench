"""Self-contained experiment dashboard with real CV fold results."""
from html import escape


def render_html(report: dict) -> str:
    rows = []
    for row in report["cv_leaderboard"]:
        score = row["macro_f1_mean"]
        bars = f'<span class="track"><span style="width:{score * 100:.2f}%"></span></span>'
        fold = " ".join(f'<i style="height:{x*36:.1f}px" title="{x:.3f}"></i>' for x in row["fold_macro_f1"])
        rows.append(f'<tr><td>{escape(row["model"].replace("_"," ").title())}</td><td>{bars} {score:.3f}</td>'
                    f'<td class="fold">{fold}</td><td>{row["macro_f1_std"]:.3f}</td><td>{row["accuracy_mean"]:.3f}</td></tr>')
    winner = escape(report["selected_model"].replace("_"," ").title())
    holdout = report["holdout"]
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>MLBench · Experiment dashboard</title><style>
*{{box-sizing:border-box}}body{{font:15px system-ui;margin:0;color:#182b40;background:#edf2f7}}main{{max-width:1150px;margin:auto;padding:36px 28px}}
section,.metric{{background:white;border:1px solid #d4e0eb;border-radius:13px;padding:22px}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:24px 0}}
.metric b{{font-size:29px;display:block}}table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;padding:13px;border-bottom:1px solid #e1e9f0}}
.track{{display:inline-block;width:94px;background:#dce8f4;height:8px;border-radius:9px}}.track span{{display:block;background:#2163b4;height:100%;border-radius:9px}}
.fold{{white-space:nowrap}}.fold i{{display:inline-block;width:9px;margin-right:3px;background:#4c96ca;border-radius:3px;vertical-align:bottom}}
h1,h2{{letter-spacing:-.035em;margin:0 0 12px}}small,p{{color:#52677c}}.flag{{display:inline-block;padding:6px 10px;background:#dfefe7;color:#227653;border-radius:6px}}
@media(max-width:700px){{.metrics{{grid-template-columns:1fr 1fr}}main{{padding:16px}}}}
</style><main><header><small>MLBENCH V0.2 · REPRODUCIBLE BASELINE</small><h1>Experiment dashboard</h1><p>Seed {report["seed"]} · {report["folds"]} folds · {report["train_rows"]} train / {report["holdout_rows"]} holdout rows</p></header>
<div class="metrics"><div class="metric"><small>Holdout macro F1</small><b>{holdout["macro_f1"]:.3f}</b></div><div class="metric"><small>Holdout accuracy</small><b>{holdout["accuracy"]:.3f}</b></div><div class="metric"><small>Balanced accuracy</small><b>{holdout["balanced_accuracy"]:.3f}</b></div><div class="metric"><small>Models evaluated</small><b>{len(report["cv_leaderboard"])}</b></div></div>
<section><h2>Cross-validation leaderboard</h2><p>Ranked by train-only CV macro F1 · bars show individual folds</p><table><thead><tr><th>Model</th><th>Mean macro F1</th><th>Fold scores</th><th>Std dev</th><th>Accuracy</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>
<section style="margin-top:16px"><h2>Held-out evaluation</h2><span class="flag">CV-selected model</span><h3>{winner}</h3><p>Split: {escape(report["checks"]["split"])} · Feature preprocessing fitted inside each training fold.</p><small>Only the CV winner is evaluated on the holdout. Results from the demonstration dataset are not evidence of production performance.</small></section></main></html>"""
