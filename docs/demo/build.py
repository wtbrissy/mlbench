from pathlib import Path
import json
from mlbench.core import demo_dataset, benchmark
from mlbench.report import render_html

root=Path(__file__).resolve().parent
data,target=demo_dataset("wine")
result=benchmark(data,target,seed=42,folds=5)
(root/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
(root/"index.html").write_text(render_html(result),encoding="utf-8")
