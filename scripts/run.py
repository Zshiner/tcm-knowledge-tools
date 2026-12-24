"""Runs one model on one set under one condition and stores the answers in results/runs/.

python scripts/run.py --model <model directory> --url http://127.0.0.1:8000/v1 --task tcmsd --split confirm --condition tools --seed 0
The zero-shot answers of the same model, set and seed are generated first if they are missing.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tcmtools import tasks, workflow          # noqa: E402
from tcmtools.llm import Model                # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True)
p.add_argument("--url", required=True)
p.add_argument("--mode", choices=["raw", "chat"], default="raw", help="see docs/models.csv")
p.add_argument("--sampling", type=json.loads, help="JSON; default: generation_config.json of the model")
p.add_argument("--task", choices=["tcmsd", "obesity"], required=True)
p.add_argument("--split", choices=["dev", "confirm", "test"], required=True)
p.add_argument("--condition", choices=["zero_shot", *workflow.CONDITIONS], required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--workers", type=int, default=96)
p.add_argument("--out", type=Path, default=ROOT / "results" / "runs")
a = p.parse_args()

model = Model(a.model, a.url, a.mode, a.seed, a.workers, a.sampling)
task = (tasks.TCMSD if a.task == "tcmsd" else tasks.Obesity)(a.split, placebo=a.condition == "placebo")
path = lambda condition: a.out / f"{a.task}_{a.split}" / condition / f"{model.name}_seed{a.seed}.jsonl"


def save(condition, rows):
    path(condition).parent.mkdir(parents=True, exist_ok=True)
    path(condition).write_text("".join(json.dumps({"i": i, **r}, ensure_ascii=False) + "\n" for i, r in enumerate(rows)), encoding="utf-8")


if path("zero_shot").exists():
    zero_shot = [json.loads(x)["answer"] for x in path("zero_shot").read_text(encoding="utf-8").splitlines()]
else:
    zero_shot = workflow.ask(model, task.questions)
    save("zero_shot", [{"answer": x} for x in zero_shot])
if a.condition != "zero_shot":
    rows = workflow.run(model, task, a.condition, zero_shot)
    save(a.condition, [{"answer": r["final"], **({"calls": r["calls"]} if "calls" in r else {})} for r in rows])
print("tokens:", model.usage)
