"""Models, data and run records shared by the analysis scripts."""
import csv
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tcmtools.answers import parse_elements, parse_pattern      # noqa: E402
from tcmtools.tasks import obesity_indices                      # noqa: E402

RESULTS = ROOT / "results"


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


MODEL_INFO = read_csv(ROOT / "docs" / "models.csv")
MODELS = [m["model"] for m in MODEL_INFO]
SHORT = {m["model"]: m["name_in_paper"] for m in MODEL_INFO}
PARAMS = {m["model"]: float(m["parameters_billion"]) for m in MODEL_INFO}
WEIGHTS = {m["model"]: float(m["weights_gib"]) for m in MODEL_INFO}     # GiB of GPU memory taken by the weights, as logged by vLLM
FAMILY = {m["model"]: m["family"] for m in MODEL_INFO}
CONTROL_MODELS = ["Qwen3.5-4B", "gemma-4-12B-it", "Qwen3.5-27B"]
SETS = ["tcmsd_dev", "tcmsd_confirm", "tcmsd_test", "obesity_dev", "obesity_confirm", "obesity_test"]
SEEDS = {s: (0,) if s.endswith("test") else (0, 1, 2) for s in SETS}
ELEMENTS = [("心", "Heart"), ("脾", "Spleen"), ("肝", "Liver"), ("肾", "Kidney"), ("痰", "Phlegm"), ("湿", "Dampness"), ("热", "Heat"),
            ("气滞", "Qi stagnation"), ("血瘀", "Blood stasis"), ("气虚", "Qi deficiency"), ("阳虚", "Yang deficiency")]
SYNDROMES = (ROOT / "data" / "tcmsd_syndromes.txt").read_text(encoding="utf-8").split()
VERDICTS = ["supported", "supported_kept", "unsupported", "unsupported_removed"]
is_tcmsd = lambda s: s.startswith("tcmsd")


@lru_cache(maxsize=None)
def cases(s):
    """TCM-SD: the case list of a set."""
    return read_csv(ROOT / "data" / f"{s}.csv")


@lru_cache(maxsize=None)
def reference(s):
    """TCM-SD: list of gold syndromes. Obesity: cases x 11 matrix."""
    if is_tcmsd(s):
        return [r["syndrome"] for r in cases(s)]
    raw, split = json.loads((ROOT / "data" / "obesity.json").read_text(encoding="utf-8")), s.split("_")[1]
    y = np.array([r["labels"] for r in raw["test_samples" if split == "test" else "train_samples"]], dtype=bool)
    return y[obesity_indices(split, len(y))][:, [raw["label_names"].index(zh) for zh, _ in ELEMENTS]]


def run_path(s, condition, model, seed):
    return RESULTS / "runs" / s / condition / f"{model}_seed{seed}.jsonl"


@lru_cache(maxsize=None)
def run(s, condition, model, seed):
    """Records of one run, in the order of reference(s)."""
    rows = [json.loads(x) for x in run_path(s, condition, model, seed).read_text(encoding="utf-8").splitlines()]
    assert [r["i"] for r in rows] == list(range(len(reference(s)))), (s, condition, model, seed)
    return rows


@lru_cache(maxsize=None)
def predictions(s, condition, model, seed):
    answers = [r["answer"] for r in run(s, condition, model, seed)]
    if is_tcmsd(s):
        return [parse_pattern(a, SYNDROMES) for a in answers]
    return np.array([parse_elements(a, [zh for zh, _ in ELEMENTS]) for a in answers], dtype=bool)


def checked_elements(s, model, seed, executed):
    """Obesity: elements of the zero-shot answer that were submitted for verification. executed: whether a verification call of the case was executed."""
    names, old = [zh for zh, _ in ELEMENTS], predictions(s, "zero_shot", model, seed)
    checked = np.zeros_like(old)
    for i, (r, done) in enumerate(zip(run(s, "tools", model, seed), executed)):
        for call in r["calls"] if done else []:
            if call["name"] == "zhengsu_hedui":
                a = call["args"] if isinstance(call["args"], dict) else {}
                e = a.get("elements") or a.get("names") or a.get("zhengsu")
                e = re.split(r"[、，,；;\s]+", e) if isinstance(e, str) else e
                e = {str(v).strip() for v in e or [] if str(v).strip()}
                checked[i] |= np.array([n in e for n in names]) if e else True
    return checked & old
