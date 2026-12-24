"""Replays every recorded tool call of the tool-augmented runs and writes results/replay/<set>.csv.gz.

Needs the knowledge files and TCM-SD (see docs/reproduce.md). The columns disease_found and syndrome_under_disease of data/tcmsd_*.csv
come from the same lookup. For the obesity task it also writes how many checked elements were reported as supported or unsupported, per model.
"""
import csv
import gzip
import io
import sys
from collections import Counter

import numpy as np

from common import MODELS, RESULTS, SEEDS, VERDICTS, checked_elements, is_tcmsd, predictions, run
from tcmtools import tasks
from tcmtools import prompts as P

REPLAYED = ["tcmsd_confirm", "tcmsd_test", "obesity_confirm"]
FIELDS = {"tcmsd": ["model", "seed", "i", "declared_pattern_question", "lookup_executed", "disease_found", "n_candidates", "syndrome_in_candidates"],
          "obesity": ["model", "seed", "i", "verification_executed"]}


def replay_case(task, tools, i, calls):
    """Executes the calls of one case again, in the recorded order."""
    declared, executed, entries = False, set(), []
    find = type(task.lookup).find

    def recording(*names):
        got = find(task.lookup, *names)
        entries.extend(p for p in got if all(p is not q for q in entries))
        return got
    task.lookup.find = recording
    for c in calls:
        if c["name"] in P.SCOPE and tools.declared[i] == P.SCOPE[c["name"]]:
            executed.add(c["name"])
        tools.execute(i, c["name"], c["args"] if isinstance(c["args"], dict) else {})
        declared |= c["name"] == "tixing_panduan" and tools.declared[i] == "定证型"
    del task.lookup.find
    return declared, executed, entries


def write(path, fields, rows, compress=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(fields)
    w.writerows(rows)
    data = text.getvalue().encode("utf-8")
    path.write_bytes(gzip.compress(data, mtime=0) if compress else data)


def main(s):
    name, split = s.split("_")
    task = (tasks.TCMSD if is_tcmsd(s) else tasks.Obesity)(split)
    verdict = None if is_tcmsd(s) else np.array([task.verification.verdicts(x) for x in task.X], dtype=bool)
    rows, totals = [], []
    for m in MODELS:
        c = Counter()
        for seed in SEEDS[s]:
            tools = tasks.Tools(task, [task.chosen(r["answer"]) for r in run(s, "zero_shot", m, seed)])
            for i, r in enumerate(run(s, "tools", m, seed)):
                declared, executed, entries = replay_case(task, tools, i, r["calls"])
                if is_tcmsd(s):
                    cand = task.lookup.candidates_of(entries)
                    rows.append([m, seed, i, int(declared), int("bingzheng_fenxing" in executed), int(bool(entries)), len(cand), int(task.gold[i] in cand)])
                else:
                    rows.append([m, seed, i, int("zhengsu_hedui" in executed)])
            if verdict is not None:
                new = predictions(s, "tools", m, seed)
                checked = checked_elements(s, m, seed, [r[3] for r in rows[-len(new):]])
                for key, mask in zip(VERDICTS, (checked & verdict, checked & verdict & new, checked & ~verdict, checked & ~verdict & ~new)):
                    c[key] += int(mask.sum())
        totals.append([m, *(c[key] for key in VERDICTS)])
    write(RESULTS / "replay" / f"{s}.csv.gz", FIELDS[name], rows, compress=True)
    if verdict is not None:
        write(RESULTS / "replay" / f"{s}_verdict_counts.csv", ["model", *VERDICTS], totals)
    print(s, len(rows), "case-run pairs")


if __name__ == "__main__":
    for s in sys.argv[1:] or REPLAYED:
        main(s)
