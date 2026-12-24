"""Statistics of the paper, computed from the stored answers. Writes results/statistics.json. No model or knowledge file is needed.

Intervals: paired bootstrap (10,000 resamples). P values: paired permutation tests (10,000 permutations). On TCM-SD, records of the same
disease are resampled or swapped together, because their results are correlated; on the obesity task, the unit is the case. With three
seeds, all runs of a unit stay together and the statistic is averaged over the seeds. Holm correction over the 16 models.
case_level() repeats the TCM-SD analysis with the single case as the unit.
"""
import csv
import gzip
import json
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.stats import spearmanr

from common import (CONTROL_MODELS, ELEMENTS, MODELS, RESULTS, ROOT, SEEDS, SETS, VERDICTS, cases, checked_elements, is_tcmsd, obesity_indices, parse_elements, predictions, read_csv, reference, run, run_path)

DRAWS = 10000                                            # bootstrap resamples and permutations
PAIRS = [("Qwen3.5-4B", "Qwen3.5-27B"), ("Qwen3.5-9B", "Qwen3.5-27B"), ("gemma-4-12B-it", "gemma-4-31B-it"),
         ("granite-4.2-8b", "granite-4.2-30b"), ("gemma-4-E4B-it", "gemma-4-31B-it"), ("Qwen3.5-2B", "Qwen3.5-27B")]
CONTROLS = {"tcmsd_confirm": ["fixed_type", "placebo", "self_listed", "self_review"],
            "obesity_confirm": ["fixed_type", "placebo", "self_review", "one_sentence"]}
ERRORS = ["no parsable answer", "lookup not executed", "no matching disease", "wrong disease retrieved", "knowledge gap", "not selected"]


# ---------------------------------------------------------------- scores and tests
def score(s, pred):
    """Counts per case: correct (TCM-SD), or true positives, false positives and false negatives of each element (obesity)."""
    y = reference(s)
    if is_tcmsd(s):
        return np.array([p == g for p, g in zip(pred, y)], dtype=float)[:, None]
    return np.concatenate([y & pred, ~y & pred, y & ~pred], 1).astype(float)


@lru_cache(maxsize=None)
def counts(s, condition, model, seed):
    return score(s, predictions(s, condition, model, seed))


def metric(s, c, n):
    """Accuracy or Macro-F1 from summed counts (last axis)."""
    if is_tcmsd(s):
        return c[..., 0] / n
    k = len(ELEMENTS)
    tp, den = c[..., :k], 2 * c[..., :k] + c[..., k:2 * k] + c[..., 2 * k:]
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0).mean(-1)


def units(s):
    """Unit of resampling of each case: the recorded disease (TCM-SD) or the case itself (obesity)."""
    return np.unique([int(r["disease_group"]) for r in cases(s)], return_inverse=True)[1] if is_tcmsd(s) else np.arange(len(reference(s)))


@lru_cache(maxsize=None)
def resamples(n):
    r = np.random.RandomState(0)
    return np.stack([np.bincount(r.randint(0, n, n), minlength=n) for _ in range(DRAWS)]).astype(float)


@lru_cache(maxsize=None)
def swaps(n):
    return (np.random.RandomState(1).rand(DRAWS, n) < 0.5).astype(float)


def paired(s, new, old, test=True, unit=None, seeds=False):
    """new, old: counts per case, one array per seed. unit: unit of each case, by default units(s). seeds: resample the seeds as well."""
    unit = units(s) if unit is None else unit
    n, k = len(unit), unit.max() + 1
    total = lambda a: np.stack([np.bincount(unit, a[:, j], k) for j in range(a.shape[1])], 1)         # counts per unit
    new, old = [total(a) for a in new], [total(a) for a in old]
    v1, v0 = (float(np.mean([metric(s, a.sum(0), n) for a in arm])) for arm in (new, old))
    w = resamples(k)
    size = w @ np.bincount(unit, minlength=k)
    boot = np.stack([metric(s, w @ a, size) - metric(s, w @ b, size) for a, b in zip(new, old)])
    if seeds:
        boot = np.take_along_axis(boot, np.random.RandomState(2).randint(0, len(new), boot.shape), 0)
    lo, hi = np.percentile(boot.mean(0), [2.5, 97.5])
    out = {"old": v0, "new": v1, "diff": v1 - v0, "lo": float(lo), "hi": float(hi), "n": n}
    if test:
        z, null = swaps(k), 0
        for a, b in zip(new, old):
            d = z @ (b - a)
            null = null + metric(s, a.sum(0) + d, n) - metric(s, b.sum(0) - d, n)
        out["p"] = float((1 + np.sum(np.abs(null / len(new)) >= abs(v1 - v0) - 1e-9)) / (DRAWS + 1))
    return out


def holm(p):
    adjusted, running = np.empty(len(p)), 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - k) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


arms = lambda s, m, condition: [counts(s, condition, m, k) for k in SEEDS[s]]


# ---------------------------------------------------------------- primary comparison and small versus large models
def primary():
    out = {}
    for s in SETS:
        rows = {m: paired(s, arms(s, m, "tools"), arms(s, m, "zero_shot")) for m in MODELS}
        for m, p in zip(MODELS, holm([rows[m]["p"] for m in MODELS])):
            rows[m]["p_holm"] = p
            rows[m]["by_seed"] = [paired(s, [counts(s, "tools", m, k)], [counts(s, "zero_shot", m, k)], test=False) for k in SEEDS[s]]
        out[s] = rows
    return out


def consistency(main):
    gain = lambda s: [main[s][m]["diff"] for m in MODELS]
    return {f"{t}: {a} and {b}": float(spearmanr(gain(f"{t}_{a}"), gain(f"{t}_{b}"))[0])
            for t in ("tcmsd", "obesity") for a, b in (("dev", "confirm"), ("confirm", "test"), ("dev", "test"))}


def small_vs_large():
    """Small model with tools versus large model without tools; for the first pair also the two models without tools."""
    sets = [s for s in SETS if not s.endswith("dev")]
    out = {f"{a}|{b}|{s}": paired(s, arms(s, a, "tools"), arms(s, b, "zero_shot")) for a, b in PAIRS for s in sets}
    a, b = PAIRS[0]
    return {**out, **{f"{a}|{b}|{s}|both without tools": paired(s, arms(s, a, "zero_shot"), arms(s, b, "zero_shot")) for s in sets}}


def best_without_tools():
    """Qwen3.5-4B with tools versus the best of the 16 models without tools."""
    out = {}
    for s in (s for s in SETS if not s.endswith("dev")):
        best = max(MODELS, key=lambda m: np.mean([metric(s, a.sum(0), len(a)) for a in arms(s, m, "zero_shot")]))
        out[s] = {"best": best, **paired(s, arms(s, "Qwen3.5-4B", "tools"), arms(s, best, "zero_shot"))}
    return out


def seeds_resampled():
    """First pair of PAIRS on the confirmation sets, with the seeds resampled as well."""
    small, large = PAIRS[0]
    return {s: paired(s, arms(s, small, "tools"), arms(s, large, "zero_shot"), test=False, seeds=True) for s in ("tcmsd_confirm", "obesity_confirm")}


def case_level():
    """TCM-SD with the single case as the unit."""
    out = {}
    for s in ("tcmsd_dev", "tcmsd_confirm", "tcmsd_test"):
        one = np.arange(len(reference(s)))
        rows = [paired(s, arms(s, m, "tools"), arms(s, m, "zero_shot"), unit=one) for m in MODELS]
        p = holm([r["p"] for r in rows])
        out[s] = {"improved": sum(a < 0.05 and r["diff"] > 0 for a, r in zip(p, rows)), "worse": sum(a < 0.05 and r["diff"] < 0 for a, r in zip(p, rows))}
    return out


def without_repeats():
    """Obesity confirmation set without records that describe the same case as another development or confirmation record in different wording."""
    s, dev = "obesity_confirm", set(obesity_indices("dev", 1278).tolist())
    index = obesity_indices("confirm", 1278).tolist()
    pairs = [(int(r["record"]), int(r["same_case_as"])) for r in read_csv(ROOT / "data" / "obesity_repeated_records.csv")]
    drop = {b if a in dev else a for a, b in pairs if not (a in dev and b in dev)}
    keep = np.array([i not in drop for i in index])
    cut, one = lambda m, c: [x[keep] for x in arms(s, m, c)], np.arange(int(keep.sum()))
    rows = {m: paired(s, cut(m, "tools"), cut(m, "zero_shot"), unit=one) for m in MODELS}
    for m, p in zip(MODELS, holm([r["p"] for r in rows.values()])):
        rows[m]["p_holm"] = p
    return {"cases": int(keep.sum()), "improved": sum(r["p_holm"] < 0.05 and r["diff"] > 0 for r in rows.values()), "models": rows}


def without_similar():
    """TCM-SD without records that closely resemble a development record (column similar_to_development)."""
    out = {}
    for s in ("tcmsd_confirm", "tcmsd_test"):
        keep = np.array([r["similar_to_development"] == "0" for r in cases(s)])
        u, (small, large) = np.unique(units(s)[keep], return_inverse=True)[1], PAIRS[0]
        cut = lambda m, c: [x[keep] for x in arms(s, m, c)]
        rows = {m: paired(s, cut(m, "tools"), cut(m, "zero_shot"), unit=u) for m in MODELS}
        for m, p in zip(MODELS, holm([r["p"] for r in rows.values()])):
            rows[m]["p_holm"] = p
        out[s] = {"cases": int(keep.sum()), "improved": sum(r["p_holm"] < 0.05 and r["diff"] > 0 for r in rows.values()), "mean_gain": float(np.mean([r["diff"] for r in rows.values()])),
                  "models": rows, f"{small}|{large}": paired(s, cut(small, "tools"), cut(large, "zero_shot"), test=False, unit=u)}
    return out


def parsable():
    """TCM-SD: share of answers without a parsable choice, and the gain among cases with a parsable answer in both arms."""
    out = {}
    for s in ("tcmsd_confirm", "tcmsd_test"):
        gold = np.array(reference(s))
        for m in MODELS:
            v = []
            for k in SEEDS[s]:
                old, new = (np.array([x or "" for x in predictions(s, c, m, k)]) for c in ("zero_shot", "tools"))
                both = (old != "") & (new != "")
                v.append([(old == "").mean(), (new == "").mean(), (new == gold)[both].mean() - (old == gold)[both].mean()])
            out[f"{s}|{m}"] = dict(zip(("zero_shot_unparsable", "tools_unparsable", "gain_if_both_parsable"), np.mean(v, 0).tolist()))
    return out


FLAGSHIP = {"qwen3.8-max-0902": "Qwen3.8-Max", "deepseek-v4-pro": "DeepSeek-V4-Pro", "glm-5.3": "GLM-5.3"}


def flagship():
    """The 16 models with tools versus flagship models without tools (one run). Obesity: paired, confirmation and test sets. TCM-SD: development set;
    only the number of correct answers of the flagship models was kept, so that interval is unpaired and treats the cases as independent (normal approximation)."""
    out, k = {}, [zh for zh, _ in ELEMENTS]
    for s in ("obesity_confirm", "obesity_test"):
        for m in FLAGSHIP:
            rows = [json.loads(v) for v in (RESULTS / "flagship" / f"{s}_{m}.jsonl").read_text(encoding="utf-8").splitlines()]
            z = score(s, np.array([parse_elements(r["answer"], k) for r in rows], dtype=bool))
            for small in MODELS:
                new = arms(s, small, "tools")
                out[f"{small}|{m}|{s}"] = paired(s, new, [z] * len(new), test=False)
        best = max(out[f"Qwen3.5-4B|{m}|{s}"]["old"] for m in FLAGSHIP)
        out[f"models above all flagship models|{s}"] = {
            **{c: int(sum(np.mean([metric(s, a.sum(0), len(a)) for a in arms(s, m, c)]) > best for m in MODELS)) for c in ("zero_shot", "tools")},
            "tools, all intervals above zero": [m for m in MODELS if all(out[f"{m}|{f}|{s}"]["lo"] > 0 for f in FLAGSHIP)]}
    x = np.mean([a[:, 0] for a in arms("tcmsd_dev", "Qwen3.5-4B", "tools")], 0)
    for r in read_csv(RESULTS / "flagship" / "tcmsd_dev_counts.csv"):
        n = int(r["cases"])
        p, q = int(r["zero_shot_correct"]) / n, int(r["lookup_correct"]) / n
        d, se = float(x.mean() - p), float(np.sqrt(x.var() / len(x) + p * (1 - p) / n))
        out[f"Qwen3.5-4B|{r['model']}|tcmsd_dev"] = {"old": p, "new": float(x.mean()), "diff": d, "lo": d - 1.959964 * se, "hi": d + 1.959964 * se, "n": n}
        out[f"{r['model']} with lookup|tcmsd_dev"] = {"old": p, "new": q, "diff": q - p, "lo": float(r["gain_lo"]), "hi": float(r["gain_hi"]), "n": n}
    return out


# ---------------------------------------------------------------- controls and majority vote (confirmation sets)
def controls():
    out = {}
    for s, conditions in CONTROLS.items():
        for m in CONTROL_MODELS:
            zero, tools = counts(s, "zero_shot", m, 0), counts(s, "tools", m, 0)
            out[f"{s}|{m}|zero_shot"] = {"score": float(metric(s, zero.sum(0), len(zero)))}
            out[f"{s}|{m}|tools"] = {"score": float(metric(s, tools.sum(0), len(tools))), "vs_zero_shot": paired(s, [tools], [zero], test=False)}
            for c in conditions:
                if run_path(s, c, m, 0).exists():
                    x = counts(s, c, m, 0)
                    out[f"{s}|{m}|{c}"] = {"score": float(metric(s, x.sum(0), len(x))), "vs_zero_shot": paired(s, [x], [zero], test=False), "tools_vs_condition": paired(s, [tools], [x])}
    return out


def majority_vote():
    out = {}
    for s in ("tcmsd_confirm", "obesity_confirm"):
        for m in MODELS:
            p = [predictions(s, "zero_shot", m, k) for k in (0, 1, 2)]
            vote = [b if b == c else a for a, b, c in zip(*p)] if is_tcmsd(s) else sum(x.astype(int) for x in p) >= 2       # three different answers: seed 0
            v, z = score(s, vote), counts(s, "zero_shot", m, 0)
            out[f"{s}|{m}"] = {"zero_shot": float(metric(s, z.sum(0), len(z))), "tools_vs_vote": paired(s, [counts(s, "tools", m, 0)], [v])}
            if is_tcmsd(s):                              # only recognizable answers counted as votes; the first of them when all differ
                answers = [[x for x in t if x] for t in zip(*p)]
                first = [max(x, key=x.count) if x else None for x in answers]
                out[f"{s}|{m}"]["vote_of_recognizable_answers"] = float(score(s, first).mean())
    return out


# ---------------------------------------------------------------- strata and elements
def strata():
    """TCM-SD: gain averaged over the models by department, by frequency of the syndrome, and for the three most common syndromes of the set versus the others.
    in_candidates and n_candidates describe what the lookup returned, averaged over all runs."""
    out = {}
    for s in ("tcmsd_confirm", "tcmsd_test"):
        old, new = (np.mean([np.mean([x[:, 0] for x in arms(s, m, c)], 0) for m in MODELS], 0) for c in ("zero_shot", "tools"))
        rows, gold, runs = cases(s), reference(s), list(replay(s).values())
        hit, number, found = (np.array([[r[k] for r in run_] for run_ in runs]) for k in ("syndrome_in_candidates", "n_candidates", "disease_found"))
        top = sorted(set(gold), key=lambda g: (-gold.count(g), g))[:3]
        band = lambda k: "common" if k >= 100 else "less common" if k >= 20 else "rare"
        for label in ([r["department"] for r in rows], [band(int(r["n_in_official_dev"])) for r in rows], ["three most common" if g in top else "other syndromes" for g in gold]):
            for g in sorted(set(label)):
                i = np.flatnonzero(np.array(label) == g)
                out[f"{s}|{g}"] = {**paired(s, [new[i, None]], [old[i, None]], test=False, unit=np.unique(units(s)[i], return_inverse=True)[1]),
                                   "in_candidates": float(hit[:, i].mean()), "n_candidates": float(number[:, i].sum() / found[:, i].sum())}
    return out


def beyond_common():
    """TCM-SD: every model on the three most common syndromes of the set and on all others, with Holm-adjusted P values within each group."""
    out = {}
    for s in ("tcmsd_confirm", "tcmsd_test"):
        gold = np.array(reference(s))
        top = sorted(set(gold), key=lambda g: (-(gold == g).sum(), g))[:3]
        hit = {m: np.mean([[r["syndrome_in_candidates"] for r in replay(s)[m, k]] for k in SEEDS[s]], 0) for m in MODELS}
        gain = np.mean([np.mean([x[:, 0] for x in arms(s, m, "tools")], 0) - np.mean([x[:, 0] for x in arms(s, m, "zero_shot")], 0) for m in MODELS], 0)
        res = {"most_common": list(map(str, top)), "always_the_most_common": float((gold == top[0]).mean()), "share_of_gain_from_three": float(gain[np.isin(gold, top)].sum() / gain.sum()),
               "share_of_records_with_three": float(np.isin(gold, top).mean()),
               "share_of_answers_with_three": {c: {m: float(np.mean([[a in top for a in predictions(s, c, m, k)] for k in SEEDS[s]])) for m in MODELS} for c in ("zero_shot", "tools")}}
        for name, i in (("three most common", np.flatnonzero(np.isin(gold, top))), ("other syndromes", np.flatnonzero(~np.isin(gold, top)))):
            unit = np.unique(units(s)[i], return_inverse=True)[1]
            compare = lambda a, ca, b, cb: paired(s, [x[i] for x in arms(s, a, ca)], [x[i] for x in arms(s, b, cb)], unit=unit)
            rows = {m: {**compare(m, "tools", m, "zero_shot"), "in_candidates": float(hit[m][i].mean())} for m in MODELS}
            for r, q in zip(rows.values(), holm([r["p"] for r in rows.values()])):
                r["p_holm"] = float(q)
            res[name] = {"models": rows, "Qwen3.5-4B with tools versus Qwen3.5-27B without tools": compare("Qwen3.5-4B", "tools", "Qwen3.5-27B", "zero_shot")}
        out[s] = res
    return out


def by_syndrome():
    """TCM-SD: Macro-F1 over the syndromes that occur in the set, so that every syndrome has the same weight. Diseases are the unit of resampling and permutation, as in the primary comparison."""
    out = {}
    for s in ("tcmsd_confirm", "tcmsd_test"):
        gold, unit = np.array(reference(s)), units(s)
        names, k = sorted(set(gold)), unit.max() + 1
        w, z = resamples(k), swaps(k)
        f = lambda tp, den: np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)

        def tables(m, c, seed):                          # true positives, and chosen plus reference, of each disease and syndrome
            pred = np.array([p or "" for p in predictions(s, c, m, seed)])
            return [np.array([np.bincount(unit, mask, k) for mask in masks]).T.astype(float) for masks in
                    ([(pred == g) & (gold == g) for g in names], [(pred == g).astype(float) + (gold == g) for g in names])]

        def f1(m, c):
            values = []
            for seed in SEEDS[s]:
                tp, den = tables(m, c, seed)
                values.append(np.append(np.nanmean(f(w @ tp, w @ den), 1), np.nanmean(f(tp.sum(0), den.sum(0)))))
            return np.mean(values, 0)                    # resamples, then the value itself

        def permutation(m):
            null, seen = 0, 0
            for seed in SEEDS[s]:
                (tp1, den1), (tp0, den0) = tables(m, "tools", seed), tables(m, "zero_shot", seed)
                dt, dd = z @ (tp0 - tp1), z @ (den0 - den1)
                null = null + np.nanmean(f(tp1.sum(0) + dt, den1.sum(0) + dd), 1) - np.nanmean(f(tp0.sum(0) - dt, den0.sum(0) - dd), 1)
                seen += np.nanmean(f(tp1.sum(0), den1.sum(0))) - np.nanmean(f(tp0.sum(0), den0.sum(0)))
            return float((1 + np.sum(np.abs(null) >= abs(seen) - 1e-9)) / (DRAWS + 1))

        def compare(new, old):
            lo, hi = np.percentile((new - old)[:-1], [2.5, 97.5])
            return {"old": float(old[-1]), "new": float(new[-1]), "diff": float((new - old)[-1]), "lo": float(lo), "hi": float(hi)}

        value = {(m, c): f1(m, c) for m in MODELS for c in ("zero_shot", "tools")}
        rows = {m: {**compare(value[m, "tools"], value[m, "zero_shot"]), "p": permutation(m)} for m in MODELS}
        for r, q in zip(rows.values(), holm([r["p"] for r in rows.values()])):
            r["p_holm"] = q
        out[s] = {"models": rows,
                  "mean": compare(*(np.mean([value[m, c] for m in MODELS], 0) for c in ("tools", "zero_shot"))),
                  "Qwen3.5-4B with tools versus Qwen3.5-27B without tools": compare(value["Qwen3.5-4B", "tools"], value["Qwen3.5-27B", "zero_shot"])}
    return out


def elements():
    """Obesity: per-element F1 averaged over the models, and precision and recall of the pooled answers of all runs."""
    out, k = {}, len(ELEMENTS)
    for s in ("obesity_confirm", "obesity_test"):
        f1, pooled = {}, {}
        for c in ("zero_shot", "tools"):
            t = np.array([[x.sum(0) for x in arms(s, m, c)] for m in MODELS])
            f1[c] = (2 * t[..., :k] / np.maximum(1, 2 * t[..., :k] + t[..., k:2 * k] + t[..., 2 * k:])).mean((0, 1))
            pooled[c] = t.sum((0, 1))
        for j, (_, en) in enumerate(ELEMENTS):
            out[f"{s}|{en}"] = {"prevalence": float(reference(s)[:, j].mean()), "zero_shot": float(f1["zero_shot"][j]), "tools": float(f1["tools"][j]),
                                "precision": {c: float(a[j] / (a[j] + a[k + j])) for c, a in pooled.items()},
                                "recall": {c: float(a[j] / (a[j] + a[2 * k + j])) for c, a in pooled.items()}}
    return out


# ---------------------------------------------------------------- replay of the tool calls
def replay(s):
    with gzip.open(RESULTS / "replay" / f"{s}.csv.gz", "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        out.setdefault((r["model"], int(r["seed"])), []).append({k: int(v) for k, v in r.items() if k != "model"})
    return out


def tracing(s):
    """TCM-SD: the steps from the declared question type to the answer, and the reason of each error."""
    rep, gold, known = replay(s), reference(s), [r["syndrome_under_disease"] == "1" for r in cases(s)]
    out, total = {}, {"errors": Counter(), "worsened": Counter(), "corrected": 0, "corrected_with_syndrome_in_candidates": 0, "correct_in_both": 0, "correct_in_both_with_syndrome_in_candidates": 0,
                       "errors_with_syndrome_not_under_recorded_disease": 0}
    groups = {k: np.zeros(3, int) for k in ("in_candidates", "disease_found_but_not_in_candidates", "no_disease_found")}
    for m in MODELS:
        steps, ncand, reasons = [], [], []
        for k in SEEDS[s]:
            for i, (r, new, old) in enumerate(zip(rep[m, k], predictions(s, "tools", m, k), predictions(s, "zero_shot", m, k))):
                ok = new == gold[i]
                steps.append((r["declared_pattern_question"], r["lookup_executed"], r["disease_found"], r["syndrome_in_candidates"], ok, old == gold[i]))
                if r["disease_found"]:
                    ncand.append(r["n_candidates"])
                reasons.append(None if ok else ERRORS[0] if new is None else ERRORS[1] if not r["lookup_executed"] else ERRORS[2] if not r["disease_found"]
                               else ERRORS[5] if r["syndrome_in_candidates"] else ERRORS[3] if known[i] else ERRORS[4])
        typ, executed, found, inside, ok, before = np.array(steps, dtype=bool).T
        share = lambda mask: float(ok[mask].mean()) if mask.any() else None
        out[m] = {"type_correct": float(typ.mean()), "lookup": float(executed.mean()), "found": float(found.mean()), "in_candidates": float(inside.mean()),
                  "n_candidates": float(np.mean(ncand)), "accuracy_if_in_candidates": share(inside), "accuracy_if_not": share(found & ~inside),
                  "zero_shot_if_in_candidates": float(before[inside].mean()), "zero_shot_if_not": float(before[found & ~inside].mean()),
                  "zero_shot": float(before.mean()), "tools": float(ok.mean())}
        total["errors"].update(x for x in reasons if x)
        total["worsened"].update(x for x, b in zip(reasons, before) if x and b)
        for name, mask in (("in_candidates", inside), ("disease_found_but_not_in_candidates", found & ~inside), ("no_disease_found", ~found)):
            groups[name] += [mask.sum(), before[mask].sum(), ok[mask].sum()]
        total["errors_with_syndrome_not_under_recorded_disease"] += int((~ok & ~np.tile(known, len(SEEDS[s]))).sum())
        total["corrected"] += int((ok & ~before).sum())
        total["corrected_with_syndrome_in_candidates"] += int((ok & ~before & inside).sum())
        total["correct_in_both"] += int((ok & before).sum())
        total["correct_in_both_with_syndrome_in_candidates"] += int((ok & before & inside).sum())
    cover = {"disease_found": float(np.mean([r["disease_found"] == "1" for r in cases(s)])), "syndrome_under_disease": float(np.mean(known))}
    return {"models": out, "all_models": {**total, "case_run_pairs": len(MODELS) * len(SEEDS[s]) * len(gold)},
            "by_lookup_result": {k: {"case_run_pairs": int(n), "zero_shot": float(a / n), "tools": float(b / n)} for k, (n, a, b) in groups.items()}, "lookup_of_recorded_disease": cover}


def pruning(s):
    """Obesity: what happened to the elements of the preliminary answer that were submitted for verification."""
    rep, out = replay(s), {}
    verdicts = {r["model"]: r for r in read_csv(RESULTS / "replay" / f"{s}_verdict_counts.csv")}      # totals written by replay.py
    for m in MODELS:
        c = Counter()
        for k in SEEDS[s]:
            old, new = predictions(s, "zero_shot", m, k), predictions(s, "tools", m, k)
            executed = [x["verification_executed"] for x in rep[m, k]]
            c["called"] += sum(executed)
            checked = checked_elements(s, m, k, executed)
            c.update({"initial": int(old.sum()), "final": int(new.sum()), "checked": int(checked.sum())})
            c.update({v: 0 for v in VERDICTS})
            c.update({"removed": int((checked & ~new).sum()), "removed_correctly": int((checked & ~new & ~reference(s)).sum()), "cases": len(old)})
        out[m] = {**c, **{v: int(verdicts[m][v]) for v in VERDICTS}}
    return out


# ---------------------------------------------------------------- cost (confirmation sets, seed 0)
def cost():
    out = {}
    for r in read_csv(RESULTS / "token_usage.csv"):
        v = {k: int(x) for k, x in r.items() if k not in ("set", "model")}
        zi, zo = (v[f"zero_shot_{k}_tokens"] / v["zero_shot_requests"] for k in ("input", "output"))
        ti, to = (v[f"tools_{k}_tokens"] / v["tools_cases"] for k in ("input", "output"))
        out[f"{r['set']}|{r['model']}"] = {"zero_shot_input": zi, "zero_shot_output": zo, "extra_input": ti, "extra_output": to, "output_ratio": (zo + to) / zo,
                                           "calls": float(np.mean([len(x["calls"]) for x in run(r["set"], "tools", r["model"], 0)]))}
    return out


if __name__ == "__main__":
    main = primary()
    result = {"primary": main, "consistency_spearman": consistency(main), "small_vs_large": small_vs_large(), "best_without_tools": best_without_tools(), "seeds_resampled": seeds_resampled(), "case_level": case_level(), "obesity_without_repeats": without_repeats(), "tcmsd_without_similar": without_similar(), "tcmsd_parsable": parsable(), "flagship": flagship(), "controls": controls(), "majority_vote": majority_vote(),
              "strata": strata(), "by_syndrome": by_syndrome(), "beyond_common": beyond_common(), "elements": elements(), "tracing": {s: tracing(s) for s in ("tcmsd_confirm", "tcmsd_test")},
              "pruning": pruning("obesity_confirm"), "cost": cost()}
    supervised = RESULTS / "supervised_obesity.json"     # written by supervised.py
    if supervised.exists():
        result["supervised_obesity"] = json.loads(supervised.read_text(encoding="utf-8"))
    (RESULTS / "statistics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    for s in SETS:
        rows = main[s].values()
        print(f"{s}: improved {sum(r['p_holm'] < 0.05 and r['diff'] > 0 for r in rows)}, worse {sum(r['p_holm'] < 0.05 and r['diff'] < 0 for r in rows)} of {len(MODELS)}; "
              f"mean gain {np.mean([r['diff'] for r in rows]):+.3f}")
