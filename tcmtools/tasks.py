"""The two tasks: records, questions, scoring and tool execution."""
import json

import numpy as np

from . import prompts as P
from .answers import parse_elements, parse_pattern
from .lookup import PatternLookup
from .paths import DATA
from .verify import ElementVerification


# ---------------------------------------------------------------- TCM-SD
def case_text(d):
    return f"主诉：{d['chief_complaint']}\n现病史：{d['description']}\n四诊：{d['detection']}"


def tcmsd_indices(split, dev, test=None):
    """Positions of the records of a set in the official development file (dev, confirm) or test file (test)."""
    text = [case_text(d) for d in dev]
    draw = lambda seed, pool, n: np.sort(np.random.RandomState(seed).choice(pool, n, replace=False))
    base = draw(0, len(dev), 1000)
    if split == "dev":                                   # 347 records of the 2,000 set aside for development
        held = base[draw(1, 1000, 300)]
        held_text = {text[i] for i in held}
        return np.array([i for i in base if i not in set(held) and text[i] not in held_text])[::2]
    if split == "test":
        seen, keep, records, seed = set(text), [], [case_text(d) for d in test], 4
    else:
        used = set(base) | set(draw(2, np.setdiff1d(np.arange(len(dev)), base), 1000))
        seen, keep, records, seed = {text[i] for i in used}, [], text, 3
    for i, t in enumerate(records):                      # records whose text has already been seen are left out
        if t not in seen:
            seen.add(t)
            keep.append(i)
    return draw(seed, np.array(keep), 1500)


class TCMSD:
    """One syndrome out of 148; accuracy."""
    name = "tcmsd"

    def __init__(self, split, placebo=False):
        read = lambda f: [json.loads(x) for x in (DATA / "tcm_sd" / f).read_text(encoding="utf-8").splitlines()]
        dev, test = read("dev.json"), read("test.json") if split == "test" else None
        self.index = tcmsd_indices(split, dev, test)
        self.records = [(test if split == "test" else dev)[i] for i in self.index]
        self.names = (DATA / "tcm_sd" / "syndrome_vocab.txt").read_text(encoding="utf-8").split()
        self.gold = [d["norm_syndrome"] for d in self.records]
        self.questions = [f"你是一位经验丰富的中医专家。\n患者病历如下：\n{case_text(d)}\n请从以下候选证型中选出最符合的一个：" + "、".join(self.names)
                          + "\n只输出这一个证型的名称（候选列表里的原词），不要输出其他文字。" for d in self.records]
        self.lookup, self.verification, self.placebo = PatternLookup(self.names, placebo=placebo), None, placebo

    def parse(self, answer):
        return parse_pattern(answer, self.names)

    def chosen(self, answer):
        p = self.parse(answer)
        return [p] if p else []


# ---------------------------------------------------------------- obesity
SEX = {0: "女", 1: "男"}
COURSE = {1: "不足 1 个月", 2: "1 个月至不足 6 个月", 3: "6 个月至不足 5 年", 4: "5 年及以上"}


def render_record(x, features):
    """One coded record -> text. The first three columns are age, sex and disease duration; -1 is not recorded."""
    age, sex, course = x[:3]
    num = lambda v: str(int(v)) if float(v).is_integer() else str(v)
    months = int(round(age * 12))
    attrs = ([f"年龄：{num(float(age))} 岁" if age >= 1 else "年龄：不足 1 个月" if months < 1 else f"年龄：{months} 个月"] if age != -1 else [])
    attrs += [f"性别：{SEX[int(sex)]}"] if sex != -1 else []
    attrs += [f"病程：{COURSE[int(course)]}"] if course != -1 else []
    groups = {}
    for n, v in zip(features[3:], x[3:]):
        if v == 1:
            head, hit, tail = n.partition("：")
            split = hit and head.strip() and tail.strip()
            groups.setdefault(head.strip() if split else None, []).append(tail.strip() if split else n)
    lines = (["；".join(attrs)] if attrs else []) + ["、".join(v) if k is None else f"{k}：{'、'.join(v)}" for k, v in groups.items()]
    return "\n".join(lines) or "（未记载任何表现）"


def obesity_indices(split, n):
    """Positions of the records of a set among the n training samples (dev, confirm) or test samples (test)."""
    dev = np.sort(np.random.RandomState(0).choice(n, 400, replace=False)) if split != "test" else []
    return dev if split == "dev" else np.setdiff1d(np.arange(n), dev)


class Obesity:
    """Any of 11 syndrome elements; Macro-F1."""
    name = "obesity"

    def __init__(self, split, placebo=False):
        raw = json.loads((DATA / "obesity.json").read_text(encoding="utf-8"))
        X, Xt = (np.array([s["features"] for s in raw[k]], dtype=float) for k in ("train_samples", "test_samples"))
        self.names, self.features = raw["label_names"], raw["feature_names"]
        self.X = Xt if split == "test" else X[obesity_indices(split, len(X))]
        self.questions = [P.OBESITY_QUESTION.format(case=render_record(x, self.features), labels="、".join(self.names)) for x in self.X]
        self.lookup, self.placebo = PatternLookup(elements=self.names), placebo
        self.verification = ElementVerification(self.features, self.names, X)

    def parse(self, answer):
        return np.array(parse_elements(answer, self.names), dtype=int)

    def chosen(self, answer):
        return [n for n, v in zip(self.names, self.parse(answer)) if v]


# ---------------------------------------------------------------- tool execution
def _question_type(v):
    t = str(v or "").strip()
    if t in P.TYPES:
        return t
    if "素" in t and "型" not in t and "候" not in t:
        return "定证素"
    if ("型" in t or "候" in t) and "素" not in t:
        return "定证型"
    return None


class Tools:
    """Executes the tool calls of the model; one instance per run.

    routing=True: the question type is the one that the model declares. routing=False: it is set by the dataset (control "fixed_type").
    """

    def __init__(self, task, initial, routing=True):
        self.task, self.initial, self.routing = task, initial, routing
        self.declared = [None] * len(task.questions)
        self.names = (["tixing_panduan"] if routing else []) + ["bingzheng_fenxing", "zhengsu_hedui"]

    def schemas(self):
        if not self.routing:
            return [P.LOOKUP_SCHEMA, P.VERIFY_SCHEMA]
        out = [P.ROUTING_SCHEMA]
        for n, s in (("bingzheng_fenxing", P.LOOKUP_SCHEMA), ("zhengsu_hedui", P.VERIFY_SCHEMA)):
            s = json.loads(json.dumps(s))
            s["function"]["description"] += P.SCOPE_NOTE[n]
            out.append(s)
        return out

    def execute(self, i, name, args):
        if name not in self.names:
            return f"没有名为 {name} 的工具。可以调用的工具：{'、'.join(self.names)}。"
        if not self.routing:
            if name == "bingzheng_fenxing":
                return self.task.lookup.call(args) if self.task.name == "tcmsd" else P.LOOKUP_NA_FIXED
            return self._verify(i, args) if self.task.name == "obesity" else P.VERIFY_NA_FIXED
        if name == "tixing_panduan":
            t = _question_type(args.get("question_type") or args.get("type") or args.get("题型"))
            if t is None:
                return P.TYPE_BAD
            self.declared[i] = t
            yes, no = ([n for n, s in P.SCOPE.items() if (s == t) == ok] for ok in (True, False))
            return (f"题型判断：按你的判断，本题是{t}的题。这类题适用" + "；".join(f"{P.TOOL_CN[n]}（{n}）：{P.TOOL_USE[n]}" for n in yes) + "。"
                    + "".join(f"{P.TOOL_CN[n]}不适用于这类题。" for n in no))
        t = self.declared[i]
        if t is None:
            return P.TYPE_FIRST
        if P.SCOPE[name] != t:
            yes = [n for n, s in P.SCOPE.items() if s == t]
            return (f"{P.TOOL_CN[name]}：按你的题型判断，本题是{t}的题；这个工具的适用范围是{P.SCOPE[name]}的题，不适用。"
                    f"请用{'、'.join(f'{P.TOOL_CN[n]}（{n}）' for n in yes)}。")
        if name == "bingzheng_fenxing":
            return self.task.lookup.call(args)
        return P.NO_ITEMS if self.task.verification is None else self._verify(i, args)

    def _verify(self, i, args):
        X = self.task.X
        x = X[(i + len(X) // 2) % len(X)] if self.task.placebo else X[i]        # placebo knowledge: the findings of another record
        return self.task.verification.call(args, x, self.initial[i])
