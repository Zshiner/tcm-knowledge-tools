"""Syndrome-element verification (zhengsu_hedui)."""
import json
import re

import numpy as np

from .naming import TARGET
from .paths import KNOWLEDGE

CRITERION = {"热": "火（热）"}                            # element name in the task -> name in the criteria
GRADES = ("必有", "特征", "主要", "相关", "否定")         # essential, characteristic, main, related, negative
LEVEL_CN = {3: "强", 2: "中等", 1: "弱", 0: "无"}
body = lambda n: re.sub(r"^(症状|问诊|舌|脉|望诊|闻诊|切诊)[：:]", "", n)


class ElementEvidence:
    """Evidence level of each element, derived from the element knowledge base.

    The level lines are quantiles of the scores of unlabelled records (median: moderate; 85th percentile: strong).
    """

    def __init__(self, features, elements, X_unlabelled, top=300):
        raw = json.loads((KNOWLEDGE / "要素知识库_通用.json").read_text(encoding="utf-8"))
        names, units = raw["要素"], {u: i for i, u in enumerate(raw["单位"])}
        W = np.zeros((len(names), len(units)), dtype=np.float32)
        for e, row in raw["权重"].items():
            for u, w in row.items():
                W[names.index(e), units[u]] = w
        self.W = W[[names.index(TARGET[e]) for e in elements]].T
        self.B = np.zeros((len(raw["证"]), len(units)), dtype=np.float32)
        self.A = np.zeros((len(raw["证"]), len(elements)), dtype=np.float32)
        for i, c in enumerate(raw["证"]):
            self.B[i, [units[u] for u in c["单位"]]] = 1
            self.A[i] = [TARGET[e] in c["要素"] for e in elements]
        self.M = np.zeros((len(features), len(units)), dtype=np.float32)
        for i, n in enumerate(features):
            u = raw["表现到单位"].get(n)
            if u in units:
                self.M[i, units[u]] = 1
        self.idf = np.log(1 + len(self.B) / np.maximum(self.B.sum(0), 1))
        self.norm, self.top = (self.B * self.idf).sum(1), top
        t, r = self._table(X_unlabelled), self._retrieval(X_unlabelled)
        self.stats = (t.mean(0), t.std(0) + 1e-9, r.mean(0), r.std(0) + 1e-9)
        s = self._scores(X_unlabelled)
        self.moderate, self.strong = float(np.quantile(s, 0.5)), float(np.quantile(s, 0.85))

    def _active(self, X):
        return ((X == 1).astype(np.float32) @ self.M > 0).astype(np.float32)

    def _table(self, X):
        return self._active(X) @ self.W

    def _retrieval(self, X):
        act = self._active(X) * self.idf
        sim = (act @ self.B.T) / np.sqrt(act.sum(1, keepdims=True) * self.norm[None] + 1e-9)
        idx = np.argsort(-sim, axis=1)[:, : self.top]
        top = np.take_along_axis(sim, idx, axis=1)
        return np.einsum("nk,nke->ne", top, self.A[idx]) / (top.sum(1, keepdims=True) + 1e-9)

    def _scores(self, X):
        tm, ts, rm, rs = self.stats
        return (self._table(X) - tm) / ts + (self._retrieval(X) - rm) / rs

    def levels(self, X):
        s = self._scores(X)
        return np.where(self._table(X) > 0, np.select([s >= self.strong, s >= self.moderate], [3, 2], 1), 0)


class ElementVerification:
    def __init__(self, features, elements, X_unlabelled):
        self.F, self.L = features, elements
        self.evidence = ElementEvidence(features, elements, X_unlabelled)
        read = lambda f: json.loads((KNOWLEDGE / f).read_text(encoding="utf-8"))
        criteria, mapping = read("证素判据_v2.json"), read("证素判据_对应_obesity_v2.json")["对应"]
        word = {}
        for i, n in enumerate(features):
            for p in mapping.get(n, []):
                word.setdefault(p, []).append(i)
        self.cols = {}
        for e in elements:
            c, used = criteria[CRITERION.get(e, e)], set()
            self.cols[e] = {}
            for g in GRADES[:4]:                         # a manifestation listed under several grades counts for the highest
                self.cols[e][g] = sorted({i for p in c[g] for i in word.get(p, [])} - used)
                used |= set(self.cols[e][g])
            self.cols[e]["否定"] = sorted({i for p in c["否定"] for i in word.get(p, [])})

    def _judge(self, x, e, level):
        h = {g: [body(self.F[i]) for i in self.cols[e][g] if x[i] == 1] for g in GRADES}
        return h, (bool(h["必有"] + h["特征"] + h["主要"]) or len(h["相关"]) >= 2) and level >= 2

    def verdicts(self, x):
        """Supported or not, for all elements of one record; used by the replay analysis."""
        level = self.evidence.levels(x[None])[0]
        return np.array([self._judge(x, e, level[j])[1] for j, e in enumerate(self.L)])

    def call(self, args, x, initial):
        """Checks the submitted elements that belong to the preliminary answer against the record x."""
        els = args.get("elements") or args.get("names") or args.get("zhengsu")
        if isinstance(els, str):
            els = re.split(r"[、，,；;\s]+", els)
        els = list(dict.fromkeys(str(e).strip() for e in (els or []) if str(e).strip())) or list(initial)
        if not els:
            return "参数不对：elements 要给出你准备选的证素（照抄题目候选里的原词）。"
        level = self.evidence.levels(x[None])[0]
        lines = ["证素核对（对照本例病历，按《证素辨证学》的证素判据和国标、三基标准库逐个核对；只核对你初步答案里的证素）："]
        for e in els[:12]:
            if e not in self.L:
                lines.append(f"- {e}：不在本题的候选里，没有核对。")
                continue
            if e not in initial:
                lines.append(f"- {e}：不在你的初步答案里，没有核对。")
                continue
            lv = level[self.L.index(e)]
            h, ok = self._judge(x, e, lv)
            parts = [f"{nm} {'、'.join(v[:4])}" for nm, v in (("特征症", h["必有"] + h["特征"]), ("主要表现", h["主要"]), ("相关症", h["相关"]), ("否定症", h["否定"][:3])) if v]
            lines.append(f"- {e}：{'有依据' if ok else '依据不足'}。证素判据：{'；'.join(parts) or '本例没有对得上的表现'}。标准库证据：{LEVEL_CN[int(lv)]}。")
        return "\n".join(lines)
