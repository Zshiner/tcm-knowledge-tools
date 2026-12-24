"""Literal decomposition of syndrome names into location and nature (syndrome elements).

Uses the Sanji library (knowledge/sanji/). No case record and no label is involved.
"""
import json
import re
from functools import lru_cache

from .paths import KNOWLEDGE

# Element names used in the task -> names used in the Sanji library
TARGET = {"心": "心", "脾": "脾", "肝": "肝", "肾": "肾", "痰": "痰实", "湿": "湿实", "热": "火实", "气滞": "气缓", "血瘀": "血实",
          "气虚": "气虚", "阳虚": "阳虚", "肺": "肺", "阴虚": "阴虚", "血虚": "血虚"}
BACK = {v: k for k, v in TARGET.items()}
SHOW = {"气缓": "气滞", "血实": "血瘀", "火实": "热", "痰实": "痰", "湿实": "湿", "水实": "水饮", "寒实": "寒", "风实": "风", "燥实": "燥", "食实": "食积",
        "暑实": "暑", "虫实": "虫积", "石实": "结石", "脓实": "脓", "疫毒实": "疫毒"}
DEFICIT = ("气虚", "血虚", "阴虚", "阳虚", "精虚", "津虚", "液虚")
# Customary abbreviations that the literal rules do not resolve: (pattern in the name, nature added)
OMITTED = [(r"肝郁|肝气郁", "气缓"), (r"气郁|气结|气机郁滞", "气缓"), (r"气(?:不足|亏|弱|怯)", "气虚"), (r"血(?:不足|亏|少)", "血虚"),
           (r"阴(?:不足|亏|伤|液亏)", "阴虚"), (r"阳(?:不足|衰|不振|微)", "阳虚"), (r"心脾两虚", "气虚"), (r"心脾两虚", "血虚"),
           (r"[脾肺胃]虚|脾胃虚弱|脾失健运|中气不足", "气虚"), (r"瘀", "血实"), (r"阳亢", "阳亢")]
PREFIX = re.compile(r"^[A-Ja-j]\s*[:：.．、]\s*")


class SyndromeNames:
    def __init__(self):
        read = lambda name: [json.loads(x) for x in (KNOWLEDGE / "sanji" / name).read_text(encoding="utf-8").splitlines() if x.strip()]
        syndromes = [x for x in read("三基标准库.jsonl") if x["类型"] == "三基证型"]
        elements = read("三基要素.jsonl")
        self.spaces = [e["名称"] for e in elements if e["类别"] == "空间"]
        substances = {e["名称"]: e for e in elements if e["类别"] == "物质"}
        motions = {e["名称"]: e["证名写法"] for e in elements if e["类别"] == "运动"}
        by_name = {n: x["三基"] for x in syndromes for n in [x["名称"], *x["同义词"]]}
        pair = lambda s: substances[s["物质"]]["证名写法"] + motions[s["运动"]]
        evil = {e["证名写法"]: e["证名写法"] + "实" for e in substances.values() if e["可配运动"] == ["实"]}
        vital = [e["证名写法"] for e in substances.values() if e["可配运动"] != ["实"]]
        moves = ("虚", "缓", "速", "逆", "实")
        table = {}
        for row in read("字面对应参考.jsonl"):
            sp, pr = [], []
            for part in row["对应"].split("；"):
                if part in self.spaces:
                    sp.append(part)
                elif part in evil:
                    pr.append(evil[part])
                elif len(part) >= 2 and part[:-1] in vital and part[-1] in moves:
                    pr.append(part)
                elif part in by_name or part + "证" in by_name:
                    s = by_name.get(part) or by_name[part + "证"]
                    sp.append(s["空间"])
                    pr.append(pair(s))
                elif part in vital:
                    pr.append(part + "?")
                elif part in moves:
                    pr.append("?" + part)
            if sp or pr:
                table[row["字面"]] = (sp, pr)
        for sp in self.spaces:
            table.setdefault(sp, ([sp], []))
        for w, p in evil.items():
            table.setdefault(w, ([], [p]))
        table.setdefault("热", ([], ["火实"]))
        for v in vital:
            for m in moves:
                table.setdefault(v + m, ([], [v + m]))
        self.table = table

    @lru_cache(maxsize=None)
    def parse(self, name):
        """Name -> (locations, natures); parts that cannot be resolved are left out."""
        text = re.sub(r"证$", "", name.strip())
        spaces, pairs, i = [], [], 0
        while i < len(text):
            for size in range(min(4, len(text) - i), 0, -1):
                w = text[i:i + size]
                if w in self.table:
                    spaces += self.table[w][0]
                    pairs += self.table[w][1]
                    i += size
                    break
            else:
                i += 1
        pending = [p[:-1] for p in pairs if p.endswith("?")]
        move = [p[1:] for p in pairs if p.startswith("?")]
        pairs = [p for p in pairs if "?" not in p] + [v + move[0] for v in pending if move]
        return tuple(dict.fromkeys(spaces)), tuple(dict.fromkeys(pairs))

    @lru_cache(maxsize=None)
    def expand(self, name):
        """parse() after resolving customary abbreviations."""
        text = re.sub(r"两(?:竭|亏|伤|衰|损)", "两虚", PREFIX.sub("", str(name).strip()))
        sp, pr = map(list, self.parse(text if text.endswith("证") else text + "证"))
        for pattern, add in OMITTED:
            if re.search(pattern, text) and add not in pr and not (add == "气虚" and pattern.startswith("[脾肺胃]") and any(p in DEFICIT for p in pr)):
                pr.append(add)
        return tuple(sp), tuple(pr)

    def elements(self, name):
        """(locations, natures) in the names used in the task."""
        show = lambda xs: {SHOW.get(x) or BACK.get(x) or x for x in xs}
        sp, pr = self.expand(name)
        return show(sp), show(pr)

    def tag(self, name, labels):
        """Candidate elements that correspond to a syndrome name, as a note."""
        sp, pr = self.expand(name)
        hit = [x for x in labels if TARGET[x] in (sp if TARGET[x] in self.spaces else pr)]
        return f"〔本题候选里对应：{'、'.join(hit)}〕" if hit else "〔本题候选里没有对应的〕"
