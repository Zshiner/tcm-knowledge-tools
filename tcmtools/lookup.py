"""Disease-syndrome pattern lookup (bingzheng_fenxing)."""
import json
import re
import zlib

from .naming import SyndromeNames
from .paths import KNOWLEDGE

RANK = {"教材": -1, "2017年版": 0, "2018年版": 1}
MAX_ENTRIES, MAX_CHARS = 3, 90


def key(name):
    """Normalized disease name: no brackets, blanks, punctuation or final 病 / 证 / 症."""
    t = re.sub(r"[（(][^）)]*[）)]", "", str(name))
    t = re.sub(r"[\s·\-—－,，、。.．:：]", "", t)
    t = re.sub(r"[病证症]$", "", t) if len(t) > 2 else t
    return t.replace("臌", "鼓").replace("痔疮", "痔")


def stem(k):
    """Two-character names that end in 病 / 证 / 症 are reduced to the first character."""
    return k[0] if len(k) == 2 and k[1] in "病证症" else k


def norm(name):
    """Normalized syndrome name."""
    return re.sub(r"(?:证候|证|型|候)$", "", re.sub(r"[\s，,、；;。·]", "", str(name)))


def _subseq(a, b):
    it = iter(b)
    return all(ch in it for ch in a)


class PatternLookup:
    """candidates: the candidate syndrome names of the question (TCM-SD); None for the obesity task."""

    def __init__(self, candidates=None, elements=None, placebo=False):
        self.names, self.elements, self.placebo = SyndromeNames(), elements, placebo
        self.candidates = candidates or []
        self._norm = {c: norm(c) for c in self.candidates}
        self._parsed = {c: self.names.parse(c) for c in self.candidates}
        self._load()

    def _load(self):
        read = lambda f: json.loads((KNOWLEDGE / f).read_text(encoding="utf-8"))
        books, sub = read("病证分型_教材_v2.json"), []
        for p in books:                                  # diseases listed under a subheading can also be found by their own name
            groups = list(dict.fromkeys(it["分类"] for it in p["证候"] if it["分类"]))
            for g in groups:
                its = [it for it in p["证候"] if it["分类"] == g]
                if len(groups) >= 2 and len(its) >= 2 and 2 <= len(g) <= 5 and not re.search(
                        r"期$|经络|脏腑|证$|型$|^[虚实寒热阴阳本标急缓]|发作|缓解|辨证|治疗|其他", g):
                    sub.append({**p, "病名": g, "原名": f"{p['病名']}·{g}", "证候": its, "_sub": True})
        self.entries = books + sub + read("病证分型_诊疗方案.json")
        alias = {(a["文件"], a["病名"]): a["别称"] for a in read("病名别称_教材.json")}
        for p in self.entries:
            p["病名"] = re.sub(r"^[\s.．、]+", "", p["病名"])
            west = [w for w in re.split(r"[、，,/；;]|\s+-\s+", p["西医病名"]) if w.strip()]
            p["_keys"] = {k for k in [key(p["病名"]), *map(key, west)] if len(k) >= 2}
            p["_title"] = p["病名"] + (f"（{p['西医病名']}）" if p["西医病名"] else "")
            p["_stems"] = {s for s in [stem(key(p["病名"]))] if len(s) == 1}
            p["_alias"] = {key(a) for a in alias.get((p.get("文件"), p["病名"]), [])} if p["版本"] == "教材" else set()

    # ---- disease name -> entries
    def find(self, *names):
        names = tuple(x for n in names if n for x in [n, *re.findall(r"[（(]([^）)]{2,})[）)]", str(n))])
        qs = list(dict.fromkeys(q for q in map(key, names) if q))
        scored = []
        for p in self.entries:
            best, exact = 0.0, False
            for q in qs:
                sq = stem(q)
                if q in p["_keys"] or q in p["_alias"]:
                    best, exact = 3.0, True
                elif len(sq) == 1:
                    best = max(best, 3.0 if sq in p["_stems"] else 0.0)
                else:
                    for k in p["_keys"]:
                        if abs(len(q) - len(k)) == 1 and (_subseq(q, k) or _subseq(k, q)):
                            best = max(best, 2.5)
                        elif k in q or q in k:
                            best = max(best, 1.0 + min(len(q), len(k)) / max(len(q), len(k)))
            if best > 0:
                scored.append((-best, RANK.get(p["版本"], 2) + (0 if exact or best < 3.0 else 0.5), p["_title"], p))
        if not scored:                                   # fall back to the parent disease category in the textbooks
            scored = [(-1.2, RANK["教材"], p["_title"], p) for p in self.entries
                      if p["版本"] == "教材" and not p.get("_sub") and any(q.endswith(s) for q in qs for s in p["_stems"])]
        scored.sort(key=lambda r: r[:3])
        if not scored:
            return []
        top = scored[0][0]
        return [r[3] for r in scored if (r[0] == top if top <= -3.0 else r[0] <= top + 0.15)][:MAX_ENTRIES]

    def near_names(self, names, top=5):
        """Disease names in the knowledge base that share most characters with the names given."""
        qs = [q for q in map(key, filter(None, names)) if len(q) >= 2]
        best = {}
        for p in self.entries:
            for k in p["_keys"]:
                for q in qs:
                    a, b = set(q), set(k)
                    if (a & b) - set("病证症性型炎"):
                        best[p["病名"]] = max(best.get(p["病名"], 0.0), len(a & b) / len(a | b))
        return [n for n, s in sorted(best.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0])) if s >= 0.25][:top]

    # ---- pattern name -> candidate syndrome names
    def to_candidates(self, name):
        n = norm(name)
        same = [c for c, cn in self._norm.items() if cn == n]
        if same or not self.candidates:
            return same
        parts = [x for x in re.split(r"[，,、；;]", re.sub(r"(?:证候|证|型|候)$", "", name.strip())) if len(x) >= 3]
        near = [c for c, cn in self._norm.items() if any(cn == x or (len(cn) >= 4 and (cn in x or x in cn)) for x in [n, *parts])]
        if not near:
            sp, pr = self.names.parse(n + "证")
            if pr:
                near = [c for c, (s, q) in self._parsed.items() if set(q) == set(pr) and set(s) == set(sp)]
        return near[:3]

    def candidates_of(self, entries):
        """Candidate names linked to the patterns of the entries; used by the replay analysis."""
        seen, out = set(), []
        for it in (it for p in entries for it in p["证候"]):
            if norm(it["证名"]) not in seen:
                seen.add(norm(it["证名"]))
                out += [c for c in self.to_candidates(it["证名"]) if c not in out]
        return out

    # ---- reply to the model
    def call(self, args):
        names = [str(args.get(k) or "").strip() for k in ("disease", "western_name")]
        if not any(names):
            return "参数不对：disease 要给出你辨出的病名。"
        entries = self.find(*names)
        if entries:
            return self._candidate_reply(entries) if self.candidates else self._full_reply(entries)
        asked, near = "、".join(n for n in names if n), self.near_names(names)
        if near:
            return (f"诊疗方案里没有查到“{asked}”。库里名字相近的病有：{'、'.join(near)}。"
                    "其中有本例的病，就改用它再查一次；都不是，可以换一个病名再查，或者按你自己的辨证来定。")
        return f"诊疗方案里没有查到“{asked}”。本例请按你自己的辨证来定。"

    def _other(self, p):
        """Placebo knowledge: a fixed entry of another disease."""
        pool = [q for q in self.entries if q["病名"] != p["病名"] and q["证候"] and not q.get("_sub")]
        return pool[zlib.crc32((p["病名"] + p["版本"]).encode("utf-8")) % len(pool)]

    def _candidate_reply(self, entries):
        out = []
        for p in entries:
            head = f"教材《{p['文件']}》“{p['病名']}”" if p["版本"] == "教材" else f"《{p['_title']}中医诊疗方案》（{p['版本']}）"
            src = self._other(p) if self.placebo else p
            cs = dict.fromkeys(c for it in src["证候"] for c in self.to_candidates(it["证名"]))
            out.append(f"{head}的证候分型在本题候选里对应的证型：{'、'.join(cs) or '没有'}。")
        return "\n".join(out)

    def _full_reply(self, entries):
        """Without a candidate list of syndromes (the model declared an element question as a pattern question)."""
        lines = []
        for p in entries:
            book = p["版本"] == "教材"
            if p.get("病机"):
                lines.append(f"教材《{p['文件']}》“{p['原名'].split('·')[0]}”的病机概括：{p['病机'][:260]}")
            lines.append(f"教材《{p['文件']}》“{p['病名']}”的证治分类：" if book else f"《{p['_title']}中医诊疗方案》（{p['版本']}）的证候分型：")
            for it in p["证候"]:
                text = it["表现"] if len(it["表现"]) <= MAX_CHARS else it["表现"][:MAX_CHARS] + "…"
                lines.append(f"- {'（' + it['分类'] + '）' if it['分类'] else ''}{it['证名']}{self.names.tag(it['证名'], self.elements)}：{text}")
            if len(p["证候"]) >= 3:
                lines += self._common(p["证候"])
        return "\n".join(lines)

    def _common(self, patterns):
        parts = [self.names.elements(it["证名"]) for it in patterns]
        if not all(pr for _, pr in parts):
            return []
        sp, pr = (set.intersection(*(x[k] for x in parts)) for k in (0, 1))
        what = "；".join(x for x in [f"病位 {'、'.join(sorted(sp))}" if sp else "", f"病性 {'、'.join(sorted(pr))}" if pr else ""] if x)
        return [f"（以上 {len(parts)} 个分型都有的：{what}。同一个病各分型共有的，是这个病的基本病机，辨为这个病的病例一般都有）"] if what else []
