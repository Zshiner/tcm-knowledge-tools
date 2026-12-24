"""LaTeX tables of the paper, from results/statistics.json -> results/tables/."""
import json

from common import CONTROL_MODELS, ELEMENTS, MODELS, RESULTS, SHORT, WEIGHTS
from stats import CONTROLS, ERRORS, FLAGSHIP, PAIRS

R = json.loads((RESULTS / "statistics.json").read_text(encoding="utf-8"))
OUT = RESULTS / "tables"
pct = lambda v: f"{v * 100:.1f}"
f3 = lambda v: f"{v:.3f}"
minus = lambda s: s.replace("-", "$-$")


def diff(s, r, star=False):
    """Difference (95% CI): percentage points for TCM-SD, Macro-F1 for obesity."""
    k, d = (100, 1) if s.startswith("tcmsd") else (1, 3)
    return minus(f"{r['diff'] * k:+.{d}f} ({r['lo'] * k:+.{d}f}, {r['hi'] * k:+.{d}f})") + ("$^{*}$" if star and r["p_holm"] < 0.05 else "")


def write(name, columns, head, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    head += "\\midrule\n" if head else ""
    text = f"\\begin{{tabular}}{{@{{}}{columns}@{{}}}}\n\\toprule\n{head}" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8", newline="\n")


row = lambda *cells: " & ".join(map(str, cells)) + " \\\\"
P = R["primary"]

# Primary comparison, one table per task
SETS_HEAD = (" & \\multicolumn{3}{c}{Confirmation set, 3 seeds} & \\multicolumn{3}{c}{Test set, 1 run} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
             "Model & ZS & Tools & $\\Delta$ (95\\% CI) & ZS & Tools & $\\Delta$ (95\\% CI) \\\\\n")
for task, v in (("tcmsd", pct), ("obesity", f3)):
    a, b = P[f"{task}_confirm"], P[f"{task}_test"]
    write(f"tab_{task}", "lcccccc", SETS_HEAD, [row(SHORT[m], *(c for x in (a[m], b[m]) for c in (v(x["old"]), v(x["new"]), diff(task, x, True)))) for m in MODELS])

# Development sets
t, o = P["tcmsd_dev"], P["obesity_dev"]
write("tab_dev", "lcccccc", " & \\multicolumn{3}{c}{TCM-SD (accuracy, \\%)} & \\multicolumn{3}{c}{Obesity (Macro-F1)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
      "Model & ZS & Tools & $\\Delta$ (95\\% CI) & ZS & Tools & $\\Delta$ (95\\% CI) \\\\\n",
      [row(SHORT[m], pct(t[m]["old"]), pct(t[m]["new"]), diff("tcmsd", t[m], True), f3(o[m]["old"]), f3(o[m]["new"]), diff("obesity", o[m], True)) for m in MODELS])

# Flagship models: obesity (confirmation and test sets) and TCM-SD (development set)
G, C, T = R["flagship"], P["obesity_confirm"], P["obesity_test"]
rows = ["\\multicolumn{5}{@{}l}{\\textit{Obesity (Macro-F1)}} \\\\",
        " & \\multicolumn{2}{c}{Confirmation set} & \\multicolumn{2}{c}{Test set} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        row("Model", "Score", "4B + tools $-$ model", "Score", "4B + tools $-$ model"), "\\midrule"]
rows += [row(f"{SHORT[m]}{name}", f3(C[m][k]), "--", f3(T[m][k]), "--") for m, name, k in (("Qwen3.5-4B", " + tools", "new"), ("Qwen3.5-4B", " ZS", "old"))]
rows += [row(f"{name} ZS", *(c for s in ("confirm", "test") for x in [G[f"Qwen3.5-4B|{m}|obesity_{s}"]] for c in (f3(x["old"]), diff("obesity", x)))) for m, name in FLAGSHIP.items()]
rows += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{TCM-SD development set (accuracy, \\%)}} \\\\",
         row("Model", "ZS", "4B + tools $-$ model", "Lookup", "Lookup $-$ ZS"), "\\midrule",
         row("Qwen3.5-4B", pct(t["Qwen3.5-4B"]["old"]), "--", "--", "--"), row("Qwen3.5-4B + tools", pct(t["Qwen3.5-4B"]["new"]), "--", "--", "--")]
rows += [row(FLAGSHIP[m], pct(x["old"]), diff("tcmsd", x), pct(y["new"]), diff("tcmsd", y))
         for m in FLAGSHIP if (x := G.get(f"Qwen3.5-4B|{m}|tcmsd_dev")) for y in [G[f"{m} with lookup|tcmsd_dev"]]]
write("tab_flagship", "lcccc", "", rows)

# Small models with tools versus the largest model of the family without tools
write("tab_small_large", "llccc", "With tools & Without tools & Set & TCM-SD $\\Delta$, pp (95\\% CI) & Obesity $\\Delta$ (95\\% CI) \\\\\n",
      [row(SHORT[a] if s == "confirm" else f"\\quad {WEIGHTS[a]:.1f} GiB", SHORT[b] if s == "confirm" else f"\\quad {WEIGHTS[b]:.1f} GiB", label,
           diff("tcmsd", R["small_vs_large"][f"{a}|{b}|tcmsd_{s}"]), diff("obesity", R["small_vs_large"][f"{a}|{b}|obesity_{s}"]))
       for a, b in PAIRS for label, s in (("Confirmation", "confirm"), ("Test", "test"))])

# Controls
LABEL = {"fixed_type": "Fixed question type (routing removed)", "placebo": "Placebo knowledge (procedure kept)", "self_listed": "Self-listed patterns, no lookup",
         "self_review": "Self-review, no tools", "one_sentence": "One-sentence instruction, no tools$^{\\ddagger}$"}


def control_rows(s):
    v, c = pct if s.startswith("tcmsd") else f3, R["controls"]
    rows = [row(name, *(f"{v(c[f'{s}|{m}|{k}']['score'])} & --" for m in CONTROL_MODELS)) for name, k in (("Zero-shot", "zero_shot"), ("Tools (this study)", "tools"))]
    two = lambda d: "\\begin{tabular}[t]{@{}c@{}}" + d.replace(" (", "\\\\(", 1) + "\\end{tabular}"                    # interval on a second line, to fit a portrait page
    cell = lambda x: f"{v(x['score'])} & {two(diff(s, x['tools_vs_condition']))}" if x else "-- & --"
    return rows + [row("\\raggedright " + LABEL[k], *(cell(c.get(f"{s}|{m}|{k}")) for m in CONTROL_MODELS)) for k in CONTROLS[s]]


write("tab_ablation", "p{34mm}cccccc",
      " & \\multicolumn{2}{c}{Qwen3.5-4B} & \\multicolumn{2}{c}{Gemma-4-12B} & \\multicolumn{2}{c}{Qwen3.5-27B} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
      "Condition & Score & Difference & Score & Difference & Score & Difference \\\\\n",
      ["\\multicolumn{7}{@{}l}{\\textit{TCM-SD (accuracy, \\%; differences in percentage points)}} \\\\", *control_rows("tcmsd_confirm"),
       "\\midrule", "\\multicolumn{7}{@{}l}{\\textit{Obesity (Macro-F1)}} \\\\", *control_rows("obesity_confirm")])

# Attribution of errors
REASON = dict(zip(ERRORS, ["No parsable answer", "Pattern lookup not executed", "Lookup found no matching disease", "Wrong disease retrieved (gold syndrome exists under the recorded disease)",
                           "Knowledge gap (gold syndrome absent even under the recorded disease)", "Gold syndrome among candidates but not selected"]))
# Rows in the order in which the categories are checked
T = [R["tracing"][s]["all_models"][k] for s in ("tcmsd_confirm", "tcmsd_test") for k in ("errors", "worsened")]
write("tab_errors", "p{37mm}cccc",
      " & \\multicolumn{2}{c}{Confirmation set (3 seeds)} & \\multicolumn{2}{c}{Test set} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
      "Category & All errors, n (\\%) & Worsened, n (\\%) & All errors, n (\\%) & Worsened, n (\\%) \\\\\n",
      [row("\\raggedright " + REASON[e], *(f"{c.get(e, 0)} ({c.get(e, 0) / sum(c.values()) * 100:.1f})" for c in T)) for e in (*ERRORS[:3], ERRORS[5], *ERRORS[3:5])]
      + ["\\midrule", row("Total", *(f"{sum(c.values())} (100)" for c in T))])

# Majority vote of three zero-shot runs, one panel per task
V, rows = R["majority_vote"], []
for task, title, v in (("tcmsd", "TCM-SD (accuracy, \\%)", pct), ("obesity", "Obesity (Macro-F1)", f3)):
    rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\"]
    for m in MODELS:
        a = V[f"{task}_confirm|{m}"]
        rows.append(row(SHORT[m], v(a["zero_shot"]), v(a["tools_vs_vote"]["old"]), v(a["tools_vs_vote"]["new"]), diff(task, a["tools_vs_vote"])))
write("tab_vote", "lcccc", "Model & ZS & ZS vote & Tools & Tools $-$ vote (95\\% CI) \\\\\n", rows)

# From the declared question type to the answer
S = R["tracing"]["tcmsd_confirm"]["models"]
write("tab_funnel", "lccccccccc", " & & & & & & \\multicolumn{2}{c}{Acc., gold in cand.} & \\multicolumn{2}{c}{Acc., gold not in cand.} \\\\\n\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
      "Model & \\shortstack{Type\\\\correct} & \\shortstack{Lookup\\\\run} & \\shortstack{Disease\\\\found} & \\shortstack{Gold in\\\\cand.} & \\shortstack{No. of\\\\cand.} & ZS & Tools & ZS & Tools \\\\\n",
      [row(SHORT[m], *(pct(S[m][k]) for k in ("type_correct", "lookup", "found", "in_candidates")), f"{S[m]['n_candidates']:.1f}",
           *(pct(S[m][k]) for k in ("zero_shot_if_in_candidates", "accuracy_if_in_candidates", "zero_shot_if_not", "accuracy_if_not"))) for m in MODELS])

# Strata
GROUPS = {"Department": {"internal medicine": "Internal medicine", "surgery": "Surgery (incl. anorectal and dermatology)", "gynecology": "Gynecology",
                         "orthopedics": "Orthopedics and traumatology", "oncology": "Oncology",
                         "pediatrics, ophthalmology and otorhinolaryngology": "Pediatrics, ophthalmology and otorhinolaryngology"},
          "Syndrome frequency": {"common": "Common ($\\geq$100 cases)", "less common": "Less common (20--99)", "rare": "Rare ($<$20)"},
          "Most common syndromes and the rest": {"three most common": "Three most common syndromes", "other syndromes": "All other syndromes"}}
rows = []
for title, groups in GROUPS.items():
    rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
    for g, name in groups.items():
        a, b = R["strata"][f"tcmsd_confirm|{g}"], R["strata"][f"tcmsd_test|{g}"]
        rows.append(row("\\raggedright " + name, *(v for x in (a, b) for v in (x["n"], f"{100 * x['in_candidates']:.0f}", diff("tcmsd", x) if x["n"] >= 20 else minus(f"{100 * x['diff']:+.1f}")))))
rows.append("\\multicolumn{7}{@{}l}{\\textit{The same comparison for Qwen3.5-4B}} \\\\")
for g, name in GROUPS["Most common syndromes and the rest"].items():
    a, b = (R["beyond_common"][s][g]["models"]["Qwen3.5-4B"] for s in ("tcmsd_confirm", "tcmsd_test"))
    rows.append(row("\\raggedright " + name, *(v for x in (a, b) for v in (x["n"], f"{100 * x['in_candidates']:.0f}", diff("tcmsd", x)))))
write("tab_strata", "p{31mm}cccccc", " & \\multicolumn{3}{c}{Confirmation set} &\\multicolumn{3}{c}{Test set} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
      "Stratum & n & \\shortstack{Gold in\\\\cand. (\\%)} & $\\Delta$, pp (95\\% CI) & n & \\shortstack{Gold in\\\\cand. (\\%)} & $\\Delta$, pp (95\\% CI) \\\\\n", rows)

# Elements
cells = lambda e: [f"{e['prevalence']:.2f}", f3(e["zero_shot"]), f3(e["tools"]), minus(f"{e['tools'] - e['zero_shot']:+.3f}")]
write("tab_elements", "lcccccccc", " & \\multicolumn{4}{c}{Confirmation set} & \\multicolumn{4}{c}{Test set} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
      "Element & Prevalence & ZS F1 & Tools F1 & $\\Delta$ & Prevalence & ZS F1 & Tools F1 & $\\Delta$ \\\\\n",
      [row(en, *cells(R["elements"][f"obesity_confirm|{en}"]), *cells(R["elements"][f"obesity_test|{en}"])) for _, en in ELEMENTS])

# Pruning after verification
rows = []
for m in MODELS:
    c = R["pruning"][m]
    q = lambda a, b: f"{c[a] / c[b] * 100:.1f}" if c[b] >= 10 else "--"      # no percentage of fewer than ten elements
    per = lambda a: f"{c[a] / c['cases']:.2f}"
    rows.append(row(SHORT[m], q("called", "cases"), per("initial"), q("checked", "initial"), q("supported_kept", "supported"), q("unsupported_removed", "unsupported"),
                    q("removed_correctly", "removed"), per("final")))
HEAD = [("Called", "(\\%)"), ("Per case,", "ZS"), ("Checked", "(\\%)"), ("Supported,", "kept (\\%)"), ("Unsupported,", "dropped (\\%)"),
        ("Correct", "drops (\\%)"), ("Per case,", "tools")]
write("tab_pruning", "lccccccc", "Model & " + " & ".join(f"\\shortstack{{{a}\\\\{b}}}" for a, b in HEAD) + " \\\\\n", rows)

# Tokens per case, one panel per task
rows = []
for s, title in (("tcmsd_confirm", "TCM-SD"), ("obesity_confirm", "Obesity")):
    rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\"]
    for m in MODELS:
        c = R["cost"][f"{s}|{m}"]
        rows.append(row(SHORT[m], *(f"{c[k]:.0f}" for k in ("zero_shot_input", "zero_shot_output", "extra_input", "extra_output")), f"{c['output_ratio']:.1f}", f"{c['calls']:.2f}"))
write("tab_cost", "lcccccc", "Model & ZS in & ZS out & Extra in & Extra out & Ratio & Calls \\\\\n", rows)

# Confirmation sets by seed
write("tab_seed", "lcccccccccccc",
      " & \\multicolumn{6}{c}{TCM-SD (accuracy, \\%)} & \\multicolumn{6}{c}{Obesity (Macro-F1)} \\\\\n\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\n"
      " & \\multicolumn{3}{c}{ZS, seed} & \\multicolumn{3}{c}{Tools, seed} & \\multicolumn{3}{c}{ZS, seed} & \\multicolumn{3}{c}{Tools, seed} \\\\\n"
      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}\nModel & 0 & 1 & 2 & 0 & 1 & 2 & 0 & 1 & 2 & 0 & 1 & 2 \\\\\n",
      [row(SHORT[m], *(f(x[k]) for f, d in ((pct, P["tcmsd_confirm"]), (f3, P["obesity_confirm"])) for k in ("old", "new") for x in d[m]["by_seed"])) for m in MODELS])
print("tables written to", OUT)
