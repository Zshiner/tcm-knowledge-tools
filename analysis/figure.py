"""Fig. 2 of the paper (gain by model size), from results/statistics.json -> results/figures/."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import FAMILY, MODELS, PARAMS, RESULTS

STYLE = {"Qwen": ("#2a78d6", "o"), "MiniCPM": ("#d98a00", "s"), "Gemma": ("#0a7d3c", "D"),
         "Granite": ("#5b2ea6", "^"), "ERNIE": ("#d23a6a", "v"), "GLM": ("#1aa6b0", "P")}
INK, GRID = "#1F2933", "#D9DEE3"
STEP = 1.075          # sideways shift between models of similar size, as a factor on the log axis
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6})


def positions():
    """Spread models whose parameter counts lie within 20% of each other, keeping their order."""
    order, groups = sorted(MODELS, key=lambda m: PARAMS[m]), []
    for m in order:
        if groups and PARAMS[m] <= PARAMS[groups[-1][0]] * 1.2:
            groups[-1].append(m)
        else:
            groups.append([m])
    x = {}
    for g in groups:
        centre = (PARAMS[g[0]] * PARAMS[g[-1]]) ** 0.5
        for i, m in enumerate(g):
            x[m] = PARAMS[m] if len(g) == 1 else centre * STEP ** (2 * (i - (len(g) - 1) / 2))
    return x


primary = json.loads((RESULTS / "statistics.json").read_text(encoding="utf-8"))["primary"]
x = positions()
fig, axes = plt.subplots(1, 2, figsize=(170 / 25.4, 88 / 25.4))
for ax, letter, task, title, ylabel, k in ((axes[0], "A", "tcmsd", "TCM-SD", "Accuracy gain (percentage points)", 100),
                                           (axes[1], "B", "obesity", "Obesity", "Macro-F1 gain", 1)):
    for m in MODELS:
        c, t = primary[f"{task}_confirm"][m], primary[f"{task}_test"][m]
        colour, marker = STYLE[FAMILY[m]]
        ax.errorbar(x[m] / STEP ** 0.4, c["diff"] * k, yerr=[[(c["diff"] - c["lo"]) * k], [(c["hi"] - c["diff"]) * k]], fmt=marker, color=colour,
                    ms=5.6 if marker in "^vP" else 4.6, mec="white", mew=0.4, elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=3)
        ax.plot(x[m] * STEP ** 0.4, t["diff"] * k, marker=marker, mfc="white", mec=colour, mew=0.9, ms=5 if marker in "^vP" else 4.4, ls="none", zorder=4)
    ax.axhline(0, color=INK, lw=0.8, zorder=2)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    ax.set_xlim(0.68, 42)
    ax.minorticks_off()
    ax.set_xlabel("Parameters (billions, log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10, x=0.0, pad=7)
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-30, 7), textcoords="offset points", fontsize=11, fontweight="bold")
handles = [Line2D([], [], color=c, marker=mk, ls="none", ms=5, label=f) for f, (c, mk) in STYLE.items()]
handles += [Line2D([], [], color=INK, marker="o", ls="none", ms=5, label="Confirmation set, 95% CI"), Line2D([], [], color=INK, marker="o", mfc="white", ls="none", ms=5, label="Test set")]
fig.legend(handles=handles, loc="lower center", ncol=8, fontsize=8, frameon=False, handletextpad=0.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=2)
(RESULTS / "figures").mkdir(exist_ok=True)
fig.savefig(RESULTS / "figures" / "fig_scale.pdf", metadata={"CreationDate": None})
print("figure written to", RESULTS / "figures")
