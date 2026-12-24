<div align="center">

# TCM Knowledge Tools

**Separating reasoning from knowledge:<br>codifying syndrome differentiation as tools enables small language models to match larger ones in traditional Chinese medicine**

English · [简体中文](README.zh-CN.md)

[![License: research use](https://img.shields.io/badge/license-research%20use-lightgrey.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements.txt)
![Paper under review](https://img.shields.io/badge/paper-under%20review-lightgrey.svg)

</div>

**TCM Knowledge Tools** demonstrates a syndrome differentiation paradigm that separates reasoning from knowledge: the diagnostic steps and the knowledge of syndrome differentiation in traditional Chinese medicine (TCM) are codified as tools, and unmodified open-source large language models call them and reason about the individual patient. It contains two demonstration tools: a disease–syndrome pattern lookup and a syndrome-element verification. This repository is the reproduction package of the paper. It contains the code of the workflow and the controls, the prompts, the stored answers and tool calls of the 243 runs of the workflow and the controls, the zero-shot answers they are compared with, and the scripts that recalculate the results.

```mermaid
flowchart LR
    A["Case record<br>and question"] --> B["Zero-shot answer"]
    B --> C["Stage 1: the model declares<br>the question type and calls tools"]
    C --> D["Pattern lookup or<br>element verification"]
    D --> E["Stage 2: answer with<br>the returned knowledge"]
```

## Key results

- One frozen workflow was applied to 16 open-source models from six developers, with 0.8 to 31 billion parameters, on the 148-syndrome TCM-SD benchmark and on 1,586 obesity case records labeled with 11 syndrome elements.
- On the confirmation sets, the tools significantly improved 12 of 16 models on TCM-SD, where the average gain was 7.3 percentage points, and 14 of 16 on the obesity task. On the test sets, 12 and 10 models improved significantly, and none became significantly worse.
- The gain on TCM-SD came mainly from three common syndromes, which make up about 40% of the records. On all others the models gained 2.7 points on average, and the accuracy of Qwen3.5-4B did not change significantly.
- With tools, Qwen3.5-4B performed close to Qwen3.5-27B without tools on TCM-SD, with 44.2% against 43.7% on the confirmation set, and outperformed it on the obesity task, while its weights occupied 8.6 instead of 51.0 GiB of graphics memory.
- On the obesity confirmation set, Qwen3.5-4B with tools also scored above three flagship models without tools: Macro-F1 0.714 versus 0.657 for Qwen3.8-Max, 0.687 for DeepSeek-V4-Pro and 0.665 for GLM-5.3. This comparison is exploratory.
- On TCM-SD, placebo knowledge lowered accuracy below the zero-shot level in all three models tested, significantly in two. On the obesity task, both the knowledge and more selective answering contributed to the gain, and a one-sentence instruction without tools scored higher than the tools for Qwen3.5-4B and Qwen3.5-27B.

## Quick start

Recalculate all statistics, tables and the results figure from the stored answers. No GPU, model or knowledge file is needed, and it takes under a minute:

```bash
pip install numpy==2.5.3 scipy==1.18.1 matplotlib==3.11.2
python analysis/stats.py      # results/statistics.json
python analysis/tables.py     # results/tables/
python analysis/figure.py     # results/figures/
git status --short results/statistics.json results/tables    # in a git clone; no output = identical to the stored results
```

## Reproducing the paper

| Level | What it does | Needs | Guide |
|---|---|---|---|
| Recalculate | Statistics, tables and figure from the stored answers | This repository | [Section 1](docs/reproduce.md#1-recalculate-the-results) |
| Replay | Executes every recorded tool call again | Knowledge files and TCM-SD | [Section 2](docs/reproduce.md#2-replay-the-tool-calls) |
| Rerun | Runs a model under one condition | Also a GPU and the model | [Section 3](docs/reproduce.md#3-rerun-a-model) |

The knowledge files used by the tools were compiled by the authors' group. They are not public because our group is still developing them for further studies, so the tools cannot be rerun from this repository alone. They can be provided to editors and reviewers in confidence on request. The cleaned obesity dataset is included in this repository, without the original case texts. Large language models extracted the information from the case records, and each syndrome-element label is the majority of three judgments, one derived from the physician's conclusion and two made by large language models ([how the dataset was built](docs/reproduce.md#5-how-the-obesity-dataset-was-built)). TCM-SD is available from [its authors](https://github.com/Borororo/ZY-BERT).

## Where each result is

| Paper | File |
|---|---|
| Table 2 | [tab_tcmsd.tex](results/tables/tab_tcmsd.tex) |
| Table 3 | [tab_obesity.tex](results/tables/tab_obesity.tex) |
| Table 4 | [tab_seed.tex](results/tables/tab_seed.tex) |
| Table 5 | [tab_dev.tex](results/tables/tab_dev.tex) |
| Table 6 | [tab_small_large.tex](results/tables/tab_small_large.tex) |
| Table 7 | [tab_flagship.tex](results/tables/tab_flagship.tex) |
| Table 8 | [tab_ablation.tex](results/tables/tab_ablation.tex) |
| Table 9 | [tab_vote.tex](results/tables/tab_vote.tex) |
| Table 10 | [tab_errors.tex](results/tables/tab_errors.tex) |
| Table 11 | [tab_funnel.tex](results/tables/tab_funnel.tex) |
| Table 12 | [tab_pruning.tex](results/tables/tab_pruning.tex) |
| Table 13 | [tab_elements.tex](results/tables/tab_elements.tex) |
| Table 14 | [tab_strata.tex](results/tables/tab_strata.tex) |
| Table 15 | [tab_cost.tex](results/tables/tab_cost.tex) |
| Fig. 2 | [fig_scale.pdf](results/figures/fig_scale.pdf) |
| Numbers in the text | [statistics.json](results/statistics.json) |
| Prompts and tool definitions | [prompts.py](tcmtools/prompts.py); question text of TCM-SD in [tasks.py](tcmtools/tasks.py) |

## Repository layout

```
tcmtools/    the tools, the workflow, the controls and the prompts
scripts/     run one model on one set under one condition
analysis/    statistics, tables, figure, replay and the supervised reference
data/        the cleaned obesity dataset, and the TCM-SD case lists with reference labels
results/     stored answers and tool calls, replay, statistics, tables and figure
docs/        reproduction guide, file formats and the list of models
```

## Citation

The paper is under review. Until it is published, please cite this repository:

```bibtex
@misc{zhao2026tcmtools,
  title  = {Separating reasoning from knowledge: codifying syndrome differentiation as tools enables small language models to match larger ones in traditional Chinese medicine},
  author = {Zhao, Zongyao and Tian, Lei and Li, Guobin and Tang, Yong and Tang, Liling and Zhou, Xuezhong},
  year   = {2026},
  url    = {https://github.com/Zshiner/tcm-knowledge-tools}
}
```

## License

Research use only, no redistribution, see [LICENSE](LICENSE). TCM-SD, the evaluated models and third-party libraries keep their own licenses.
