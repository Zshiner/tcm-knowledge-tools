<div align="center">

# TCM Knowledge Tools

**推理与知识分离：<br>将中医辨证固化为工具，使小型语言模型比肩更大的模型**

[English](README.md) · 简体中文

[![License: research use](https://img.shields.io/badge/license-research%20use-lightgrey.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements.txt)
![Paper under review](https://img.shields.io/badge/paper-under%20review-lightgrey.svg)

</div>

**TCM Knowledge Tools**（中医知识工具）示范一种推理与知识分离的辨证范式：把中医辨证的思维步骤和每一步所需的知识固化为工具，由不做任何改动的开源大语言模型调用，模型只负责针对具体病人的推理。这里有两个示例工具：病证分型查询和证素核对。本仓库是论文的复现包，包括流程与对照的代码、提示词、流程与对照共 243 次运行的回答和工具调用、用来比较的零样本回答，以及重算结果的脚本。

```mermaid
flowchart LR
    A["病历与题目"] --> B["零样本回答"]
    B --> C["第一段：模型自己判断<br>题型并调用工具"]
    C --> D["病证分型查询<br>或证素核对"]
    D --> E["第二段：带着返回的<br>知识作答"]
```

## 主要结果

- 同一套冻结的流程用于 6 家开发者的 16 个开源模型，参数量 8 亿到 310 亿，在 148 个证型的 TCM-SD 基准和标注了 11 个证素的 1,586 例肥胖医案上评价。
- 确认集上，TCM-SD 有 12 个模型显著提升，16 个模型平均提高 7.3 个百分点，肥胖任务有 14 个模型显著提升。测试集上，分别有 12 个和 10 个模型显著提升，没有模型显著变差。
- TCM-SD 上的提升主要来自三个常见证型，它们约占病例的 40%。其余证型上 16 个模型平均提高 2.7 个百分点，Qwen3.5-4B 的准确率没有显著变化。
- Qwen3.5-4B 配上工具后，在 TCM-SD 上与不用工具的 Qwen3.5-27B 接近，确认集准确率为 44.2% 和 43.7%，在肥胖任务上优于后者，权重占用的显存是 8.6 GiB，后者是 51.0 GiB。
- 在肥胖确认集上，Qwen3.5-4B 配工具的得分也高于三个不用工具的旗舰模型：Macro-F1 0.714，Qwen3.8-Max 为 0.657，DeepSeek-V4-Pro 为 0.687，GLM-5.3 为 0.665。这一比较是探索性的。
- 在 TCM-SD 上，安慰剂知识使测试的三个模型准确率都低于零样本，其中两个显著。在肥胖任务上，知识和更有选择的作答都有贡献。对 Qwen3.5-4B 和 Qwen3.5-27B，不用工具、只加一句提示的得分高于工具。

## 快速上手

用存好的回答重算全部统计、表格和结果图。不需要显卡、模型和知识文件，一分钟内完成：

```bash
pip install numpy==2.5.3 scipy==1.18.1 matplotlib==3.11.2
python analysis/stats.py      # results/statistics.json
python analysis/tables.py     # results/tables/
python analysis/figure.py     # results/figures/
git status --short results/statistics.json results/tables    # 需用 git clone 得到的仓库；没有输出 = 与存好的结果相同
```

## 复现论文

| 层次 | 做什么 | 需要什么 | 说明（英文） |
|---|---|---|---|
| 重算 | 从存好的回答算出统计、表格和图 | 本仓库 | [第 1 节](docs/reproduce.md#1-recalculate-the-results) |
| 重放 | 把记录下来的每次工具调用再执行一遍 | 知识文件和 TCM-SD | [第 2 节](docs/reproduce.md#2-replay-the-tool-calls) |
| 重跑 | 让一个模型在一种条件下重新运行 | 另需显卡和模型 | [第 3 节](docs/reproduce.md#3-rerun-a-model) |

工具所用的知识文件由作者课题组整理，课题组还在继续开发，用于后续研究，因此不公开，所以只凭本仓库不能重新运行工具。编辑和审稿人可以索取，我们会保密提供。清洗后的肥胖数据集已放在本仓库，不含原始病案文本。病案信息由大语言模型抽取，每个证素标签由三份判定取多数得出，一份来自医家的辨证结论，两份来自大语言模型（[数据集的构建过程](docs/reproduce.md#5-how-the-obesity-dataset-was-built)，英文）。TCM-SD 请从[原作者处](https://github.com/Borororo/ZY-BERT)获取。

## 各项结果在哪里

| 论文 | 文件 |
|---|---|
| 表 2 | [tab_tcmsd.tex](results/tables/tab_tcmsd.tex) |
| 表 3 | [tab_obesity.tex](results/tables/tab_obesity.tex) |
| 表 4 | [tab_seed.tex](results/tables/tab_seed.tex) |
| 表 5 | [tab_dev.tex](results/tables/tab_dev.tex) |
| 表 6 | [tab_small_large.tex](results/tables/tab_small_large.tex) |
| 表 7 | [tab_flagship.tex](results/tables/tab_flagship.tex) |
| 表 8 | [tab_ablation.tex](results/tables/tab_ablation.tex) |
| 表 9 | [tab_vote.tex](results/tables/tab_vote.tex) |
| 表 10 | [tab_errors.tex](results/tables/tab_errors.tex) |
| 表 11 | [tab_funnel.tex](results/tables/tab_funnel.tex) |
| 表 12 | [tab_pruning.tex](results/tables/tab_pruning.tex) |
| 表 13 | [tab_elements.tex](results/tables/tab_elements.tex) |
| 表 14 | [tab_strata.tex](results/tables/tab_strata.tex) |
| 表 15 | [tab_cost.tex](results/tables/tab_cost.tex) |
| 图 2 | [fig_scale.pdf](results/figures/fig_scale.pdf) |
| 正文中的数字 | [statistics.json](results/statistics.json) |
| 提示词与工具定义 | [prompts.py](tcmtools/prompts.py)，TCM-SD 的题目文字在 [tasks.py](tcmtools/tasks.py) |

## 目录结构

```
tcmtools/    工具、流程、对照和提示词
scripts/     让一个模型在一个数据集、一种条件下运行
analysis/    统计、表格、图、重放和有监督参照
data/        清洗后的肥胖数据集，以及 TCM-SD 的病例清单和参考标签
results/     存好的回答与工具调用、重放结果、统计、表格和图
docs/        复现说明、文件格式和模型清单
```

## 引用

论文正在审稿。发表之前请引用本仓库：

```bibtex
@misc{zhao2026tcmtools,
  title  = {Separating reasoning from knowledge: codifying syndrome differentiation as tools enables small language models to match larger ones in traditional Chinese medicine},
  author = {Zhao, Zongyao and Tian, Lei and Li, Guobin and Tang, Yong and Tang, Liling and Zhou, Xuezhong},
  year   = {2026},
  url    = {https://github.com/Zshiner/tcm-knowledge-tools}
}
```

## 许可证

仅供研究使用，不得再分发，见 [LICENSE](LICENSE)。TCM-SD、被评价的模型和第三方库各用其自己的许可证。
