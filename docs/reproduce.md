# Reproduction guide

## 1. Recalculate the results

```bash
pip install numpy==2.5.3 scipy==1.18.1 matplotlib==3.11.2
python analysis/stats.py
python analysis/tables.py
python analysis/figure.py
```

`stats.py` reads the choice of the model from each stored answer, compares it with the reference and writes `results/statistics.json`. Random seeds are fixed, so the output is the same in every run. On TCM-SD, intervals and P values treat the recorded disease as the unit of resampling, because the results of records with the same disease are correlated. The analysis with the single record as the unit is stored under `case_level`, the comparisons between smaller and larger models under `small_vs_large`, the first of them with the random seeds resampled as well under `seeds_resampled`, the obesity confirmation set without repeated cases under `obesity_without_repeats`, the TCM-SD sets without records that closely resemble a development record under `tcmsd_without_similar`, and the share of answers without a recognizable choice and the gain among cases answered in both conditions under `tcmsd_parsable`. `by_syndrome` holds the Macro-F1 over syndromes with Holm-adjusted P values, `beyond_common` the results of every model on the three most common syndromes and on all others, and `best_without_tools` the comparison of Qwen3.5-4B with tools with the best of the 16 models without tools. `tables.py` and `figure.py` format this file and take the size of the models and the memory of their weights from `docs/models.csv`.

The verdicts of the verification tool behind Table 12 need the knowledge files, so only their totals are used here (`analysis/replay.py`, `results/replay/obesity_confirm_verdict_counts.csv`). The logistic regression reference is recalculated from `data/obesity.json` by `analysis/supervised.py`, which writes `results/supervised_obesity.json`.

## 2. Replay the tool calls

`analysis/replay.py` executes the recorded tool calls of the tool-augmented runs again and stores what happened, without the returned knowledge, in `results/replay/`. By default it covers the two confirmation sets and the TCM-SD test set, whose replays are stored here and are enough for Section 1. Other sets are replayed when their names are given on the command line. A new replay needs the inputs below.

| Input | Default location | Environment variable |
|---|---|---|
| Knowledge files (not public) | `knowledge/` | `TCMTOOLS_KNOWLEDGE` |
| TCM-SD files `dev.json`, `test.json` and `syndrome_vocab.txt` | `data/tcm_sd/` | `TCMTOOLS_DATA` |
| Cleaned obesity dataset (in this repository) | `data/obesity.json` | `TCMTOOLS_DATA` |

`TCMTOOLS_DATA` is the folder that contains `tcm_sd/` and `obesity.json`.

Calls are replayed one after another in the recorded order. In the original runs, the routing step was executed first within a round. For this reason the replay retrieved other disease entries than the original run in 64 of the 178,928 case-run pairs of all sets.

In Table 10, one confirmation-set answer counted under "Pattern lookup not executed" had become wrong for the same reason. In the original run its lookup was executed, after the routing step of the same round.

## 3. Rerun a model

Every run needs the knowledge files and TCM-SD or the obesity dataset at the locations given in Section 2. `scripts/run.py` writes to `results/runs/` by default, which would overwrite the stored answers, so give another folder with `--out`.

Models were served with vLLM 0.34.0:

```bash
vllm serve <model directory> --served-model-name <name of the directory> --dtype bfloat16 --max-model-len 49152
python scripts/run.py --model <model directory> --url http://127.0.0.1:8000/v1 --task tcmsd --split confirm --condition tools --seed 0
```

- `docs/models.csv` lists the models, their ModelScope identifiers and the value of `--mode`. For `chat`, vLLM also needs `--enable-auto-tool-choice`, `--tool-call-parser` and `--reasoning-parser`, with the two parser names given in this order in the column `vllm_parsers`.
  `parameters_billion` is the x axis of Fig. 2: effective parameters for Gemma-4-E2B and Gemma-4-E4B, and an estimate from the size of the weights for GLM-4.7-Flash.
- Decoding parameters come from the `generation_config.json` of the model. For Qwen3.5, pass `--sampling '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":1.5,"repetition_penalty":1.0}'`.
- A misspelled tool name (at most two edits) is read as the closest tool. With `--mode raw`, a list argument that was written in the call format of Qwen3.5 and cut off by the output limit keeps its complete items, eight at most. The control `fixed_type` has no routing step and at most three rounds of calls instead of four. For `self_listed`, only the final answers are stored, without the lists written before them. `placebo` replaces the knowledge of the pattern lookup on TCM-SD and that of the verification tool on the obesity task. The lookup is not altered on the obesity task, where it was executed in two cases, both with Qwen3.5-4B, after the model had declared the wrong question type.
- Development and confirmation sets were run with seeds 0, 1 and 2, test sets and controls with seed 0. Sampling is random, so a new run gives similar but not identical answers.

| `--condition` | Name in the paper |
|---|---|
| `zero_shot` | Zero-shot |
| `tools` | Tools (this study) |
| `placebo` | Placebo knowledge |
| `fixed_type` | Fixed question type |
| `self_listed` | Self-listed patterns |
| `self_review` | Self-review |
| `one_sentence` | One-sentence instruction |

`tcmtools/` contains only the code that the reported runs execute, extracted from the frozen code and renamed in English. To check the extraction, both versions received the same scripted model replies in combinations of condition and set that cover all conditions and all sets. All requests, which include the prompts, tool definitions and tool replies, and all final answers were identical.

## 4. File formats

**`data/obesity_repeated_records.csv`**: records of `train_samples` that describe the same case as another record in different wording, given by their positions counted from 0.

**`results/runs/<set>/<condition>/<model>_seed<seed>.jsonl`**: one line per case with its number `i`, the `answer` and, for conditions with tools, the `calls` with name and arguments. Answers and arguments are stored as generated, mostly in Chinese, with three exceptions, all marked `[withheld]`. The knowledge files are not public, so a passage that a model copied from them into its answer is replaced. This affects one of the 144,882 case-run pairs of the obesity task. On TCM-SD, some models copied part of the case record into a tool argument. Such an argument is replaced as a whole. The replacement was made by a script and mainly covers durations and dates, combined descriptions of the tongue and the pulse, lists of symptoms and other longer passages. The script also replaced a few long lists that were not copied from the record. Names of diagnoses, single symptoms and some short descriptions remain. In three answers on the confirmation set, two zero-shot answers of MiniCPM5-2B and one answer of MiniCPM5-1B with tools, the model repeated findings of the case, and only the syndrome recognized in the answer is kept. The scores are unchanged, so all results are identical. `results/replay/` was computed with the complete arguments, and a new replay from the stored arguments differs in 76 of 72,000 case-run pairs of the confirmation set and in 29 of 24,000 of the test set. When an answer contains several candidate syndromes, the longest name is taken as the choice.

**`data/tcmsd_syndromes.txt`**: the 148 candidate syndrome names of TCM-SD.

**`data/tcmsd_<split>.csv`**: position of each case in the official file (`official_file`, `line`, counted from 1), its `syndrome`, the frequency of this syndrome in the official development file and the `department`. `disease_group` is a number shared by all records with the same recorded disease, and two of these diseases, 38 and 39, occur in two departments. In the confirmation and test files, `similar_to_development` marks records whose text has a Jaccard similarity of at least 0.8 (five-character segments) with one of the 2,000 development records. `disease_found` and `syndrome_under_disease` state whether the lookup finds the recorded disease and lists the correct syndrome under it.

**`data/obesity.json`**: the cleaned obesity dataset. `train_samples` holds the 1,278 records published before 2018 or without a year, from which the development and confirmation sets are drawn, and `test_samples` the 308 records published in 2018 or later. `features` follows `feature_names`: age in years, sex (1 male, 0 female), disease duration (1 under 1 month, 2 from 1 to under 6 months, 3 from 6 months to under 5 years, 4 for 5 years or more), each with -1 for not recorded, and 345 symptoms and signs (1 present, 0 absent or not mentioned). `labels` follows `label_names`, the 11 syndrome elements. Section 5 describes how the records were selected and labeled. The inclusion criteria were applied to the original texts, before rare findings were removed, so 13 records have fewer coded findings than the criteria require. `obesity_indices` in `tcmtools/tasks.py` gives the records of the development and confirmation sets, in the case order of `results/runs/`. In two male records of the confirmation set, at positions 826 and 861 of `train_samples`, scant urine was coded as scanty menstruation. In three male records, at positions 67 and 980 of `train_samples` and 257 of `test_samples`, male infertility was coded under the finding for infertility (不孕). All reported runs used the records as they are.

| Element | English |
|---|---|
| 心, 脾, 肝, 肾 | Heart, spleen, liver, kidney |
| 痰, 湿, 热 | Phlegm, dampness, heat |
| 气滞, 血瘀 | Qi stagnation, blood stasis |
| 气虚, 阳虚 | Qi deficiency, yang deficiency |

**`results/replay/<set>.csv.gz`**: for each model, seed and case, the steps that the recorded calls reached. `obesity_confirm_verdict_counts.csv` gives, for each model, how many checked elements the verification tool reported as supported or unsupported and how many of them were kept or removed.

**`results/flagship/`**: flagship models without tools, one run each, thinking enabled. `obesity_<set>_<model>.jsonl` holds the answers of Qwen3.8-Max, DeepSeek-V4-Pro and GLM-5.3 on the confirmation and test sets, obtained through the official interface of each developer with default decoding. For the TCM-SD development set only summary results were kept: `tcmsd_dev_counts.csv` gives the number of correct answers without tools and with an earlier version of the pattern lookup, and the paired 95% confidence interval of the gain.

**`results/token_usage.csv`**: total tokens on the confirmation sets with seed 0. `tools_*` are the tokens in addition to the zero-shot answer. On the obesity task, the zero-shot tokens of Granite-4.2-3B are from seed 2 and those of Granite-4.2-30B from seed 1, because those of seed 0 were not fully recorded. `zero_shot_requests` gives the number of cases behind each zero-shot total.

## 5. How the obesity dataset was built

**Sources and screening.** Case records were obtained from three databases: Bolan Yishu (博览医书), the Gujin Yi'an Cloud Platform (古今医案云平台) and Xinglinyuan (杏林园). Thirteen Chinese search terms were used: 肥胖, 超重, 减肥, 减重, 肥人, 体重指数, BMI, 腰围, 形盛, 形丰, 体丰, 肥白 and 肥盛. The search was extended to records describing an obese or plump build or weight gain, and to records reporting both height and weight. Descriptions of an enlarged tongue were not counted as matches. After records with identical full text were removed, 3,220 records were identified. They were screened against the inclusion and exclusion criteria by a program and large language models (LLMs), and 1,634 were excluded:

| Reason for exclusion | Records |
|---|---|
| Duplicate or reprinted record | 143 |
| No evidence of obesity or overweight at the first visit | 1,034 |
| No clear syndrome conclusion, or one that could not be decomposed into syndrome elements | 307 |
| Insufficient four-diagnosis information | 125 |
| Not an individual case, or unreadable text | 25 |

Finally, 1,586 records were included.

**Extraction.** LLMs were used to extract the symptoms, tongue findings, pulse findings and the physician's syndrome conclusion at the first visit from each case record, and a program removed any content not found in the original text. Extraction was run twice independently for each record, and the symptoms, tongue findings and pulse findings from the two runs were combined. When the two runs disagreed on the syndrome conclusion, an LLM resolved the difference against the original text.

**Labels.** Each record had three sets of syndrome-element judgments. The first came from the physician: the syndrome conclusion was decomposed into syndrome elements according to *Syndrome Element Differentiation* (证素辨证学) and GB/T 16751.2-2021. For example, 脾虚痰湿 (spleen deficiency with phlegm-dampness) was decomposed into spleen, qi deficiency, phlegm and dampness. Elements targeted by the treatment method were also included when supported by the four-diagnosis findings. The other two sets were produced independently by LLMs from the first-visit four-diagnosis findings, without access to the original case text, the syndrome name or the treatment. An element was labeled positive when it was present in at least two of the three sets.
