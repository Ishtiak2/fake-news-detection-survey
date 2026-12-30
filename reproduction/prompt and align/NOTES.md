# Prompt-and-Align reproduction notes

- **Paper:** Wu, Li, Deng, Xiong, Hooi. *Prompt-and-Align: Prompt-Based Social Alignment for Few-Shot Fake News Detection.* CIKM 2023, pp. 2726-2736. DOI: 10.1145/3583780.3615015
- **Authors' code and data:** https://github.com/jiayingwu19/Prompt-and-Align
- **Run date:** TODO (you): from `env_info.txt`
- **Run by:** Omor Sultan
- **Code version used:** TODO (you): the hash in `code_version.txt`

## What was reproduced

- Method: few-shot fake news detection. A masked language model (`bert-base-uncased`) classifies each article with the prompt "[MASK]: <text>" and the label words "news" (real) and "rumor" (fake). Predictions are then propagated twice over a news proximity graph built from shared user engagement.
- Dataset: **PolitiFact** (test set of 354 articles, 177 real and 177 fake), shipped with the authors' repository (`data.tar.gz`), in four few-shot settings with 16, 32, 64 and 128 training articles. TODO (you): add GossipCop if you ran it.
- Settings as in the authors' `run.sh`: 3 epochs for 16 and 32 training articles, 5 epochs for 64 and 128, 20 runs per setting.
- No API key or paid service was used.

TODO (you): keep this paragraph only if you ran on CPU. No GPU was available, so we ran a subset: PolitiFact with 16 and 32 training articles, 5 runs each instead of 20. The 64 and 128 settings were not run. Our means are therefore less precise than the paper's, and CPU random number generation and arithmetic differ from a GPU's.

## Environment

TODO (you): copy the values from `env_info.txt`.

| Item | Value |
|---|---|
| Platform | Google Colab |
| GPU (or "none, CPU") | |
| Python | |
| torch | |
| transformers | |
| numpy / scikit-learn | |

The authors' README lists Python 3.7, torch 1.8.0 and transformers 4.13.0, which cannot be installed on current Colab, so newer versions were used.

## Code changes (compatibility only, no change to the method)

TODO (you): copy from `changes_log.txt`. Expected: the `AdamW` import from `torch.optim`, one `tokenizer.encode_plus(...)` call replaced by `tokenizer(...)`, and one `pad_to_max_length` argument replaced by `padding="max_length"`.

## Results

TODO (you): state the number of runs per setting, and write "not run" in rows you skipped.

TODO (you): copy from `results_table.csv`.

| Dataset | Training articles | Paper acc. | Our acc. | Paper F1 | Our F1 | Acc. gap | Paper SD | Our SD |
|---|---|---|---|---|---|---|---|---|
| PolitiFact | 16 | 85.3% | | 85.3% | | | 1.1 | |
| PolitiFact | 32 | 83.7% | | 83.3% | | | 6.0 | |
| PolitiFact | 64 | 86.8% | | 86.7% | | | 3.3 | |
| PolitiFact | 128 | 89.5% | | 89.4% | | | 2.0 | |

"Paper" values are the 20-run averages in the authors' archived logs (`logs/logs_archive/`). Their PolitiFact accuracies match Table 2 of the paper; Table 2 reports accuracy, so the F1 values come from the logs. SD is the standard deviation of accuracy across runs, in points.

**Time:** TODO (you): from `run_times.txt`.

## Comparison with the paper

TODO (you): after the run, describe how close your means are to the paper's and whether the gaps are within the run-to-run spread (compare the gap with the standard error of a 20-run mean, SD / sqrt(20), not with the SD of single runs). Possible reasons to check against your numbers:

- Few-shot results depend heavily on which few articles are used and on random initialization, so run-to-run spread is large in some settings.
- Our library versions and GPU differ from the authors' setup (Python 3.7, torch 1.8.0, transformers 4.13.0, RTX 3090).
- The code sets random seeds once at the start of the script (not once per run), so results depend on the order of runs within one process.

## Observations from reading the code

- The script uses `torch.device("cuda")` directly, so it needs a GPU.
- Random seeds are set once at the start of the script, not before each run.
- Final accuracy is measured after two propagation steps over the news proximity graph; accuracy of the language-model predictions alone is printed after each epoch but not saved to the results file.
- There is a special case for the 16-article setting: the learning-rate schedule uses 5 x (number of epochs) training steps.
- The results file is opened in append mode, so running a setting twice writes two blocks to the same file.
- The paper's implementation details say 3 epochs for n = 64 and 128, but the authors' `run.sh` uses 5 for those and 3 for n = 16 and 32. We followed `run.sh`.
- `BERTPrompt.forward` passes no attention mask, so BERT also attends to padding tokens. We kept the original code.
- At n = 128, 9 training articles also appear word for word in the test set (8 of the 354 test rows, same labels). This could raise accuracy slightly; we did not test by how much.
- TODO (you): add anything you notice from the run itself or from reading the paper.

## Files in this folder

TODO (you): adjust to what you committed.

- `results_pack/log_<dataset>_fewshot_<n>_samples_Prompt-and-Align_t5.iter20`: results of each setting (per-run and average scores)
- `results_pack/run_<dataset>_<n>shot_20runs.txt`: console output of each setting
- `results_pack/log_..._Prompt-and-Align_test_t5.iter1`, `results_pack/test_run.txt`: the quick test (not a result)
- `results_pack/results_table.csv`: comparison table
- `results_pack/env_info.txt`, `changes_log.txt`, `run_times.txt`, `code_version.txt`: environment, code changes, timing and code version
- `PromptAndAlign_reproduction.ipynb`: the Colab notebook used
