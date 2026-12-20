# SheepDog reproduction notes

- **Paper:** Wu, Guo, Hooi. _Fake News in Sheep's Clothing: Robust Fake News Detection Against LLM-Empowered Style Attacks._ KDD 2024. DOI: 10.1145/3637528.3671977
- **Authors' code and data:** https://github.com/jiayingwu19/SheepDog
- **Run date:** 2026-12-20
- **Run by:** Ishtiak Rahman
- **Code version used:** 3223e35d5ba514d8d2e9cd6a91fd644a0205d8ca

## What was reproduced

- Dataset: **PolitiFact** (360 training articles, 90 test articles, balanced real/fake), from the authors' `data/` folder.
- Model and settings as in the authors' `train.sh`: RoBERTa-base, maximum length 512, batch size 4, 5 epochs per run.
- Test sets: the **original** test set and **adversarial test set A** (style attack), the two sets the script evaluates.
- The LLM-generated reframings and veracity attributions come precomputed in the repo, so no LLM API was called.
- **10 runs** (seeds 0 to 9), the same number as the paper. A preliminary 5-run experiment was done first.

## Environment

| Item                 | Value            |
| -------------------- | ---------------- |
| Platform             | Google Colab     |
| GPU                  | Tesla T4 (15 GB) |
| Python               | 3.13.18          |
| torch                | 2.14.1+cu130     |
| transformers         | 5.24.1           |
| numpy / scikit-learn | 2.4.6 / 1.6.1    |

The authors' README lists Python 3.7, torch 1.10 and transformers 4.13, which cannot be installed on current Colab, so newer versions were used.

## Code changes (compatibility only, no change to the method)

1. Imported `AdamW` from `torch.optim`, because the installed transformers no longer provides it.
2. Replaced 4 `tokenizer.encode_plus(...)` calls with `tokenizer(...)`, because `encode_plus` was removed.
3. Replaced 4 `pad_to_max_length=True` arguments with `padding="max_length"`, because that argument was removed.

## Results (10 runs, mean over runs)

| Test set                 | Paper acc. | Our acc. | Paper F1 | Our F1 |
| ------------------------ | ---------- | -------- | -------- | ------ |
| PolitiFact original      | 88.4%      | 87.6%    | 88.4%    | 87.5%  |
| PolitiFact adversarial A | 81.1%      | 80.0%    | 81.0%    | 79.8%  |

Paper numbers are the 10-run averages from the authors' archived logs. Exact gaps in accuracy: -0.9 points (original) and -1.1 points (adversarial A). `results_table.csv` shows -0.8 for the original set because it rounds before subtracting.

Per-run accuracy (%):

|               | 1    | 2    | 3    | 4    | 5    | 6    | 7    | 8    | 9    | 10   | Mean | Std. dev. |
| ------------- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- | --------- |
| Original      | 86.7 | 83.3 | 87.8 | 85.6 | 88.9 | 92.2 | 83.3 | 87.8 | 91.1 | 88.9 | 87.6 | 3.0       |
| Adversarial A | 81.1 | 77.8 | 78.9 | 77.8 | 80.0 | 82.2 | 74.4 | 81.1 | 83.3 | 83.3 | 80.0 | 2.8       |

**Time:** 2.6 minutes for a 1-epoch test run and 97.7 minutes for the 10-run experiment (about 10 minutes per run).

## Preliminary 5-run experiment

An earlier 5-run experiment gave 88.0% accuracy (original) and 80.0% (adversarial A). Its files are in this folder with `5runs` and `iter5` in their names. It is kept as a record, but the 10-run experiment is the one reported above.

## Comparison with the paper

Our means are 0.9 points below the paper on the original test set (87.6% vs 88.4%) and 1.1 points below on adversarial set A (80.0% vs 81.1%). The pattern matches the paper: accuracy drops under the style attack by 7.6 points in our runs and 7.3 points in the authors' logs.

The gap is small compared with the run-to-run variation:

- The PolitiFact test set has only 90 articles, so one article changes a run's accuracy by about 1.1 points.
- Single runs vary a lot. The standard deviation across our 10 runs is 3.0 points on the original test set and 2.8 on adversarial set A. The authors' archived 10-run log shows similar spread (2.8 and 2.3 points). The standard error of a 10-run mean is therefore about 0.7 to 0.9 points, and the gaps to the paper (0.9 and 1.1 points) are about one combined standard error (roughly 1.3 and 1.2 points). We did not run a formal significance test.
- Our environment differs from the authors': Python 3.13, torch 2.14 and transformers 5.24 on a Tesla T4, compared with Python 3.7, torch 1.10 and transformers 4.13 in their README. We also changed three lines of compatibility code (see Code changes). We did not test whether these differences affect the results.

We therefore regard the reproduction as successful for SheepDog itself: our averages on PolitiFact (original and adversarial set A) are within normal run-to-run variation of the authors' reported numbers, and the drop under the style attack is similar (7.6 vs 7.3 points). We did not rerun the baseline detectors, so we did not verify the paper's claim that SheepDog is more robust than them. We cannot attribute the small remaining gap to any single cause.

## Observations

- Results were not exactly repeatable across experiments, even with the same random seeds: the first five runs of the 10-run experiment differ from the earlier 5-run experiment (for example, original-set accuracy of 86.7 / 83.3 / 87.8 / 85.6 / 88.9 compared with 88.9 / 87.8 / 86.7 / 87.8 / 88.9). GPU operations may be one reason, but the cause is not confirmed.
- Original-set accuracy varied between **83.3% and 92.2%** across the 10 runs (adversarial set A: 74.4% to 83.3%). Average results are therefore more reliable than a single run.
- RoBERTa-base reported that its pooler layer was newly initialized because it was missing from the checkpoint.
- Possible code issue: the second reframed text (`attention_mask_aug2`) uses the first reframing's attention mask. We kept the original code and did not test a fix.
- The printed training accuracy represents only the last batch (4 articles), not the whole epoch.
- The model is evaluated only after the final epoch. The data folder has only training and test sets, so there is no validation set or early stopping.
- Only adversarial test set A was evaluated. Test sets B, C and D were not tested.
- The loss has three parts: a supervised classification loss, a consistency loss between the original and the reframed texts, and a fine-grained (attribution) loss.

## Files in this folder

- `log_politifact_sheepdog.iter10`: results of the 10-run experiment (per-run and average scores)
- `run_politifact_10runs.txt`: console output of the 10-run experiment
- `log_politifact_sheepdog.iter5`, `run_politifact_5runs.txt`: the preliminary 5-run experiment
- `log_politifact_sheepdog_test.iter1`, `test_run.txt`: the 1-epoch quick test (not a result)
- `results_table.csv`: comparison table
- `env_info.txt`, `changes_log.txt`, `run_times.txt`: environment, code changes and timing
- `SheepDog_reproduction.ipynb`: the Colab notebook used
