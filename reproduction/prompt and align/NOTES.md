# Prompt-and-Align reproduction notes

- **Paper:** Wu, Li, Deng, Xiong, Hooi. *Prompt-and-Align: Prompt-Based Social Alignment for Few-Shot Fake News Detection.* CIKM 2023, pp. 2726-2736. DOI: 10.1145/3583780.3615015
- **Authors' code and data:** https://github.com/jiayingwu19/Prompt-and-Align
- **Run date:** 2026-12-29 (Colab clock)
- **Run by:** Omor Sultan
- **Code version used:** `0fc918f36fe1aeb6d3d0112fee419901394f1b28`

## What was reproduced

- Method: few-shot fake news detection. A masked language model (`bert-base-uncased`) classifies each article with the prompt "[MASK]: <text>" and the label words "news" (real) and "rumor" (fake). Predictions are then propagated twice over a news proximity graph built from shared user engagement.
- Dataset: **PolitiFact** (test set of 354 articles, 177 real and 177 fake), shipped with the authors' repository, with 16, 32, 64 and 128 training articles.
- Settings as in the authors' `run.sh`: 3 epochs for 16 and 32, 5 epochs for 64 and 128, 20 runs each.
- **Not run:** GossipCop and FANG, and the paper's baselines and ablations. Only PolitiFact is compared. (`gossipcop_train_64.csv` and `_128.csv` also fail to load as shipped: one line has 3 fields where 2 are expected.)
- No API key or paid service was used.

## Environment

| Item | Value |
|---|---|
| Platform | Google Colab |
| GPU | Tesla T4, 15360 MiB |
| Python | 3.13.18 |
| torch | 2.14.1+cu130 |
| transformers | 5.24.1 |
| numpy / scikit-learn / pandas | 2.4.6 / 1.6.1 / 2.2.3 |

The authors' README lists Python 3.7, torch 1.8.0, transformers 4.13.0 and an RTX 3090.

## Code changes (for the run reported here)

1. Imported `AdamW` from `torch.optim`, because the installed transformers no longer provides it. **This changed two settings:** the authors' `transformers` 4.13.0 `AdamW` defaults to `eps=1e-6`, `weight_decay=0.0`; `torch.optim.AdamW` defaults to `eps=1e-8`, `weight_decay=0.01`. The results below use the torch defaults. The notebook now restores the original values, but that version has not been run yet.
2. Replaced one `tokenizer.encode_plus(...)` call with `tokenizer(...)`.
3. Replaced one `pad_to_max_length=True` with `padding="max_length"`.
4. Device is chosen automatically (GPU if present). No effect on this run, which used a GPU.

## Results (PolitiFact, mean of 20 runs, %)

| Training articles | Paper acc. | Our acc. | Gap | Authors' F1 | Our F1 | Paper SD | Our SD |
|---|---|---|---|---|---|---|---|
| 16 | 85.3 | 79.8 | **-5.5** | 85.3 | 78.9 | 1.1 | 6.3 |
| 32 | 83.7 | 82.3 | -1.5 | 83.3 | 81.1 | 6.0 | 9.5 |
| 64 | 86.8 | 87.3 | +0.5 | 86.7 | 87.2 | 3.3 | 3.0 |
| 128 | 89.5 | 89.1 | -0.3 | 89.4 | 89.1 | 2.0 | 1.4 |

Accuracy: the paper's Table 2, which matches the authors' archived logs. F1 and SD: the archived logs (`logs/logs_archive/`). SD is over single runs.

**Time:** 16.6, 18.4, 36.7 and 48.9 minutes for 16, 32, 64 and 128 (about 2 hours in total).

## Comparison with the paper

Standard error (SE) of the difference between the two 20-run means:

| Training articles | Gap (points) | SE of difference | Gap / SE | Median: ours / authors |
|---|---|---|---|---|
| 16 | -5.54 | 1.43 | -3.9 | 80.6 / 85.0 |
| 32 | -1.45 | 2.51 | -0.6 | 86.2 / 86.0 |
| 64 | +0.48 | 1.00 | +0.5 | 88.8 / 88.1 |
| 128 | -0.34 | 0.55 | -0.6 | 89.5 / 90.3 |

- **32, 64 and 128 agree with the paper** within run-to-run noise (gap below one SE).
- **16 does not.** The gap is about 4 SE, so chance alone is an unlikely explanation. Our runs range from 64.1% to 87.9% and 9 of 20 are below 80%; none of the authors' runs is.
- The trend differs as a result: in the paper 16 (85.3) beats 32 (83.7), while ours rises steadily with more training articles.

### Possible causes of the 16-article gap (not tested)

We have not identified the cause. What we know and suspect:

- With 16 articles and batch size 16, each epoch is **one gradient step**, so training is 3 steps. After them, mean training accuracy is only 69.4%. A model this undertrained is likely to be sensitive to small differences.
- The learning-rate schedule for this case is built for 15 steps but only 3 are taken.
- Our optimizer used a different `eps` and `weight_decay` from the authors' (see Code changes). We have not yet measured the effect.
- Library versions and GPU differ, which changes the random streams.

We did not change any setting to close the gap.

## Effect of the news graph

"Prompting only" is the test accuracy the script prints after the last epoch, before pseudo-labelling and propagation.

| Training articles | Prompting only | After graph | Change | Runs improved |
|---|---|---|---|---|
| 16 | 76.4 | 79.8 | +3.4 | 14/20 |
| 32 | 73.9 | 82.3 | +8.3 | 18/20 |
| 64 | 81.9 | 87.3 | +5.4 | 20/20 |
| 128 | 82.5 | 89.1 | +6.6 | 20/20 |

The graph step raises mean accuracy in all four settings, which supports the paper's main idea on this dataset.

## Observations from reading the code and data

- The paper's implementation details say 3 epochs for n = 64 and 128, but `run.sh` uses 5 for those and 3 for 16 and 32. We followed `run.sh`.
- `BERTPrompt.forward` passes no attention mask, so BERT also attends to padding tokens. We kept the original code.
- At n = 128, 9 training articles also appear word for word in the test set (8 of the 354 test rows, same labels). We did not measure the effect.
- Random seeds are set once at the start of the script, not before each run.
- The results file is opened in append mode, so running a setting twice writes two blocks to it.

## Files in this folder

- `PromptAndAlign_reproduction.ipynb`: the Colab notebook (includes the optimizer fix made after this run)
- `analysis.py`: derives the SE and graph-effect tables from the logs
- `results_pack/log_...iter20`: per-run and average scores for each setting
- `results_pack/run_..._20runs.txt`: console output of each setting
- `results_pack/test_run.txt`, `log_..._test_t5.iter1`: quick test (not a result)
- `results_pack/results_table.csv`, `env_info.txt`, `changes_log.txt`, `run_times.txt`, `code_version.txt`
